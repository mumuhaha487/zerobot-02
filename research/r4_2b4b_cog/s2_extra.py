"""Stage 2 secondary arms. Only the caller opens/closes a real GPU backend.

run_extras(backend, model_directory) fits, tests and records the three panels.
replay_extras(backend, model_directory) re-forwards prespecified heldout rows.
The bridge passed in must expose a whole-prefill forward with no N-1/1 split.
"""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import time

from scoring import ROOT, LOCK, SEED, get, put, score, sha, verify_lock, np
from protocol import Public, body_code, prompt, fit, predict, torch


TASKS = ("T1", "T3", "T4")
SEEDS = (440811, 440819)
BUDGETS = (0, 12, 32)
FORMATS = ("locked", "check")
M1 = "m1_early"
COPY = ("id", "block", "task", "pair", "text", "body", "label", "utilities")


def _name(fmt, cap):
    return f"explore_{fmt}_{cap}"


def _hash_array(v):
    return hashlib.sha256(np.asarray(v, dtype="<f4", order="C").tobytes()).hexdigest()


@dataclass
class View:
    h: np.ndarray
    meta: dict


def _outdir(directory):
    d = Path(directory).resolve()
    root = (ROOT / "results_stage2").resolve()
    if not d.is_relative_to(root) or d == root:
        raise ValueError("Model output directory must be below results_stage2")
    return d / "extras"


def basis(b, seed):
    # One public coordinate per slot. Use a fixed, label-independent sample of
    # ordinary token rows to put the offset and signed slope on the LM's scale.
    g = np.random.default_rng(9371)
    ids = g.choice(min(8192, b.vocab_size), min(64, b.vocab_size), replace=False).tolist()
    norm = float(np.median(np.linalg.norm(b.token_embeddings(ids), axis=1)))
    if not 0 < norm < float("inf"):
        raise ValueError("Invalid text-embedding norm")
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((b.dim, 8)))
    q *= np.sign(np.diag(r))
    return np.ascontiguousarray((q.T * norm).reshape(2, 4, b.dim), dtype=np.float32)


def m1_view(b, p, w, cache):
    if p.text not in cache:
        ids = b.tokenize(p.text)
        cache[p.text] = b.token_embeddings(ids)
    e = cache[p.text]
    count = len(e)
    if count + 4 > min(b.ctx, b.batch, b.ubatch):
        raise ValueError("M1 needs one native prefill and one microbatch")
    coeff = 2 * np.asarray(p.body, dtype=np.float32) - 1
    prefix = w[0] + w[1] * coeff[:, None]
    inputs = np.concatenate((prefix, e))
    b.reset()
    _, h = b.forward(embd=inputs, return_hidden=True)
    assert b.pos == count + 4
    h = np.array(h, dtype=np.float32, copy=True)
    if not np.isfinite(h).all():
        raise ValueError("Nonfinite early-prefix hidden")
    return View(h, dict(prompt_tokens=count, prefix_slots=4, kv_slots=count+4,
                        prefix_sha256=_hash_array(prefix), hidden_sha256=_hash_array(h)))


def _t4_text(p, fmt):
    if fmt == "locked":
        return prompt(p, True)
    if fmt == "check":
        return body_code(p) + p.text + "\nCheck:"
    raise ValueError(fmt)


def thought_views(backend, p, fmt):
    b = backend.bridge
    text = _t4_text(p, fmt)
    ids = b.tokenize(text)
    n = len(ids)
    if n > min(b.batch, b.ubatch) or n + max(BUDGETS) > b.ctx:
        raise ValueError("T4 needs one whole prefill with space for 32 generated IDs")
    b.reset()
    z, h = b.forward(tokens=ids, return_hidden=True)
    assert b.pos == n
    generated = []
    def snapshot(cap):
        a = np.array(h, dtype=np.float32, copy=True)
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite generated hidden")
        return View(a, dict(prompt_tokens=n, prefix_slots=0, kv_slots=n+len(generated),
                            budget=cap, thought_ids=list(generated), generated_tokens=len(generated),
                            thought=b.detokenize(generated) if generated else "",
                            hidden_sha256=_hash_array(a)))
    values = {_name(fmt, 0):snapshot(0)}
    for step in range(1, max(BUDGETS)+1):
        token = int(np.argmax(z))
        generated.append(token)
        stop = token in backend.eos_ids
        if stop or step in BUDGETS:
            z, h = b.forward(tokens=[token], return_hidden=True)
            for cap in BUDGETS:
                if step == cap or (stop and cap >= step):
                    values[_name(fmt, cap)] = snapshot(cap)
        else:
            z = b.forward(tokens=[token])
        if stop:
            break
    assert b.pos == n + len(generated) and len(values) == len(BUDGETS)
    return values


def _m1_many(b, rows, w):
    cache = {}
    return [m1_view(b, Public.take(r), w, cache) for r in rows]


def _t4_many(backend, rows):
    out = {_name(fmt, cap):[] for fmt in FORMATS for cap in BUDGETS}
    for i, r in enumerate(rows):
        pub = Public.take(r)
        for fmt in FORMATS:
            for arm, v in thought_views(backend, pub, fmt).items():
                out[arm].append(v)
        if (i+1) % 32 == 0:
            print(f"T4 exploration {r['split']} {i+1}/{len(rows)}", flush=True)
    return out


def _matrix(views):
    return np.stack([v.h for v in views])


def _zero(n):
    return np.zeros((n, 4), dtype=np.float32)


def _choose(b, train, d, task):
    blocks = sorted({r["block"] for r in train})
    perm = np.random.default_rng(SEED).permutation(blocks).tolist()
    folds = [perm[::2], perm[1::2]]
    y = np.array([r["label"] for r in train])
    candidates = []
    best = None
    for idx, seed in enumerate(SEEDS):
        w = basis(b, seed)
        vs = _m1_many(b, train, w)
        x = _matrix(vs)
        pred = np.full(len(train), -1, dtype=int)
        for val in folds:
            is_val = np.array([r["block"] in val for r in train])
            head = fit(x[~is_val], _zero((~is_val).sum()), y[~is_val])
            pred[is_val], _ = predict(head, x[is_val], _zero(is_val.sum()))
        scores = score(train, pred.tolist())
        rank = (scores["ba"], scores["utility"], -idx)
        candidates.append(dict(seed=seed, rank=list(rank), scores=scores,
                               actions=pred.tolist(), basis_sha256=_hash_array(w)))
        if best is None or rank > best[0]:
            best = rank, w, vs, seed
    _, w, vs, selected = best
    np.save(d/f"{task}_basis.npy", w, allow_pickle=False)
    selection = dict(task=task, selected_seed=selected, validation_blocks=folds,
                     rule="2-fold OOF on whole training blocks; maximize BA, then utility, then first seed",
                     train_ids=[r["id"] for r in train], candidates=candidates,
                     mapping="slot[j] = offset[j] + (2*body[j]-1)*slope[j]; "
                             "8 orthogonal directions scaled to median L2 of 64 fixed token rows")
    put(d/f"{task}_selection.json", selection)
    return w, {M1:vs}


def _export(d, lock, task, split, rows, views, head):
    matrices = {arm:_matrix(vs) for arm, vs in views.items()}
    # Entire actual hidden panel can be fed through the deposited head without a GPU.
    np.savez(d/f"{task}_{split}_features.npz", **matrices)
    saved = [{**{k:r[k] for k in COPY}, "arms":{}} for r in rows]
    metrics = {}
    for arm, x in matrices.items():
        pred, logits = predict(head, x, _zero(len(rows)))
        metrics[arm] = score(rows, pred)
        for r, dest, v, a, logit in zip(rows, saved, views[arm], pred, logits, strict=True):
            dest["arms"][arm] = {**v.meta, "action":a, "correct":a==r["label"],
                                 "decision_logit":logit, "utility":r["utilities"][a]}
    put(d/f"{task}_{split}_trials.json", dict(lock=lock, split=split, rows=saved))
    return metrics


def _run_task(backend, d, task, ident):
    clock = time.perf_counter()
    train = get(LOCK/f"{task}_train.json")
    if task != "T4":
        w, views = _choose(backend.bridge, train, d, task)
    else:
        views = _t4_many(backend, train)
    x = np.concatenate([_matrix(v) for v in views.values()])
    y = [r["label"] for r in train] * len(views)
    head = fit(x, _zero(len(x)), y)
    head_path = d/f"{task}_heads.pt"
    # One shared state, not separately fit readouts for alternative generations.
    torch.save({name:head.state_dict() for name in views}, head_path)
    _export(d, ident["lock"], task, "train", train, views, head)
    train_seconds = time.perf_counter() - clock
    test = get(LOCK/f"{task}_test.json")
    test_views = (_t4_many(backend, test) if task=="T4" else
                  {M1:_m1_many(backend.bridge, test, w)})
    metrics = _export(d, ident["lock"], task, "test", test, test_views, head)
    secs = time.perf_counter() - clock
    files = [head_path] + [d/f"{task}_{s}_{tail}" for s in ("train","test")
                           for tail in ("trials.json","features.npz")]
    if task != "T4":
        files += [d/f"{task}_basis.npy", d/f"{task}_selection.json"]
    summary = dict(arms=metrics, seconds=secs, train_seconds=train_seconds,
                   test_seconds=secs-train_seconds, head_sha256=sha(head_path),
                   shared_head_arms=list(views),
                   mean_kv_slots={a:float(np.mean([v.meta["kv_slots"] for v in vs]))
                                  for a,vs in test_views.items()})
    put(d/f"{task}_complete.json", dict(identity=ident, summary=summary, seconds=secs,
                                       sha256={p.name:sha(p) for p in files}))
    print(f"{task} extras complete; {secs:.1f}s", flush=True)
    return summary


def run_extras(backend, directory):
    d = _outdir(directory)
    d.mkdir(parents=True, exist_ok=True)
    ident = dict(lock=verify_lock(), code_sha256=sha(Path(__file__)),
                 model=str(backend.bridge.model_path.name), dim=backend.bridge.dim,
                 eos=sorted(backend.eos_ids), seeds=list(SEEDS), budgets=list(BUDGETS),
                 primary_run_sha256=sha(Path(directory)/"run_identity.json"),
                 partition="one native prefill, then single-token decode")
    if (d/"run_identity.json").exists() and get(d/"run_identity.json") != ident:
        raise ValueError("Extra-arm run identity changed")
    put(d/"run_identity.json", ident)
    out = {}
    for task in TASKS:
        p = d/f"{task}_complete.json"
        if p.exists():
            ck = get(p)
            if ck["identity"] != ident or not all(sha(d/k)==v for k,v in ck["sha256"].items()):
                raise ValueError(f"Bad completion marker {p}")
            out[task] = ck["summary"]
        else:
            out[task] = _run_task(backend, d, task, ident)
    put(d/"summary.json", dict(identity=ident, tasks=out))
    return out


def replay_extras(backend, directory):
    d = _outdir(directory)
    out = []
    for task in TASKS:
        rows = get(d/f"{task}_test_trials.json")["rows"]
        r = min(rows, key=lambda row:row["id"])
        p = Public.take(r)
        if task == "T4":
            fresh = {k:v for fmt in FORMATS for k,v in thought_views(backend,p,fmt).items()}
        else:
            w = np.load(d/f"{task}_basis.npy", allow_pickle=False)
            fresh = {M1:m1_view(backend.bridge,p,w,{})}
        for arm, v in fresh.items():
            record = r["arms"][arm]
            if not all(record[k] == val for k,val in v.meta.items()):
                raise ValueError(f"Independent forward mismatch for {r['id']} {arm}")
            out.append(dict(task=task, id=r["id"], arm=arm, hidden_sha256=v.meta["hidden_sha256"],
                            kv_slots=v.meta["kv_slots"], thought_ids=v.meta.get("thought_ids")))
    result = dict(passed=True, rule="lowest lexical held-out ID per task", checks=out)
    put(d/"forward_replay.json", result)
    return result
