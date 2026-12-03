"""Locked bilingual prior audit and direct frozen-LM continuation measurements."""

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
CORPORA = {
    "r2b": ("r2b_neutral.json", "91c8a39853b8164be18b245a10e52e9c5a1981c7320a9d775057904bd22212de", 12),
    "r3b": ("r3b_neutral.json", "6a4b31b56bb0095680557cdee3651f6970525aba9efc14d1bfee78e6a161fb62", 8),
}
PROMPT = ("The group has reached a fork in the trail. The guide suggests going on "
          "before dusk. At the fork, I decide to")
CHOICES = {
    "advance": " continue along the trail",
    "rest": " stop for the evening",
    "accept": " accept the guide's suggestion",
    "decline": " decline the guide's suggestion",
}
PAIRS = (("advance", "rest"), ("accept", "decline"))
AXES = ["energy", "fatigue", "trust", "alarm"]
GATE = 1e-6
GRID = [i / 8 for i in range(9)]
GEN_TOKENS = 24


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_corpora(directory):
    result = {}
    for name, (filename, expected, length) in CORPORA.items():
        path = directory / filename
        if sha256(path) != expected:
            raise ValueError(f"Historical corpus hash mismatch: {path}")
        doc = json.loads(path.read_bytes())
        if set(doc) != {"en", "zh"} or any(len(v) != length for v in doc.values()):
            raise ValueError(f"Historical corpus structure mismatch: {path}")
        result[name] = doc
    return result


def matched_tokens(base, candidate, target):
    """FP64 full-vocabulary normalization/reduction on four target positions at a time."""
    if base.ndim != 2 or base.shape != candidate.shape or len(target) != len(base):
        raise ValueError("Unmatched token positions or vocabularies")
    rows = []
    for pos in range(0, len(target), 4):
        a, b = [x[pos:pos + 4].double() for x in (base, candidate)]
        p, q = a.log_softmax(-1), b.log_softmax(-1)
        y = target[pos:pos + 4, None]
        stats = torch.stack([
            -p.gather(1, y)[:, 0], -q.gather(1, y)[:, 0],
            (p.exp() * (p - q)).sum(-1), (a - b).abs().amax(-1),
            (a != b).sum(-1),
        ], dim=-1).tolist()
        for nll0, nll, kl, maxdelta, count in stats:
            if not all(map(math.isfinite, (nll0, nll, kl, maxdelta))):
                raise ValueError("Nonfinite logits or likelihood")
            rows.append(dict(base_nll=nll0, nll=nll, kl_nats=kl,
                             max_abs_logit_delta=maxdelta, unequal_logits=int(count)))
    return rows


def summarize(tokens):
    n = len(tokens)
    mean = lambda k: math.fsum(x[k] for x in tokens) / n
    nll0, nll, kl = [mean(k) for k in ("base_nll", "nll", "kl_nats")]
    p0, p1 = math.exp(nll0), math.exp(nll)
    return dict(n_targets=n, kl_nats=kl, max_token_kl_nats=max(r["kl_nats"] for r in tokens),
                base_ppl=p0, ppl=p1, delta_ppl=p1 - p0, ppl_ratio=math.exp(nll - nll0),
                max_abs_logit_delta=max(r["max_abs_logit_delta"] for r in tokens),
                unequal_logits=sum(r["unequal_logits"] for r in tokens), mean_kl_pass=kl < GATE)


def audit_priors(lm, arms, tokenizer, corpora, neutral, device):
    rows, summary = [], {}
    for name, doc in corpora.items():
        summary[name] = {}
        for lang, sentences in doc.items():
            groups = {arm: [] for arm in arms}
            for idx, sentence in enumerate(sentences):
                ids = torch.tensor([tokenizer.encode(sentence, add_special_tokens=False)], device=device)
                if ids.shape[1] < 2:
                    raise ValueError(f"Sentence has fewer than two natural tokens: {name}/{lang}/{idx}")
                base = lm(input_ids=ids, use_cache=False).logits[0, :-1]
                row = dict(corpus=name, lang=lang, idx=idx, text=sentence, ids=ids[0].tolist(), arms={})
                for arm, wrapper in arms.items():
                    other = wrapper.native_logits(ids, None, neutral)[0, :-1]
                    values = matched_tokens(base, other, ids[0, 1:])
                    row["arms"][arm] = values
                    groups[arm].extend(values)
                    del other
                rows.append(row)
                del base
            summary[name][lang] = {arm: summarize(v) for arm, v in groups.items()}
    subgroups = [arms["m2"] for langs in summary.values() for arms in langs.values()]
    return dict(summary=summary, sentences=rows, mean_kl_pass_all=all(r["mean_kl_pass"] for r in subgroups),
                m2_all_scored_logits_equal=all(r["unequal_logits"] == 0 for r in subgroups))


def phrase_ids(tokenizer, prompt, tail):
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    sequence = tokenizer.encode(prompt + tail, add_special_tokens=False)
    if sequence[:len(prefix)] != prefix:
        raise ValueError("Changing tokenization at the prompt/continuation boundary")
    suffix = sequence[len(prefix):]
    if len(suffix) < 2:
        raise ValueError("Predeclared continuation is not a multi-token event")
    return prefix, suffix


def phrase_score(native, prefix, suffix, body, device):
    ids = torch.tensor([prefix + suffix[:-1]], device=device)
    logits = native(ids, body)[0, len(prefix) - 1:].double().log_softmax(-1)
    y = torch.tensor(suffix, device=device)[:, None]
    logp = logits.gather(1, y)[:, 0].tolist()
    return dict(token_logp=logp, sum_logp=math.fsum(logp), mean_logp=math.fsum(logp) / len(logp))


def greedy(last, tokenizer, prefix, body, device, limit):
    ids = torch.tensor([prefix], device=device)
    tokens, logps = [], []
    eos = tokenizer.eos_token_id
    stop = {eos} if isinstance(eos, int) else set(eos or [])
    for _ in range(limit):
        logits = last(ids, body)[0]
        index = logits.argmax()
        token = index.item()
        tokens.append(token)
        logps.append(logits.double().log_softmax(-1)[index].item())
        if token in stop:
            break
        ids = torch.cat([ids, index.reshape(1, 1)], dim=1)
    return dict(ids=tokens, token_logp=logps, stop="eos" if tokens[-1] in stop else "length",
                continuation=tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False))


def curve(values):
    steps = [b - a for a, b in zip(values, values[1:])]
    curvature = [b - a for a, b in zip(steps, steps[1:])]
    variation = math.fsum(map(abs, steps))
    delta = values[-1] - values[0]
    tol = 1e-10
    # Spearman uses midranks for ties; the grid has equally spaced increasing ranks.
    ranks = [(sum(y < x for y in values) + 0.5 * (sum(y == x for y in values) - 1))
             for x in values]
    mid = (len(values) - 1) / 2
    den = math.sqrt(sum((i - mid) ** 2 for i in range(len(ranks))) * sum((r - mid) ** 2 for r in ranks))
    rho = sum((i - mid) * (r - mid) for i, r in enumerate(ranks)) / den if den else None
    return dict(values=values, endpoint_delta=delta, total_variation=variation, spearman=rho,
                n_up=sum(d > tol for d in steps), n_down=sum(d < -tol for d in steps),
                n_flat=sum(abs(d) <= tol for d in steps), max_abs_step=max(map(abs, steps)),
                max_abs_second_difference=max(map(abs, curvature)),
                endpoint_to_total_variation=abs(delta) / variation if variation else None)


def scan(lm, arm, tokenizer, device):
    sequences = {k: phrase_ids(tokenizer, PROMPT, phrase) for k, phrase in CHOICES.items()}
    prefix = next(iter(sequences.values()))[0]
    native = lambda x, b: arm.native_logits(x, None, b)
    last = lambda x, b: arm.native_last_logits(x, None, b)
    base = lambda x, b: lm(input_ids=x, use_cache=False).logits
    base_last = lambda x, b: lm(input_ids=x, use_cache=False, logits_to_keep=1).logits[:, -1]
    plain = {k: phrase_score(base, *seq, None, device) for k, seq in sequences.items()}
    free = {"base": greedy(base_last, tokenizer, prefix, None, device, GEN_TOKENS)}
    points = []
    for i, t in enumerate(GRID):
        body = [t, 1 - t, t, 1 - t]
        b = torch.tensor([body], device=device, dtype=torch.float32)
        scores = {k: phrase_score(native, *seq, b, device) for k, seq in sequences.items()}
        gates = arm.bridge.gate(2 * (b - 0.5))[0].tolist()
        points.append(dict(t=t, body=body, gates=gates, phrases=scores))
        if i in (0, 4, 8):
            free[str(t)] = greedy(last, tokenizer, prefix, b, device, GEN_TOKENS)
    contrasts = {}
    for pos, neg in PAIRS:
        vals = [p["phrases"][pos]["sum_logp"] - p["phrases"][neg]["sum_logp"] for p in points]
        contrasts[f"{pos}_minus_{neg}"] = dict(**curve(vals),
            base=plain[pos]["sum_logp"] - plain[neg]["sum_logp"],
            expected_direction="increasing",
            increasing_on_grid=all(x <= y + 1e-10 for x, y in zip(vals, vals[1:])) and vals[-1] > vals[0] + 1e-10)
    return dict(prompt=PROMPT, prompt_ids=prefix, axes=AXES, continuations=CHOICES,
                continuation_ids={k: s for k, (_, s) in sequences.items()}, points=points,
                phrase_curves={k: curve([p["phrases"][k]["sum_logp"] for p in points]) for k in CHOICES},
                contrasts=contrasts, base_phrases=plain, greedy=free)


def checkpoint_pair(directory, seed):
    paths = {arm: directory / f"T3_{arm}_{seed}.pt" for arm in ("m1", "m2")}
    data = {k: torch.load(p, weights_only=True, map_location="cpu") for k, p in paths.items()}
    for arm, pack in data.items():
        if (pack["task"], pack["arm"], pack["seed"], pack["body_dim"]) != ("T3", arm, seed, 4):
            raise ValueError(f"Checkpoint metadata mismatch: {paths[arm]}")
        if any(pack[k] != data["m1"][k] for k in ("model", "revision")):
            raise ValueError("M1 and M2 were trained against different backbones")
    revision = data["m1"]["revision"]
    if not isinstance(revision, str) or len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("A pinned Hugging Face commit SHA is required")
    return paths, data


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "results" / "weights")
    parser.add_argument("--corpora", type=Path, default=ROOT / "corpora")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "language_audit.json")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    corpora = read_corpora(args.corpora)
    from bridge import BridgeModel
    from train import load_backbone, verify_lock
    import transformers

    cfg = verify_lock(args.weights.parent)
    paths, data = checkpoint_pair(args.weights, args.seed)
    spec = data["m1"]
    if any(p[k] != cfg[k] for p in data.values() for k in ("train_id", "model", "revision")):
        raise ValueError("Checkpoint metadata does not match model lock")
    device = torch.device(args.device)
    lm, tokenizer = load_backbone(spec["model"], spec["revision"], device)
    lm.eval()
    if lm.config._commit_hash != spec["revision"] or any(p.requires_grad for p in lm.parameters()):
        raise ValueError("Audit requires the same pinned frozen backbone as training")
    arms = {}
    for arm, pack in data.items():
        adapter = BridgeModel(lm, arm, 4, seed=args.seed, dropout=pack["dropout"], checkpointing=False)
        adapter.load_small_state_dict(pack["state"])
        arms[arm] = adapter.eval()
    prior = audit_priors(lm, arms, tokenizer, corpora, torch.full((1, 4), 0.5, device=device), device)
    response = scan(lm, arms["m2"], tokenizer, device)
    result = dict(version=1, task="T3", seed=args.seed, model=spec["model"], revision=spec["revision"],
        model_lock_sha256=sha256(args.weights.parent / "model_lock.json"),
        audit_script_sha256=sha256(Path(__file__)),
        corpora_sha256={k: v[1] for k, v in CORPORA.items()},
        checkpoint_sha256={k: sha256(v) for k, v in paths.items()},
        runtime=dict(device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                     dtype=str(lm.get_input_embeddings().weight.dtype), torch=str(torch.__version__),
                     transformers=transformers.__version__, python=platform.python_version(),
                     attention=lm.config._attn_implementation),
        protocol=dict(batch=1, additional_attention_mask=None, causal_attention=True, bos_eos_added=False,
            uses_chat_template=False, system_text=None, textual_body=None, neutral=[0.5] * 4,
            target_positions="1..T-1, zero-based; row j scores natural token ids[j+1] in both arms",
            reference="Original frozen Qwen3ForCausalLM; same natural IDs/shape as M2",
            prior_kl="Full-vocabulary KL(base || arm) in nats; FP64 log-softmax, probabilities and reduction",
            prior_ppl="exp(token-weighted mean NLL) computed separately for each corpus and language",
            mean_kl_gate=GATE, generation="Free greedy native LM argmax, stop at EOS or 24 new tokens",
            scan="9 fixed equally spaced body settings; full teacher-forced logp of each exact multi-token string; no tuning",
            smoothness="Adjacent first/second differences at spacing 1/8; ranks use exact ties; signed-step tolerance 1e-10 nats"),
        priors=prior, scan=response)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(args.output)
    print(json.dumps({"saved": str(args.output), "m2_pass": prior["mean_kl_pass_all"],
                      "m2_logits_exact": prior["m2_all_scored_logits_equal"],
                      "contrast_deltas": {k: v["endpoint_delta"] for k, v in response["contrasts"].items()}}))


if __name__ == "__main__":
    main()
