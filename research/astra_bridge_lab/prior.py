"""Matched-token language audit and batch-one inference timing for both interfaces."""

import json
import math
import random
import time

from model_io import ROOT, REVISION, load_model

import numpy as np
import torch


OUT = ROOT / "results"
SCREENS = ("The room was quiet until", "桌上放着一本")
SEED = 77103


def stats(x):
    return {k: float(v) for k, v in zip(("p50", "p95", "p99"), np.percentile(x, (50, 95, 99)))}


def make_headers(lm, tok, pack):
    from phase_task import text_ids

    q = pack["q"].reshape(1, -1)
    prefix = list(pack["prefix"]) + [pack["neutral_prefix"].reshape(4, -1)]
    zz = list(pack["z"]) + [pack["neutral_z"]]
    headers = {}
    for i, (p, z) in enumerate(zip(prefix, zz, strict=True)):
        key = ["00", "01", "10", "11", "no_events"][i]
        ids = text_ids(tok, torch.as_tensor(z).reshape(-1))
        ids = torch.as_tensor(ids, dtype=torch.long).reshape(-1)
        headers["body_" + key] = torch.cat([p, q])
        headers["text_" + key] = lm.get_input_embeddings()(ids)
    return headers


def no_special(tok, sentence):
    return torch.tensor(tok.encode(sentence, add_special_tokens=False), dtype=torch.long)


def sentence_scores(lm, tok, headers, corpus):
    rows = []
    cases = ["body_00", "text_00", "body_no_events", "text_no_events", "masked_00"]
    for lang, sentences in corpus.items():
        for idx, sentence in enumerate(sentences):
            ids = no_special(tok, sentence)
            assert len(ids) >= 2
            x = lm.get_input_embeddings()(ids)
            plain = lm(inputs_embeds=x[None], use_cache=False).logits[0, :-1].float().log_softmax(-1)
            # Only natural targets 1..T-1 count; a prefix never changes the denominator.
            base_nll = -plain.gather(1, ids[1:, None]).sum().item()
            p = plain.exp()
            for case in cases:
                head = headers["body_00" if case == "masked_00" else case]
                y = torch.cat([head, x])[None]
                # Keep position offsets, but mask the prefix keys for natural text.
                mask = None
                if case == "masked_00":
                    mask = torch.ones((1, y.shape[1]), dtype=torch.long)
                    mask[:, :len(head)] = 0
                logq = lm(inputs_embeds=y, attention_mask=mask, use_cache=False).logits[0, len(head):-1].float().log_softmax(-1)
                assert plain.shape == logq.shape
                nll = -logq.gather(1, ids[1:, None]).sum().item()
                kl = (p * (plain - logq)).sum(dtype=torch.float64).item()
                rows.append(dict(lang=lang, idx=idx, case=case, tokens=len(ids)-1,
                                 base_nll=base_nll, nll=nll, kl=kl))
    summary = {}
    for lang in corpus:
        summary[lang] = {}
        for case in cases:
            select = [r for r in rows if r["lang"] == lang and r["case"] == case]
            nt = sum(r["tokens"] for r in select)
            nll0, nll, kl = [sum(r[k] for r in select)/nt for k in ("base_nll", "nll", "kl")]
            summary[lang][case] = dict(tokens=nt, base_ppl=math.exp(nll0), ppl=math.exp(nll),
                                      ratio=math.exp(nll-nll0), kl_nats=kl,
                                      gate=bool(kl <= 0.10 and math.exp(nll-nll0) <= 1.05))
    return summary, rows


def decode(lm, tok, x, length=8):
    out = lm(inputs_embeds=x[None], use_cache=True, logits_to_keep=1)
    first = out.logits[0, -1].float().softmax(-1)
    continuation = []
    for i in range(length):
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        token = nxt.item()
        continuation.append(token)
        if token == tok.eos_token_id or i + 1 == length:
            break
        out = lm(input_ids=nxt, past_key_values=out.past_key_values, use_cache=True, logits_to_keep=1)
    values, indices = first.topk(5)
    return first, dict(top5=[dict(id=j, piece=tok.decode([j]), p=v)
                             for j, v in zip(indices.tolist(), values.tolist())],
                       ids=continuation, continuation=tok.decode(continuation, skip_special_tokens=False))


def examples(lm, tok, heads):
    result = []
    for sentence in ("", *SCREENS):
        x = lm.get_input_embeddings()(no_special(tok, sentence))
        first, rows = {}, {}
        for label in (["base"] if sentence else []) + ["body_00", "body_01", "body_10", "body_11", "text_00"]:
            seq = x if label == "base" else torch.cat((heads[label], x))
            first[label], rows[label] = decode(lm, tok, seq)
        ref = "base" if sentence else "body_00"
        ref_id = first[ref].argmax().item()
        for label, p in first.items():
            rows[label].update(reference_id=ref_id, reference_token_p=p[ref_id].item(),
                               tv_to_reference=0.5*torch.abs(p-first[ref]).sum().item())
        result.append(dict(natural_prefix=sentence, reference=ref, conditions=rows))
    return result


def timings(lm, heads):
    keys = [k for k in heads if "events" not in k]
    rng = random.Random(SEED)
    raw = {k: [] for k in keys}
    for rep in range(15):
        rng.shuffle(keys)
        for key in keys:
            seq = heads[key][None]
            start = time.perf_counter_ns()
            out = lm(inputs_embeds=seq, use_cache=True, logits_to_keep=1)
            nxt = out.logits[:, -1].argmax(-1, keepdim=True)
            first = time.perf_counter_ns()
            out = lm(input_ids=nxt, past_key_values=out.past_key_values, use_cache=True, logits_to_keep=1)
            out.logits[:, -1].argmax(-1)
            end = time.perf_counter_ns()
            if rep >= 2:
                raw[key].append([(first-start)/1e6, (end-first)/1e6])
    groups = {}
    conf = lm.config
    kv_b = 2 * conf.num_hidden_layers * conf.num_key_value_heads * getattr(conf, "head_dim", conf.hidden_size//conf.num_attention_heads) * 4
    for name in ("body", "text"):
        keys = [k for k in raw if k.startswith(name)]
        samples = np.array([v for k in keys for v in raw[k]])
        groups[name] = dict(n=len(samples), ttft_ms=stats(samples[:,0]), tpot_ms=stats(samples[:,1]),
                            slots={k: len(heads[k]) for k in keys}, bytes_per_kv_slot=kv_b)
    return dict(groups=groups, raw_ms=raw, includes="warm model, prepared embeddings, empty initial cache, batch=1, first argmax then cached decode; no tokenizer or sensor encoding time")


@torch.inference_mode()
def run():
    lm, tok = load_model()
    pack = torch.load(OUT / "b2_prefix.pt", map_location="cpu", weights_only=True)
    heads = make_headers(lm, tok, pack)
    corpus = json.loads((ROOT / "prior_corpus.json").read_text(encoding="utf-8"))
    summary, rows = sentence_scores(lm, tok, heads, corpus)
    result = dict(revision=REVISION, seed=SEED, threads=torch.get_num_threads(), summary=summary,
                  rows=rows, examples=examples(lm, tok, heads), timing=timings(lm, heads),
                  gate="Per language, token-weighted KL(base||condition) <= 0.10 nat and PPL ratio <= 1.05; primary in-support state 00. no_events is a separate out-of-support stress test.")
    (OUT / "prior.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(summary=summary, timing=result["timing"]["groups"]), ensure_ascii=True), flush=True)


if __name__ == "__main__":
    run()
