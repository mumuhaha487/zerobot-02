"""Acceptance gate for both pinned GGUFs; no downloads or credentials required."""
import argparse
import json
from pathlib import Path
import re
import tempfile

import numpy as np

from gguf_gpu_bridge import GGUFBridge


def verify(model, logs):
    log = logs / f'verify_{model}.log'
    with GGUFBridge(model, log_path=log) as b:
        ids = b.tokenize('The quick brown fox jumps')
        if len(ids)!=5:
            raise AssertionError(f'expected five Qwen text tokens, got {ids}')
        rows = b.token_embeddings(ids)
        tok = b.forward(tokens=ids)
        b.reset()
        emb = b.forward(embd=rows)
        b.reset()
        tok2 = b.forward(tokens=ids)
        err = np.abs(tok-emb)
        h_tok = b.hidden(tokens=ids)
        h_emb = b.hidden(embd=rows)
        b.reset()
        b.forward(tokens=ids[:3]); mixed = b.forward(embd=rows[3:])
        b.reset()
        b.forward(tokens=ids[:3]); split_tok = b.forward(tokens=ids[3:])
        # A synthetic continuous window (never derived from tokens) must affect
        # the GPU graph and return both output tensors with the documented sizes.
        rng = np.random.default_rng(407)
        soft = rng.normal(0, 0.02, rows.shape).astype(np.float32)
        b.reset(); z0 = b.forward(embd=np.zeros_like(soft))
        gen = b.generate(embd=soft,n=2,return_hidden=True)
        b.reset(); z, h = b.forward(embd=soft,return_hidden=True)
        target = b.tokenize(' over the lazy')
        score = b.score(target,tokens=ids)
        score_first = float(tok[target[0]] - np.logaddexp.reduce(tok.astype(np.float64)))
        sample = b.generate(text='The first three positive integers are',n=4,temperature=.65,seed=4)
        out = dict(model=model,path=str(b.model_path),device=b.device,dim=b.dim,vocab=b.vocab_size,
                   embedding_type=b.embedding_type,ids=ids,slots=len(rows),max_abs=float(err.max()),
                   mean_abs=float(err.mean()),rms=float(np.sqrt(np.mean(np.square(err)))),
                   token_repeat_max_abs=float(np.max(np.abs(tok2-tok))),
                   token_argmax=int(tok.argmax()),embd_argmax=int(emb.argmax()),
                   hidden_max_abs=float(np.max(np.abs(h_tok-h_emb))),mixed_argmax=int(mixed.argmax()),
                   mixed_vs_token_max_abs=float(np.max(np.abs(mixed-tok))),
                   mixed_matched_split_max_abs=float(np.max(np.abs(mixed-split_tok))),
                   hidden_shape=list(h.shape),logits_shape=list(z.shape),
                   raw_vs_zero_max_abs=float(np.max(np.abs(z-z0))),
                   synthetic_decode=gen['tokens'], synthetic_predictor_hidden_norm=float(np.linalg.norm(gen['hidden'])),
                   synthetic_ttft_ms=gen['ttft_ms'], synthetic_tpot_ms=gen['tpot_ms'],
                   sampled_tokens=sample['tokens'], sampled_text=sample['text'], target=target,
                   score=score,first_logprob_absolute_error=abs(score['logprobs'][0]-score_first))
        finite=all(np.isfinite(v).all() for v in (tok,tok2,emb,mixed,h,h_tok,h_emb,z,z0,gen['logits'],gen['hidden']))
        shape_ok=(tok.shape==(b.vocab_size,) and h.shape==(b.dim,) and np.linalg.norm(h)>0)
    text=log.read_text(encoding='utf-8',errors='replace')
    layers=re.findall(r'offloaded (\d+)/(\d+) layers to GPU',text)
    out['offloaded_layers']=list(map(int,layers[-1])) if layers else None
    out['gate']=dict(gpu='3070' in out['device'] and bool(layers and layers[-1][0]==layers[-1][1]),
                     finite=bool(finite and shape_ok), token_row_equivalence=out['max_abs']<=1e-3 and out['token_argmax']==out['embd_argmax'],
                     hidden_equivalence=out['hidden_max_abs']<=1e-3, mixed_same_batch_split=out['mixed_matched_split_max_abs']<=1e-3,
                     raw_changes_logits=out['raw_vs_zero_max_abs']>0.01, score=out['first_logprob_absolute_error']<=1e-4 and np.isfinite(score['ppl']).item())
    out['pass']=all(out['gate'].values())
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',nargs='+',choices=['2b','4b'],default=['2b','4b'])
    p.add_argument('--log-dir',type=Path)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    with tempfile.TemporaryDirectory(prefix='r4_bridge_') as td:
        logs = args.log_dir or Path(td)
        logs.mkdir(parents=True,exist_ok=True)
        result={m:verify(m,logs) for m in args.models}
    serial=json.dumps(result,indent=2,ensure_ascii=True,allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(serial+'\n',encoding='utf-8')
    print(serial)
    if not all(r['pass'] for r in result.values()):
        raise SystemExit(1)


if __name__=='__main__':
    main()
