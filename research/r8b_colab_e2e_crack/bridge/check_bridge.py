"""Local CPU integration test using a tiny random Qwen, never the benchmark labels."""
import json
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

from pack_bridge import HERE


def test():
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        with ZipFile(HERE/"remote.zip") as z:
            z.extractall(tmp)
        sys.path.insert(0,tmp)
        import run_bridge as runner
        import train as old
        from audit_language import matched_tokens, summarize
        torch.manual_seed(39018)
        lm = Qwen3ForCausalLM(Qwen3Config(vocab_size=96, hidden_size=32, intermediate_size=64,
            num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
            max_position_embeddings=256,attn_implementation="sdpa")).requires_grad_(False).eval()
        class Tok:
            pad_token_id = 0
            def __call__(self, texts, **kwargs):
                return {"input_ids":[[2 + sum(map(ord,w))%94 for w in t.split()] for t in texts]}
        counts = {}
        represented = {}
        for task in old.TASKS:
            rows = old.load_rows(Path(tmp)/"data", task, "train")
            pairs = runner.pair_groups(rows, list(range(len(rows))))
            flips = sum(rows[a]["label"] != rows[b]["label"] for a,b in pairs)
            counts[task] = dict(rows=len(rows), pairs=len(pairs), flip=flips,
                                invariant=len(pairs)-flips)
            split = old.fold_indices(rows)
            assert all(not {rows[i]["block"] for i in tr} & set(w) for tr,va,w in split)
            assert len({i for _,val,_ in split for i in val})==len(rows)
            p = old.Panel(rows, task, Tok(), "cpu")
            for arm in runner.ARMS:
                fit = runner.new_fit(lm, task, arm, 101)
                if arm in ("text","none"):
                    p.cache(fit.model,arm,32)
                ix = list(range(32))
                runner.epoch(fit, lm, p, arm, ix, 1,101,audit=True)
                runner.valid(fit, p, arm, ix)
                model = fit.model.eval()
                if arm == "m2_pair":
                    with torch.no_grad():
                        ids = torch.tensor([[2,3,5,7,11,13,17]])
                        base = lm(ids,use_cache=False).logits[0,:-1]
                        other = model.native_logits(ids,None,torch.full((1,old.TASKS[task][0]),.5))[0,:-1]
                        tokens = matched_tokens(base,other,ids[0,1:])
                        represented[task]=summarize(tokens)
                        assert torch.equal(base,other)
                ckpt = model.small_state_dict()
                second = runner.new_fit(lm,task,arm,101).model.eval()
                second.load_small_state_dict(ckpt)
                args = p.batch(runner.mode(arm), ix[:2])
                assert torch.equal(model(*args),second(*args))
        labels = torch.tensor([0,1,1,1])
        x = torch.tensor([[0.,0.],[0.,0.],[0.,0.],[0.,0.]],requires_grad=True)
        runner.contrast(x,labels).backward()
        assert x.grad[0,1]>0 and x.grad[1,1]<0
        assert torch.equal(x.grad[2],x.grad[3])
        y = torch.tensor([[3.,0.],[0.,3.],[0.,3.],[0.,3.]])
        assert runner.contrast(y,labels) < runner.contrast(x,labels)
        try:
            runner.pair_groups([{"text":"a","block":"1"}],[0])
        except ValueError:
            pass
        else:
            raise AssertionError("Singleton scene passed pair check")
        return dict(tiny_random_model_only=True,torch=torch.__version__, train_panels=counts,
            arms=list(runner.ARMS), frozen_backbone_and_adapter_gradients_passed=True,
            checkpoint_roundtrip_bit_equal=True, pair_gradient_direction_passed=True,
            train_world_folds_disjoint=True, tiny_neutral=represented)


if __name__ == "__main__":
    result = test()
    (HERE/"local_check.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result))
