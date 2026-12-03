"""Batched, label-blind Qwen3 evaluation in a fresh Colab process."""
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path('/content/r6a')
FILES = {'cognitive':'c25770cb93ab669d37b772ae46f85cba3fb017575f2828743a2d0b59429d1c37',
         'perception':'802baed2d85ad7b4635711a2fb42fc06c39e45dd5cc8c6b93bbe5791f3daaae1'}

def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')

def read_requests():
    rows = []
    for name, digest in FILES.items():
        p = ROOT/(name+'.jsonl')
        assert hashlib.sha256(p.read_bytes()).hexdigest() == digest, p
        for line in p.read_text(encoding='utf-8').splitlines():
            r = json.loads(line)
            fields = {'id','prompt','task','budget'} | (
                {'candidates'} if name == 'perception' else {'kind','max_answer_tokens'})
            assert set(r) == fields, set(r)
            rows.append(r)
    assert len({r['id'] for r in rows}) == len(rows) == 7794
    return rows

class Engine:
    def __init__(self, size):
        setup = json.loads((ROOT/'setup.json').read_text())
        assert size in setup['sizes']
        self.model_id = 'Qwen/Qwen3-'+size
        kw = dict(revision=setup['revisions'][size], local_files_only=True)
        self.tok = AutoTokenizer.from_pretrained(self.model_id, **kw)
        self.enc = lambda s: self.tok.encode(s, add_special_tokens=False)
        self.close, self.end, self.start, self.think = [self.one(t) for t in
            ('</think>', '<|im_end|>', '<|im_start|>', '<think>')]
        self.eos = {self.one(x) for x in ('<|endoftext|>','<|im_end|>','<|fim_pad|>',
                                          '<|repo_name|>','<|file_sep|>')}
        assert self.eos == {151643,151645,151662,151663,151664}
        self.tail = [self.close] + self.enc('\n\n')
        self.words = [self.one(t) for t in (' Yes',' No','Yes','No')]
        typ = torch.bfloat16 if 'L4' in setup['gpu'] else torch.float16
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                   bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=typ)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **kw, dtype=typ,
            quantization_config=quant, device_map={'':'cuda:0'}, attn_implementation='sdpa').eval()
        self.pad = self.tok.pad_token_id
        self.identity = {**setup, 'model':self.model_id, 'revision':kw['revision'],
            'compute_dtype':str(typ),'quantization':'bitsandbytes NF4, double quantization',
            'attn':'sdpa','yes_no_token_ids':self.words,
            'abcde_token_ids':[self.one(x) for x in 'ABCDE'],
            'template_sha256':hashlib.sha256(self.tok.chat_template.encode()).hexdigest(),
            'cognitive_eog_ids':sorted(self.eos),'device_map':str(self.model.hf_device_map),'cuda':torch.version.cuda,
            'model_footprint_bytes':int(self.model.get_memory_footprint())}
        for budget in (0,48):
            suffix = '<think>\n' if budget else '<think>\n\n</think>\n\n'
            chat = self.tok.apply_chat_template([{'role':'user','content':'Test.'}],
                tokenize=False, add_generation_prompt=True, enable_thinking=bool(budget))
            if budget and not chat.endswith(suffix):
                chat += suffix
            assert self.prompt('Test.',budget) == self.enc(chat)

    def one(self, s):
        ids = self.enc(s)
        assert len(ids) == 1 and self.tok.decode(ids) == s, s
        return ids[0]

    def prompt(self, text, budget):
        return ([self.start]+self.enc('user\n'+text)+[self.end]+self.enc('\n')+
                [self.start]+self.enc('assistant\n')+[self.think]+
                (self.enc('\n') if budget else self.enc('\n\n')+self.tail))

    def prefill(self, seqs, cache):
        width = max(map(len,seqs))
        ids = torch.tensor([[self.pad]*(width-len(s))+s for s in seqs], device='cuda')
        lengths = torch.tensor(list(map(len,seqs)),device='cuda')
        mask = (torch.arange(width,device='cuda')[None,:] >= width-lengths[:,None]).long()
        pos = (mask.cumsum(1)-1).clamp_(min=0)
        out = self.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=cache,
                         logits_to_keep=1)
        return out.logits[:,-1,:], out.past_key_values, mask

    def advance(self, ids, kv, mask):
        mask = torch.cat((mask,torch.ones_like(mask[:,:1])),dim=1)
        out = self.model(input_ids=ids[:,None], past_key_values=kv, attention_mask=mask,
                         position_ids=mask.sum(1,keepdim=True)-1, use_cache=True, logits_to_keep=1)
        return out.logits[:,-1,:], out.past_key_values, mask

    def generate(self, seqs, cap, stops, classify_cap=False):
        z, kv, mask = self.prefill(seqs, True)
        values = []
        active = torch.ones(len(seqs), device='cuda',dtype=torch.bool)
        stop_tensor = torch.tensor(sorted(stops),device='cuda')
        for i in range(cap):
            tops = z.argmax(1)
            active &= ~(tops[:,None] == stop_tensor).any(1)
            values.append(torch.where(active, tops, -1))
            if (i+1 == cap and not classify_cap) or ((i+1)%8 == 0 and not active.any().item()):
                break
            z, kv, mask = self.advance(torch.where(active,tops,self.pad), kv, mask)
        seq = [[x for x in row if x >= 0] for row in torch.stack(values,dim=1).tolist()]
        early = [len(t)<cap or (classify_cap and tok in stops) for t,tok in zip(seq,z.argmax(1).tolist())]
        return seq, early

    @torch.inference_mode()
    def batch(self, rows):
        r0 = rows[0]
        b, cand, ledger = r0['budget'], r0.get('candidates'), r0.get('kind') == 'ledger'
        before = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        seqs = [r['_ids'] for r in rows]
        thoughts = [[] for _ in rows]
        early = [False]*len(rows)
        if b:
            stops = ({self.close,self.end,self.start} if cand else self.eos|{self.close})
            thoughts, early = self.generate(seqs, b, stops, classify_cap=not cand)
            seqs = [s+t+self.tail for s,t in zip(seqs,thoughts)]
        answers = [[] for _ in rows]
        if ledger:
            answers, _ = self.generate(seqs,r0['max_answer_tokens'],self.eos)
        words = [self.one(c) for c in cand] if cand else self.words
        z, _, _ = self.prefill(seqs,False)
        scores = z[:,words].float().tolist()
        torch.cuda.synchronize()
        elapsed = (time.perf_counter()-before)*1000
        peak = torch.cuda.max_memory_allocated()
        out = []
        for r,t,a,vals,is_early in zip(rows,thoughts,answers,scores,early):
            assert all(math.isfinite(x) for x in vals)
            d = dict(id=r['id'],model=self.model_id,task=r['task'],budget=b,
                     tokens=len(t),closed_early=is_early,wall_ms=elapsed,
                     batch_size=len(rows),peak_allocated_bytes=peak,logits=vals,
                     prompt_tokens=len(r['_ids']),answer_tokens=len(a))
            if not cand:
                d.update(margin=vals[0]-vals[1],bare_margin=vals[2]-vals[3])
            if ledger:
                d['answer'] = self.tok.decode(a,skip_special_tokens=False,
                                              clean_up_tokenization_spaces=False)
            out.append(d)
        return out

def run(size, width):
    from collections import defaultdict
    rows = read_requests()
    e = Engine(size)
    out = ROOT/(size+'.jsonl')
    meta = ROOT/(size+'-meta.json')
    audit = {**e.identity,'requests_sha256':FILES, 'gates':{},'batch_target':width}
    done = {}
    if out.exists():
        done = {r['id']:r for r in map(json.loads,out.read_text().splitlines())}
        audit = json.loads(meta.read_text())
        audit.update(e.identity)
    groups = defaultdict(list)
    for r in rows:
        r['_ids'] = e.prompt(r['prompt'],r['budget'])
        groups[(r['budget'],r['task'],r.get('kind',''),tuple(r.get('candidates',())))].append(r)
    all_start = time.perf_counter()
    with out.open('a',encoding='utf-8') as f:
        def emit(batch, key, gate=False):
            assert len(batch)>1, 'No serial inference'
            ids = [r['id'] for r in batch]
            try:
                result = e.batch(batch)
                if gate:
                    replay = e.batch(batch)
                    cols = ['id','logits','tokens','answer','answer_tokens','closed_early']
                    assert [[r.get(k) for k in cols] for r in result] == [[r.get(k) for k in cols] for r in replay], key
                    audit['gates'][str(key)] = ids
                    dump(meta,audit)
            except torch.OutOfMemoryError:
                if len(batch)<4:
                    raise
            else:
                for item in result:
                    item['batch_id'] = ids[0]
                    f.write(json.dumps(item,ensure_ascii=False)+'\n')
                    done[item['id']]=None
                f.flush()
                return
            gc.collect()
            torch.cuda.empty_cache()
            n=len(batch)//2
            emit(batch[:n],key,gate); emit(batch[n:],key,gate)
        dump(meta,audit)
        for key, group in sorted(groups.items()):
            group.sort(key=lambda r:(len(r['_ids']),r['id']))
            pending = [r for r in group if r['id'] not in done]
            if not pending:
                continue
            if str(key) not in audit['gates']:
                emit(pending[:4],key,True)
                pending = pending[4:]
            count = math.ceil(len(pending)/width)
            for i in range(count):
                emit(pending[i*len(pending)//count:(i+1)*len(pending)//count],key)
                if (i+1)%6==0:
                    print('ROWS',size,len(done),'/ 7794',flush=True)
            print('COMPLETE GROUP',key,len(done),flush=True)
    assert len(done)==len(rows)
    audit['output_sha256']=hashlib.sha256(out.read_bytes()).hexdigest()
    audit['rows']=len(done)
    audit['last_process_inference_seconds']=time.perf_counter()-all_start
    dump(meta,audit)
    print('VERIFIED',out,audit['output_sha256'],flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('size',choices=['8B','14B'])
    ap.add_argument('--batch',type=int,default=64)
    args = ap.parse_args()
    run(args.size,args.batch)
