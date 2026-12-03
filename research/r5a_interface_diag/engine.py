"""Native Qwen3 slots and batched greedy inference on the pinned R4 GGUF bridge."""
import ctypes as C
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent / 'r4_shared'
R4 = HERE.parent / 'r4_2b4b_cog'
P = C.c_void_p
I = C.c_int
WIDTH = 16


def fingerprint(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def build():
    dll = HERE / 'parallel.dll'
    source = HERE / 'parallel.cpp'
    inputs = [source, SHARED/'r4_llama.cpp', SHARED/'llama_cuda/include/llama.h']
    if not dll.exists() or any(x.stat().st_mtime > dll.stat().st_mtime for x in inputs):
        lib = SHARED/'llama_cuda'
        subprocess.run([shutil.which('g++') or 'g++', '-std=c++17', '-O2', '-shared',
                        '-static', '-static-libgcc', '-static-libstdc++', '-I', str(lib/'include'),
                        str(source), *[str(lib/k) for k in ('llama.dll','ggml.dll','ggml-base.dll')],
                        '-Wl,--whole-archive','-lwinpthread','-Wl,--no-whole-archive','-o',str(dll)],check=True)
    return dll


class Local:
    def __init__(self, model, log_path):
        sys.path.insert(0, str(SHARED))
        import gguf_gpu_bridge as bridge
        original = bridge._library()
        self.lib = lib = C.CDLL(str(build()))
        for name, fn in vars(original).items():
            if name.startswith('r4_'):
                other = getattr(lib, name)
                other.argtypes, other.restype = fn.argtypes, fn.restype
        bridge._dll = lib
        for name, ret, args in [
            ('pool',P,[P]),('clear',None,[P]),('free',None,[P]),
            ('special',I,[P,C.c_char_p,I,P,I]),('template',C.c_char_p,[P]),('eog',C.c_bool,[P,I]),
            ('step',I,[P,P,I,P,P,P,P,P,P,P])]:
            fn = getattr(lib,'r5_'+name)
            fn.restype,fn.argtypes = ret,args
        self.b = bridge.GGUFBridge(model,ctx=256,batch=256,ubatch=256,log_path=log_path)
        self.pool = None
        self.dim = self.b.dim
        self.rows = {}
        self.words = np.array([self.single(s) for s in (' Yes',' No','Yes','No')],np.int32)
        self.start,self.end,self.think,self.close_think = [
            self.single(s,True) for s in ('<|im_start|>','<|im_end|>','<think>','</think>')]
        self.eogs = {i for i in range(151640, min(151700,self.b.vocab_size)) if lib.r5_eog(self.b.h,i)}
        assert self.end in self.eogs
        self.user = [self.start]+self.b.tokenize('user\n')
        self.asst = [self.end]+self.b.tokenize('\n')+[self.start]+self.b.tokenize('assistant\n')+[self.think]
        self.open_tail = self.b.tokenize('\n')
        self.close_tail = [self.close_think]+self.b.tokenize('\n\n')
        self.empty_tail = self.b.tokenize('\n\n')+self.close_tail
        tmpl = lib.r5_template(self.b.h).decode()
        self.identity = dict(device=self.b.device,dim=self.dim,words=self.words.tolist(),
                             special=[self.start,self.end,self.think,self.close_think],
                             eogs=sorted(self.eogs),gguf_template=tmpl,model=model)
        # Independently expand the model's embedded template and compare actual token IDs.
        from jinja2 import Environment
        jinja = Environment().from_string(tmpl)
        for budget in (0,32):
            chat = jinja.render(messages=[dict(role='user',content='Test.')],tools=None,
                                add_generation_prompt=True,enable_thinking=bool(budget))
            if budget and not chat.endswith('<think>\n'):
                chat += '<think>\n'
            assert self.ids('Test.','native',budget)==self.special(chat),repr(chat)
        self.identity['native_token_gate'] = True

    def special(self,s):
        raw=s.encode()
        a=np.empty(len(raw)+8,np.int32)
        n=self.lib.r5_special(self.b.h,raw,len(raw),a.ctypes.data,len(a))
        assert 0<n<=len(a)
        return a[:n].tolist()

    def single(self,s,special=False):
        ids=self.special(s) if special else self.b.tokenize(s)
        assert len(ids)==1 and self.b.detokenize(ids)==s,(s,ids)
        return ids[0]

    def ids(self,text,mode,budget):
        assert mode in ('raw','raw_batched','native') and budget>=0
        ids=self.b.tokenize(text)
        return ids if mode!='native' else self.user+ids+self.asst+(self.open_tail if budget else self.empty_tail)

    def close(self):
        if self.pool:
            self.lib.r5_free(self.pool)
        self.b.close()

    def whole(self,ids,emb=None,hidden=False):
        b=self.b
        a=np.ascontiguousarray(ids,np.int32) if emb is None else np.ascontiguousarray(emb,np.float32)
        assert 0<len(a)<=256
        b.reset()
        logits=np.empty(b.vocab_size,np.float32)
        h=np.empty(b.dim,np.float32) if hidden else None
        if b.lib.r4_forward(b.h,a.ctypes.data if emb is None else None,
                            a.ctypes.data if emb is not None else None,len(a),
                            logits.ctypes.data,h.ctypes.data if hidden else None):
            b._err()
        return h if hidden else logits

    def hidden(self,text,mode='raw',prefix=None):
        ids=self.ids(text,mode,0)
        if prefix is None:
            return self.whole(ids,hidden=True)
        assert mode=='native' and prefix.ndim==2 and prefix.shape[1]==self.dim
        missing=list(dict.fromkeys(i for i in ids if i not in self.rows))
        if missing:
            self.rows.update(zip(missing,self.b.token_embeddings(missing)))
        k=len(self.user)
        emb=np.concatenate(([self.rows[i] for i in ids[:k]],prefix,[self.rows[i] for i in ids[k:]]))
        return self.whole(ids,emb,True)

    def step(self, entries, pos):
        # entries: (sequence index, token list); each returns one next-token distribution.
        t=[]; p=[]; s=[]; w=[]; keys=[]
        for k,ids in entries:
            t.extend(ids); p.extend(range(pos[k],pos[k]+len(ids)))
            s.extend([k]*len(ids)); w.extend([0]*(len(ids)-1)+[1]); keys.append(k)
            pos[k]+=len(ids)
        assert max(pos)<=512
        result={}
        offset=0
        for start in range(0,len(t),256):
            pack=[np.asarray(a[start:start+256],dt) for a,dt in
                  ((t,np.int32),(p,np.int32),(s,np.int32),(w,np.int8))]
            nout=int(pack[-1].sum())
            top=np.empty(nout,np.int32); scores=np.empty((nout,4),np.float32)
            rc=self.lib.r5_step(self.b.h,self.pool,len(pack[0]),*[a.ctypes.data for a in pack],
                                top.ctypes.data,self.words.ctypes.data,scores.ctypes.data)
            if rc: raise RuntimeError(f'llama_decode rc={rc}, positions={pos}')
            for j in range(nout):
                result[keys[offset+j]]=(int(top[j]),scores[j])
            offset+=nout
        return result

    def many(self,texts,mode,budget,max_answer_tokens=0):
        assert 0<len(texts)<=WIDTH and budget>=0
        if mode=='raw':
            rows=[]
            for text in texts:
                t=time.perf_counter()
                scores=self.whole(self.ids(text,mode,0))[self.words]
                rows.append(self.output(scores,[],0,False,t,False))
            return rows
        if self.pool is None:
            self.pool=self.lib.r5_pool(self.b.h)
            if not self.pool: raise RuntimeError('Could not allocate parallel KV context')
        t=time.perf_counter()
        self.lib.r5_clear(self.pool)
        n=len(texts); pos=[0]*n; counts=[0]*n; early=[False]*n
        answers=[[] for _ in texts]; closed=[not budget]*n; rows=[None]*n
        z=self.step([(i,self.ids(txt,mode,budget)) for i,txt in enumerate(texts)],pos)
        while z:
            entries=[]
            for k,(top,scores) in z.items():
                if not closed[k]:
                    if top==self.close_think or top in self.eogs or counts[k]==budget:
                        early[k]=top==self.close_think or top in self.eogs
                        closed[k]=True
                        # At the cap inject only structural delimiter/newlines, never a hint.
                        entries.append((k,self.close_tail))
                    else:
                        counts[k]+=1; entries.append((k,[top]))
                elif max_answer_tokens and top not in self.eogs and len(answers[k])<max_answer_tokens:
                    answers[k].append(top)
                    if len(answers[k])<max_answer_tokens:
                        entries.append((k,[top]))
                    else:
                        rows[k]=self.output(scores,answers[k],counts[k],early[k],t,True)
                else:
                    rows[k]=self.output(scores,answers[k],counts[k],early[k],t,bool(max_answer_tokens))
            z=self.step(entries,pos) if entries else {}
        return rows

    def output(self,z,answer,count,early,t,gen):
        r=dict(margin=float(z[0])-float(z[1]),bare_margin=float(z[2])-float(z[3]),
               tokens=count,closed_early=early,answer_tokens=len(answer))
        if gen:
            r['answer']=self.b.detokenize(answer) if answer else ''
        r['wall_ms']=(time.perf_counter()-t)*1000
        return r

    def query_many(self,texts,mode='native',budget=0):
        return self.many(texts,mode,budget)

    def generate_many(self,texts,budget,max_answer_tokens):
        return self.many(texts,'native',budget,max_answer_tokens)

    def gate(self):
        h=self.hidden('A reading.','native')
        hp=self.hidden('A reading.','native',np.zeros((0,self.dim),np.float32))
        assert np.array_equal(h,hp)
        texts=['Which is longer, a day or an hour?','Is ice cold?']
        a=self.query_many(texts,'native',8)
        b=self.query_many(texts,'native',8)
        assert [r['margin'] for r in a]==[r['margin'] for r in b]
        return dict(hidden_embedding_equal=True,matched_batch_replay=True,margins=[r['margin'] for r in a])


def serve(conn,model,log_path):
    e=None
    try:
        e=Local(model,log_path)
        conn.send((True,e.identity))
        while True:
            op,args,kw=conn.recv()
            if op=='close': break
            conn.send((True,getattr(e,op)(*args,**kw)))
    except BaseException:
        conn.send((False,traceback.format_exc()))
    finally:
        if e: e.close()
        conn.close()


class Engine:
    """Keep PyTorch/Intel OpenMP in the CPU process and llama.cpp/LLVM in its own worker."""
    def __init__(self,model,log_path):
        ctx=mp.get_context('spawn')
        self.conn,child=ctx.Pipe()
        self.child=ctx.Process(target=serve,args=(child,model,log_path))
        self.child.start(); child.close()
        self.identity=self.recv()
        self.dim=self.identity['dim']

    def recv(self):
        ok,value=self.conn.recv()
        if not ok: raise RuntimeError(value)
        return value

    def __getattr__(self,name):
        if name not in ('hidden','gate','query_many','generate_many'): raise AttributeError(name)
        def call(*args,**kw):
            self.conn.send((name,args,kw))
            return self.recv()
        return call

    def query(self,text,mode='native',budget=0):
        return self.query_many([text],mode,budget)[0]

    def generate(self,text,budget,max_answer_tokens):
        return self.generate_many([text],budget,max_answer_tokens)[0]

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        if self.child.is_alive():
            try: self.conn.send(('close',(),{}))
            except (BrokenPipeError,EOFError,OSError): pass
        self.conn.close()
        self.child.join()
