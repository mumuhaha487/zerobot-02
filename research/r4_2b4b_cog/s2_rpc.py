"""Isolate llama.cpp's LLVM OpenMP DLL from PyTorch's Intel OpenMP DLL on Windows."""
import multiprocessing as mp
from pathlib import Path
import sys
import traceback


def _serve(pipe, scale, options):
    try:
        from s2_gpu import SHARED, WholeBridge
        sys.path.insert(0,str(SHARED))
        from gguf_gpu_bridge import GGUFBridge
        with GGUFBridge(scale,**options) as raw:
            b=WholeBridge(raw)
            pipe.send((True,{k:getattr(b,k) for k in
                             ("dim","device","ctx","batch","ubatch","model_path","vocab_size")}))
            while True:
                op,args,kw=pipe.recv()
                if op=="close":
                    pipe.send((True,None))
                    break
                result=getattr(b,op)(*args,**kw)
                pipe.send((True,result))
    except BaseException:
        pipe.send((False,traceback.format_exc()))
    finally:
        pipe.close()


class RemoteBridge:
    def __init__(self,scale,**options):
        ctx=mp.get_context("spawn")
        self.pipe,child=ctx.Pipe()
        self.proc=ctx.Process(target=_serve,args=(child,scale,options))
        self.proc.start()
        child.close()
        self.__dict__.update(self._receive())
        from collections import Counter
        self.calls=Counter()
        self.longest=0
        self.pos=0

    def _receive(self):
        ok,value=self.pipe.recv()
        if not ok:
            self.proc.join()
            raise RuntimeError(value)
        return value

    def _rpc(self,op,*args,**kw):
        self.pipe.send((op,args,kw))
        return self._receive()

    def tokenize(self,text):
        return self._rpc("tokenize",text)

    def detokenize(self,ids):
        return self._rpc("detokenize",ids)

    def token_embeddings(self,ids):
        return self._rpc("token_embeddings",ids)

    def reset(self):
        self._rpc("reset")
        self.pos=0

    def forward(self,**kw):
        n=len(kw["embd"] if "embd" in kw else kw["tokens"])
        result=self._rpc("forward",**kw)
        self.calls["embd" if "embd" in kw else "text"]+=1
        self.calls["prefill" if self.pos==0 else "append"]+=1
        self.pos+=n
        self.longest=max(self.longest,n)
        return result

    def __enter__(self):
        return self

    def __exit__(self,*args):
        try:
            if self.proc.is_alive():
                self._rpc("close")
        finally:
            self.pipe.close()
            self.proc.join()
