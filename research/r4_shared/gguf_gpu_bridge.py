"""Frozen Qwen3 GGUF inference on CUDA0 (llama.cpp b6800, Windows x64).

Input positions start at zero. `forward` appends to the current history and
returns logits predicting the next token. `generate`, `score`, and `hidden`
start new histories. No method inserts a chat template or BOS implicitly.
One open bridge per process; instances are intended for a single caller.
"""
import ctypes as C
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np


ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / 'llama_cuda'
MODELS = {s: ROOT / 'models' / f'Qwen_Qwen3-{size}-Q4_K_M.gguf'
          for s, size in [('2b', '1.7B'), ('4b', '4B')]}
_dll, _dll_dirs = None, []


def build_native():
    """Rebuild the small by-value ABI shim against the pinned release headers."""
    gpp = shutil.which('g++')
    if not gpp:
        raise RuntimeError('MinGW-w64 g++ required to rebuild r4_llama.dll')
    libs = [RUNTIME / name for name in ('llama.dll', 'ggml.dll', 'ggml-base.dll')]
    output = ROOT / 'r4_llama.dll'
    subprocess.run([gpp, '-std=c++17', '-O2', '-shared', '-static', '-static-libgcc',
                    '-static-libstdc++', '-I', str(RUNTIME/'include'),
                    str(ROOT/'r4_llama.cpp'), *map(str, libs), '-Wl,--whole-archive',
                    '-lwinpthread', '-Wl,--no-whole-archive', '-o', str(output)], check=True)
    return output


def _library():
    global _dll
    if _dll is None:
        _dll_dirs.append(os.add_dll_directory(str(RUNTIME)))
        # b6800's plugin loader uses legacy LoadLibraryW. Load the CUDA plugin
        # with Python's DLL-load-directory flags so its side-by-side cuBLAS is used.
        _dll_dirs.extend(C.CDLL(str(RUNTIME/name)) for name in ('libomp140.x86_64.dll','ggml-cuda.dll'))
        path = ROOT / 'r4_llama.dll'
        if not path.exists():
            build_native()
        lib = C.CDLL(str(path))
        ptr, s, i = C.c_void_p, C.c_char_p, C.c_int
        signatures = {
            'error': (s, []), 'open': (ptr, [s,s,s,i,i,i,i]), 'close': (None, [ptr]),
            'dim': (i,[ptr]), 'nv': (i,[ptr]), 'device': (s,[ptr]), 'etype': (s,[ptr]),
            'tokenize': (i,[ptr,s,i,i,ptr,i]), 'piece': (i,[ptr,i,ptr,i]),
            'reset': (None,[ptr]), 'rows': (i,[ptr,ptr,i,ptr]),
            'forward': (i,[ptr,ptr,ptr,i,ptr,ptr]),
        }
        for name, (result, args) in signatures.items():
            fn = getattr(lib, 'r4_'+name)
            fn.argtypes, fn.restype = args, result
        _dll = lib
    return _dll


class GGUFBridge:
    def __init__(self, model='2b', *, ctx=512, kv='f16', batch=512, ubatch=128, log_path=None):
        self.model_path = MODELS.get(str(model).lower(), Path(model)).resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(self.model_path)
        if kv not in ('f16','q8_0') or min(ctx, batch, ubatch) < 1:
            raise ValueError("expected kv='f16' or 'q8_0' and positive dimensions")
        self.ctx, self.batch, self.ubatch = int(ctx), min(int(ctx), int(batch)), min(int(ctx), int(batch), int(ubatch))
        self.lib = _library()
        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        self.h = self.lib.r4_open(os.fsencode(self.model_path), os.fsencode(RUNTIME),
                                  os.fsencode(log_path) if log_path else None,
                                  self.ctx, self.batch, self.ubatch, kv=='q8_0')
        if not self.h:
            self._err()
        self.dim = self.lib.r4_dim(self.h)
        self.vocab_size = self.lib.r4_nv(self.h)
        self.device = self.lib.r4_device(self.h).decode()
        self.embedding_type = self.lib.r4_etype(self.h).decode()
        self.pos = 0

    def _err(self):
        raise RuntimeError(self.lib.r4_error().decode(errors='replace'))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if self.h:
            self.lib.r4_close(self.h)
            self.h = None

    def _active(self):
        if not self.h:
            raise RuntimeError('bridge is closed')

    def reset(self):
        self._active()
        self.lib.r4_reset(self.h)
        self.pos = 0

    def tokenize(self, text, add_special=False):
        self._active()
        raw = text.encode('utf-8')
        a = np.empty(max(4, len(raw)+4), dtype=np.int32)
        n = self.lib.r4_tokenize(self.h, raw, len(raw), add_special, a.ctypes.data, len(a))
        if n < 0:
            a = np.empty(-n, dtype=np.int32)
            n = self.lib.r4_tokenize(self.h, raw, len(raw), add_special, a.ctypes.data, len(a))
        if n < 0:
            raise RuntimeError('native tokenization failed')
        return a[:n].tolist()

    def _ids(self, ids):
        a = np.asarray(ids)
        if a.ndim!=1 or not len(a) or a.dtype.kind not in 'iu' or a.min()<0 or a.max()>=self.vocab_size:
            raise ValueError('expected nonempty vector of valid token IDs')
        return np.ascontiguousarray(a,dtype=np.int32)

    def detokenize(self, ids):
        self._active()
        a = self._ids(ids)
        out = bytearray()
        for token in a:
            b = C.create_string_buffer(64)
            n = self.lib.r4_piece(self.h, int(token), b, len(b))
            if n<0:
                b = C.create_string_buffer(-n)
                n = self.lib.r4_piece(self.h, int(token), b, len(b))
            if n<0:
                raise RuntimeError('token piece decode failed')
            out.extend(b.raw[:n])
        return bytes(out).decode('utf-8',errors='replace')

    def token_embeddings(self, ids):
        """Read and dequantize actual GGUF token_embd.weight rows on the CPU."""
        self._active()
        a = self._ids(ids)
        out = np.empty((len(a),self.dim),np.float32)
        if self.lib.r4_rows(self.h,a.ctypes.data,len(a),out.ctypes.data):
            self._err()
        return out

    def forward(self, *, tokens=None, embd=None, text=None, return_hidden=False):
        """Append exactly one input kind; return last logits or (logits, hidden)."""
        self._active()
        if sum(v is not None for v in (tokens, embd, text))!=1:
            raise ValueError('provide exactly one of tokens, embd, text')
        if text is not None:
            tokens = self.tokenize(text)
        soft = embd is not None
        a = np.ascontiguousarray(embd,dtype=np.float32) if soft else self._ids(tokens)
        if soft and (a.ndim!=2 or a.shape[1]!=self.dim or not len(a) or not np.isfinite(a).all()):
            raise ValueError(f'expected finite float32 matrix [slots,{self.dim}]')
        if self.pos+len(a)>self.ctx:
            raise ValueError('input exceeds configured context; reset before a new window')
        result = np.empty(self.vocab_size,np.float32)
        hidden = np.empty(self.dim,np.float32) if return_hidden else None
        j = 0
        while j<len(a):
            k = min(j+self.batch,len(a))
            # b6800 outputs every row during embeddings mode. For large prompts
            # enable it only on the final row to avoid a [prompt,vocab] transfer.
            if return_hidden and k==len(a) and k-j>16:
                k -= 1
            end = k==len(a)
            addr = a[j:k].ctypes.data
            if self.lib.r4_forward(self.h, None if soft else addr, addr if soft else None,
                                   k-j, result.ctypes.data if end else None,
                                   hidden.ctypes.data if end and return_hidden else None):
                self.reset()
                self._err()
            self.pos += k-j
            j = k
        return (result, hidden) if return_hidden else result

    def hidden(self, **prefix):
        """Last position of the final normalized hidden state before the LM head."""
        self.reset()
        return self.forward(**prefix,return_hidden=True)[1]

    @staticmethod
    def _choose(logits, temperature, rng):
        if not temperature:
            return int(np.argmax(logits))
        scaled = (logits.astype(np.float64)-logits.max())/temperature
        p = np.exp(scaled)
        return int(rng.choice(len(p),p=p/p.sum()))

    def generate(self, *, tokens=None, embd=None, text=None, n=2, temperature=0., seed=0, return_hidden=False):
        """Fixed-count decode (EOS included); timings end when each ID is available."""
        if n<1 or temperature<0 or not math.isfinite(temperature):
            raise ValueError('n must be positive; temperature finite and nonnegative')
        selected, clocks = [], []
        rng = np.random.default_rng(seed) if temperature else None
        t0 = time.perf_counter_ns()
        self.reset()
        prefix = dict(tokens=tokens, embd=embd, text=text)
        for i in range(n):
            want_hidden = return_hidden and i==n-1
            value = self.forward(**prefix, return_hidden=want_hidden)
            logits = value[0] if want_hidden else value
            token = self._choose(logits, temperature, rng)
            clocks.append(time.perf_counter_ns()); selected.append(token)
            prefix = dict(tokens=[token])
        result = dict(tokens=selected,text=self.detokenize(selected),ttft_ms=(clocks[0]-t0)/1e6,
                      tpot_ms=[(b-a)/1e6 for a,b in zip(clocks,clocks[1:])],
                      wall_ms=(time.perf_counter_ns()-t0)/1e6)
        if return_hidden:
            result.update(logits=logits,hidden=value[1])
        return result

    def score(self, targets, *, tokens=None, embd=None, text=None):
        """Teacher-forced log P(target_i | prefix, earlier targets), natural logs."""
        ids = self._ids(targets)
        self.reset()
        logits = self.forward(tokens=tokens,embd=embd,text=text)
        scores=[]
        for i, token in enumerate(ids):
            peak = float(logits.max())
            scores.append(float(logits[token])-peak-math.log(np.exp(logits.astype(np.float64)-peak).sum()))
            if i+1<len(ids):
                logits = self.forward(tokens=[token])
        return dict(logprobs=scores, logprob=sum(scores), ppl=math.exp(-sum(scores)/len(scores)))
