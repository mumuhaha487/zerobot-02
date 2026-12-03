"""Prompt-free recurrent actor with an optional 48-cell spiking body."""
from __future__ import annotations

import ctypes as ct
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
F = np.float32
N, K, H = 48, 7, 12
LOG5 = float(np.log(5.0))
_KERNEL = None


def _kernel():
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    source = HERE / "organism_core.c"
    suffix = ".dll" if os.name == "nt" else ".so"
    sig = hashlib.sha256(source.read_bytes() + sys.platform.encode()).hexdigest()[:12]
    cache = HERE / "__pycache__"
    cache.mkdir(exist_ok=True)
    output = cache / ("organism_" + sig + suffix)
    if not output.exists():
        gcc = shutil.which("gcc") or shutil.which("clang")
        if not gcc:
            raise RuntimeError("A C99 compiler (gcc or clang) is needed for the body.")
        temp = output.with_name(f"{output.stem}_{os.getpid()}{suffix}")
        flags = [] if os.name == "nt" else ["-fPIC"]
        subprocess.run([gcc, "-std=c99", "-O3", "-shared", *flags, str(source),
                        "-o", str(temp)], check=True, capture_output=True)
        try:
            os.replace(temp, output)
        except PermissionError:
            if not output.exists():
                raise
            temp.unlink(missing_ok=True)
    func = ct.CDLL(str(output)).window
    fp = np.ctypeslib.ndpointer(dtype=F, flags="C_CONTIGUOUS")
    ip = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    up = np.ctypeslib.ndpointer(dtype=np.uint32, flags="C_CONTIGUOUS")
    func.argtypes = [fp, fp, fp, ip, ip, ip, fp, fp, up, ip]
    func.restype = None
    _KERNEL = func
    return func


def _hash(items):
    h = hashlib.sha256()
    for name, val in sorted(items):
        h.update(name.encode() + b"\0")
        if isinstance(val, np.ndarray):
            h.update(val.dtype.str.encode() + str(val.shape).encode() + val.tobytes())
        else:
            h.update(repr(val).encode())
        h.update(b"\0")
    return h.hexdigest()


class Organism:
    """step runs one world window. Learning credits the *previous* transition."""

    long_names = ("weight", "actor", "critic")

    def __init__(self, seed: int, mode: str, version: int = 1):
        if mode not in ("full", "scalar", "frozen", "noise") or version not in (1, 2):
            raise ValueError((mode, version))
        self.seed, self.mode, self.version, self.learning = int(seed), mode, version, True
        g = np.random.default_rng(seed)
        regions = np.arange(N) // 8
        self.target = np.empty((N, K), np.int32)
        for i in range(N):
            # Regional recurrence and inhibition, plus weak long-range connections.
            p = np.where(regions == i//8, 4.0, 1.0)
            p[i] = 0
            self.target[i] = g.choice(N, K, replace=False, p=p/p.sum())
        targets = self.target.ravel()
        self.incoming = np.argsort(targets, kind="stable").astype(np.int32)
        self.offset = np.r_[0, np.bincount(targets, minlength=N).cumsum()].astype(np.int32)
        self.weight = g.uniform(.45, 1.7, (N, K)).astype(F)
        self.weight[np.arange(N) % 8 >= 6] *= 2.4
        self.bias = g.normal(0, .85, N).astype(F)
        self.obs_w = g.normal(0, .40, (H, 8))
        rw = g.normal(0, 1, (H, H))
        self.rec_w = rw * (.78 / np.abs(np.linalg.eigvals(rw)).max())
        self.film_s = g.normal(0, .44, (H, 8))
        self.film_b = g.normal(0, .54, (H, 8))
        self.back_w = g.normal(0, .29, (6, H))
        self.ent_w = g.normal(0, .48, 6)
        self.intent_w = g.normal(0, .7, (2, 8))
        self.actor = g.normal(0, .11, (5, H+1))
        self.critic = np.zeros(9)
        if mode != "scalar":
            _kernel()
        self.reset_fast(seed)

    def reset_fast(self, seed: int):
        g = np.random.default_rng(seed)
        self.cells = np.zeros((4, N), F)
        self.cells[0] = g.uniform(-70, -60, N)
        self.cells[1] = .2*self.cells[0]
        self.rng = np.array([g.integers(1, 2**32-1, dtype=np.uint32)], np.uint32)
        self.elig = np.zeros((N, K), F)
        self.h = np.zeros(H)
        self.feedback = np.zeros(6)
        self.prev_obs = np.zeros(8)
        self.last_x = np.zeros(9)
        self.policy_trace = np.zeros_like(self.actor)
        self.value_trace = np.zeros_like(self.critic)
        self.prev_value = 0.
        self.has_prev = False
        self.safety_avg = .5
        self.last_entropy = .5
        self.threshold = .46
        self.tones = np.zeros(6)
        self.rate = np.zeros(6)

    def long_digest(self):
        return _hash([(n, getattr(self, n)) for n in self.long_names])

    def digest(self):
        return _hash(self.__dict__.items())

    def copy_long_from(self, other: Organism, parts: str = "all"):
        if self.seed != other.seed:
            raise ValueError("Synaptic and cortical coordinates require identical seeds.")
        names = {"body": ("weight",), "cortex": ("actor", "critic"),
                 "all": self.long_names}[parts]
        for n in names:
            getattr(self, n)[:] = getattr(other, n)

    def _credit(self, reward, next_value):
        td = float(np.clip(reward + .96*next_value - self.prev_value, -2, 2)) if self.has_prev else 0.
        da = float(np.tanh(2.5*reward + 1.8*td)) if self.has_prev else 0.
        if self.has_prev and self.learning:
            self.critic += .035*td*self.value_trace
            self.actor += .048*td*self.policy_trace
            np.clip(self.actor, -5, 5, out=self.actor)
            if self.mode in ("full", "noise"):
                self.weight += (.023*da)*np.clip(self.elig, -6, 6)
                np.clip(self.weight, .10, 5.0, out=self.weight)
        return td, da

    def terminal(self, reward: float):
        td, da = self._credit(float(reward), 0.)
        self.has_prev = False
        return {"td": td, "da": da}

    def step(self, obs: np.ndarray, reward: float, u: float, force: bool = False):
        o = np.asarray(obs, dtype=float)
        if o.shape != (8,):
            raise ValueError("Expected eight observations.")
        x = 2.*o-1.
        x[[4, 6]] = o[[4, 6]]
        fx = np.append(x, 1.)
        # A small, always-on bodily critic can price a transition even in sleep.
        value = float(self.critic @ fx)
        td, da = self._credit(float(reward), value)
        fatigue = float(o[3])
        if self.mode == "scalar":
            ne = float(o[5])
            serotonin = float(o[1])
        else:
            shock = float(np.mean(np.abs(o-self.prev_obs))) if self.has_prev else 0.
            ne = min(1., .52*o[5]+1.35*shock+.18*self.last_entropy)
            self.safety_avg += .075*(o[1]-self.safety_avg)
            serotonin = self.safety_avg
        ach = min(1., .16+.52*o[5]+.28*ne)
        mods = np.array([da, ne, serotonin, ach, fatigue])
        if self.mode == "scalar":
            body = x.copy()
        else:
            drive = np.array([5.0+4.6*ach+1.8*abs(o[6]),
                              8.7+4.4*o[4]+2.0*da,
                              6.1+4.0*o[5]+2.6*(1.-o[2]),
                              5.8+5.8*o[7]+2.2*(1.-o[1]),
                              8.3, 8.3])
            drive[4:] += self.intent_w @ x
            drive += self.feedback - self.tones - .95*fatigue
            counts = np.zeros(12, np.int32)
            _kernel()(self.cells, self.elig, self.weight, self.target, self.incoming,
                      self.offset, self.bias, np.asarray(drive, F), self.rng, counts)
            early, late = counts[:6], counts[6:]
            self.rate = (late+early)/1.6
            self.tones += .08*(np.clip(.055*(self.rate-16.), -1.4, 2.4)-self.tones)
            rates = np.tanh((self.rate-15.)/10.)
            body = np.r_[rates, np.tanh((late[1]-early[1]+late[3]-early[3])/9.),
                         np.tanh((late[4]-early[4]-late[5]+early[5])/9.)]
        competition = abs(body[4]-body[5])*.5
        salience = float(.34*np.max(np.abs(body[:6]))+.25*competition+
                         .19*ne+.19*o[7]+.11*o[5])
        threshold = float(self.threshold+.10*fatigue)
        external = bool(abs(o[4]) >= .92 or o[5] >= .94)
        fire = bool(force or external or salience >= threshold)
        self.threshold = float(np.clip(self.threshold+.048*(float(fire)-.54), .31, .69))
        self.policy_trace *= .66
        self.value_trace = .66*self.value_trace + fx/float(fx@fx)
        probs = np.array([1., 0., 0., 0., 0.])
        act, entropy = 0, 0.
        if fire:
            structured = body if self.mode != "noise" else np.zeros(8)
            gain = .44 if self.version == 1 else 1.25
            recurrent = self.obs_w@x + self.rec_w@self.h
            self.h = .18*self.h + .82*np.tanh(
                recurrent*(1.+.6*np.tanh(gain*(self.film_s@structured)))
                + gain*(self.film_b@structured))
            phi = np.append(self.h, 1.)
            logits = self.actor@phi
            probs = np.exp(logits-logits.max())
            probs /= probs.sum()
            act = min(4, int(np.searchsorted(np.cumsum(probs), u, side="right")))
            grad = -probs.copy()
            grad[act] += 1.
            self.policy_trace += np.outer(grad, phi)
            entropy = -float(probs @ np.log(probs))
            self.last_entropy = entropy/LOG5
            self.feedback = 1.8*np.tanh(self.back_w@self.h + self.ent_w*(self.last_entropy-.5))
        else:
            self.feedback *= .74
        self.last_x = fx
        self.prev_value, self.prev_obs, self.has_prev = value, o.copy(), True
        pad = np.tanh([.55*body[1]+.6*da+.25*(2*serotonin-1),
                       .8*(2*ne-1)+.25*body[3], .55*(body[4]-body[5])-.42*fatigue])
        return {"action": act, "fire": fire, "probs": probs, "state": body.copy(),
                "body": body, "hidden": self.h.copy(), "rate_hz": self.rate.copy(),
                "mods": mods, "pad": pad, "entropy": entropy, "salience": salience,
                "threshold": threshold, "external": external, "value": value,
                "td": td, "weights_rms": float(np.sqrt(np.mean(self.weight*self.weight)))}
