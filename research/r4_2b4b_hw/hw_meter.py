"""Board-wide NVML accounting; no polling subprocess or global packages."""
import ctypes as C
import json
import os
import threading
import time
from pathlib import Path

import numpy as np


class Memory(C.Structure):
    _fields_ = [(key, C.c_ulonglong) for key in ("total", "free", "used")]


class Board:
    def __init__(self):
        self.lib = C.WinDLL(str(Path(os.environ["SystemRoot"]) / "System32/nvml.dll"))
        self.handle = C.c_void_p()
        self.check(self.lib.nvmlInit_v2())
        self.check(self.lib.nvmlDeviceGetHandleByIndex_v2(0, C.byref(self.handle)))

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f"NVML status {code}")

    def read(self):
        mem = Memory()
        self.check(self.lib.nvmlDeviceGetMemoryInfo(self.handle, C.byref(mem)))
        return [time.perf_counter_ns(), mem.total, mem.free, mem.used]

    def close(self):
        self.lib.nvmlShutdown()


class Sampler:
    def __init__(self, interval=0.01):
        self.board = Board()
        self.interval = interval
        self.stop = threading.Event()
        self.rows = [self.board.read()]
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self.stop.wait(self.interval):
            self.rows.append(self.board.read())

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()
        self.rows.append(self.board.read())
        self.board.close()

    def summary(self, rows=None):
        rows = self.rows if rows is None else rows
        return dict(samples=len(rows), min_free=min(r[2] for r in rows),
                    max_used=max(r[3] for r in rows), total=rows[0][1],
                    start_free=rows[0][2], start_used=rows[0][3])


def stats(values):
    if not len(values):
        return None
    a = np.asarray(values, dtype=float)
    return dict(n=len(a), **dict(zip(("p50", "p95", "p99"), np.percentile(a, (50, 95, 99)))),
                max=float(a.max()), mean=float(a.mean()))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
