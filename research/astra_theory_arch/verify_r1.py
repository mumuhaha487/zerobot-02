"""Reproduce Round 1 calculations. Optional GGUF validation reads only the header."""

import argparse
import cmath
import math
import re
import urllib.request
from collections import Counter
from pathlib import Path


MIB = 1 << 20
REV = "764b144160884ab347c3bccf7c725de5079dd8a9"
URL = f"https://huggingface.co/QuantFactory/gemma-2-9b-GGUF/resolve/{REV}/gemma-2-9b.Q4_K_M.gguf"
FILE_BYTES = 5_761_057_664
HEADER_BYTES = 6_056_832
BLOCK_HIST = {111_534_080: 16, 113_426_432: 5, 124_780_544: 5, 126_672_896: 16}


def kv_bytes(slots, bounded_local=True):
    local = min(slots, 4096) if bounded_local else slots
    return 2 * 2 * 8 * 256 * 21 * (slots + local)


def viability_kernel():
    current = {(e, p) for e in range(1, 4) for p in range(2)}
    while True:
        nxt = set()
        for e, p in current:
            successors = {(e - 1, 1 - p)}
            if p == 0:
                successors.add((min(3, e + 1), 1))
            if successors & current:
                nxt.add((e, p))
        if nxt == current:
            return current
        current = nxt


def numerical_checks():
    n, e = 100_000, 8_000_000
    body = 28 * e + 8 * (n + 1) + 47 * n
    tensor = sum(size * count for size, count in BLOCK_HIST.items()) + 752_640_000 + 14_336
    assert tensor + HEADER_BYTES == FILE_BYTES and sum(BLOCK_HIST.values()) == 42
    assert [kv_bytes(c) // MIB for c in (512, 1024, 2048, 8192)] == [168, 336, 672, 2016]
    assert kv_bytes(8192, False) == 2688 * MIB
    assert 4 * 3584 * 129 + 3584 == 1_852_928 and 2 * 2 * 4 * 8 * 3584 == 458_752
    assert 2 * 42 * 8 * 4 * 256 * 129 == 88_768_512
    assert kv_bytes(5) == 1_720_320
    assert body == 229_500_008 and viability_kernel() == {(1, 0), (2, 0), (2, 1), (3, 0), (3, 1)}
    retention = (1 - 2 * 1e-5) ** 1000
    assert 0.9801 < retention < 0.9803
    assert math.isclose(math.exp(-0.001 / 2) ** 1000, math.exp(-1 / 2))
    bits = 64 * (1 + 0.1 * math.log2(0.1) + 0.9 * math.log2(0.9))
    prob = sum(math.comb(32, k) for k in range(24, 33)) / 2**32
    assert 0.00350 < prob < 0.00351 and math.ceil(bits) == 34
    # Equal spike counts; only the phase difference should survive a common time shift.
    omega = 2 * math.pi / 40
    for start in (0, 3, 17, 29):
        ref = sum(cmath.exp(1j * omega * (start + t)) for t in (0, 40, 80, 120)) / 4
        for lag, expected in ((0, 1), (20, -1)):
            code = sum(cmath.exp(1j * omega * (start + lag + t)) for t in (0, 40, 80, 120)) / 4
            assert math.isclose((ref.conjugate() * code).real, expected)
    print(f"Body: {body:,} B = {body/MIB:.3f} MiB; GGUF tensor spans: {tensor:,} B")
    print(f"All GPU, 512 slots, before runtime: {(tensor+kv_bytes(512))/MIB:.4f} MiB")
    print(f"KV 512/1024/2048/8192: {[kv_bytes(c)//MIB for c in (512,1024,2048,8192)]} MiB")
    print(f"Viability kernel: {sorted(viability_kernel())}")
    print(f"Ergodic chain contrast: {retention:.6f}; memory bound: {bits:.6f} bits")
    print(f"Eligibility at 0.2/1/4 s: {[round(math.exp(-d/2),6) for d in (.2,1,4)]}")
    print(f"Fair-coin upper tail (24/32): {prob:.8f}; arithmetic checks passed")


class HeaderReader:
    def __init__(self, data):
        self.data = memoryview(data)
        self.pos = 0

    def take(self, n):
        assert 0 <= n <= len(self.data) - self.pos, "incomplete GGUF header"
        i = self.pos
        self.pos += n
        return self.data[i:self.pos]

    def integer(self, width):
        return int.from_bytes(self.take(width), "little")

    def string(self):
        return self.take(self.integer(8))

    def skip(self, t, count=1):
        widths = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if t in widths:
            self.take(widths[t] * count)
        elif t == 8:
            for _ in range(count):
                self.string()
        elif t == 9:
            for _ in range(count):
                self.skip(self.integer(4), self.integer(8))
        else:
            raise ValueError(f"unknown GGUF metadata type {t}")


def check_gguf(source):
    if source == "remote":
        req = urllib.request.Request(URL, headers={"Range": "bytes=0-8388607"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            assert resp.status == 206 and resp.headers["Content-Range"] == f"bytes 0-8388607/{FILE_BYTES}"
            data = resp.read(8 * MIB)
    else:
        path = Path(source)
        assert path.stat().st_size == FILE_BYTES
        with path.open("rb") as stream:
            data = stream.read(8 * MIB)
    r = HeaderReader(data)
    assert r.take(4) == b"GGUF" and r.integer(4) == 3
    n, meta = r.integer(8), r.integer(8)
    align = 32
    for _ in range(meta):
        key, t = bytes(r.string()), r.integer(4)
        if key == b"general.alignment":
            assert t == 4
            align = r.integer(4)
        else:
            r.skip(t)
    spans = []
    for _ in range(n):
        name = bytes(r.string()).decode()
        r.take(8 * r.integer(4))  # Dimensions
        r.take(4)  # Tensor type
        spans.append((r.integer(8), name))
    base = (r.pos + align - 1) // align * align
    assert base == HEADER_BYTES and n == 464
    spans.sort()
    blocks, other = Counter(), {}
    for i, (offset, name) in enumerate(spans):
        end = spans[i + 1][0] if i + 1 < n else FILE_BYTES - base
        match = re.match(r"blk\.(\d+)\.", name)
        if match:
            blocks[int(match[1])] += end - offset
        else:
            other[name] = end - offset
    assert Counter(blocks.values()) == BLOCK_HIST
    assert other == {"token_embd.weight": 752_640_000, "output_norm.weight": 14_336}
    suffix = sum(blocks[i] for i in range(6, 42))
    assert suffix / MIB == 4060.21875
    suffix32 = sum(blocks[i] for i in range(10, 42))
    assert suffix32 / MIB == 3618.5078125
    assert (suffix32 + sum(other.values())) / MIB + 128 == 4464.294921875
    print(f"Verified GGUF v3: {n} tensors, data offset {base}, last 36 blocks {suffix/MIB:.5f} MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", metavar="FILE_OR_remote", help="also verify tensor spans against the pinned GGUF")
    args = parser.parse_args()
    numerical_checks()
    if args.gguf:
        check_gguf(args.gguf)
