"""Audit every tensor and the single-sequence KV layout of the pinned GGUFs."""
import argparse
from collections import Counter
import json
import math
import mmap
from pathlib import Path
import struct


ROOT = Path(__file__).resolve().parent
SHARED = ROOT.parent / "r4_shared"
META_TYPES = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
# Entries are (name, elements/block, bytes/block), including quantizer scales.
QUANTS = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18),
          3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24),
          8: ("Q8_0", 32, 34), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
          12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210)}


class Header:
    def __init__(self, data):
        self.data = data
        self.pos = 0

    def scalar(self, fmt):
        value = struct.unpack_from("<" + fmt, self.data, self.pos)[0]
        self.pos += struct.calcsize("<" + fmt)
        return value

    def string(self, keep=True):
        n = self.scalar("Q")
        start = self.pos
        self.pos += n
        if self.pos > len(self.data):
            raise ValueError("String exceeds file size")
        if keep:
            return self.data[start:self.pos].decode("utf-8")

    def meta(self, typ):
        if typ in META_TYPES:
            return self.scalar(META_TYPES[typ])
        if typ == 8:
            return self.string()
        if typ == 9:
            elem, n = self.scalar("I"), self.scalar("Q")
            if elem in META_TYPES:
                self.pos += n * struct.calcsize("<" + META_TYPES[elem])
            elif elem == 8:
                for _ in range(n):
                    self.string(False)
            else:
                raise ValueError(f"Invalid GGUF array element type: {elem}")
            return {"count": n}
        raise ValueError(f"Unknown metadata type: {typ}")


def inspect_model(path):
    path = Path(path)
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        r = Header(data)
        assert r.data[:4] == b"GGUF"
        r.pos = 4
        assert r.scalar("I") == 3
        count, fields = r.scalar("Q"), r.scalar("Q")
        meta = {}
        for _ in range(fields):
            key = r.string()
            meta[key] = r.meta(r.scalar("I"))
        rows = []
        for _ in range(count):
            name = r.string()
            dims = [r.scalar("Q") for _ in range(r.scalar("I"))]
            typ = r.scalar("I")
            offset = r.scalar("Q")
            q, blk, stride = QUANTS[typ]
            assert dims[0] % blk == 0
            rows.append(dict(name=name, dims=dims, quant=q, data_offset=offset,
                             nbytes=(math.prod(dims) // blk) * stride))
        align = meta.get("general.alignment", 32)
        header_size = (r.pos + align - 1) // align * align
        size = len(data)
    rows.sort(key=lambda x: x["data_offset"])
    assert rows[0]["data_offset"] == 0
    for i, row in enumerate(rows):
        off = row["data_offset"]
        limit = rows[i+1]["data_offset"] if i+1 < count else size-header_size
        row["file_offset"] = off + header_size
        row["padding"] = limit - off - row["nbytes"]
        assert off % align == 0 and 0 <= row["padding"] < align
    arch = meta["general.architecture"]
    h, layers = meta[f"{arch}.embedding_length"], meta[f"{arch}.block_count"]
    qh, kvh = meta[f"{arch}.attention.head_count"], meta[f"{arch}.attention.head_count_kv"]
    k, v = (meta.get(f"{arch}.attention.{t}_length", h // qh) for t in ("key", "value"))
    assert k % 32 == 0 and v % 32 == 0
    vocab = meta["tokenizer.ggml.tokens"]["count"]
    emb = next(r for r in rows if r["name"] == "token_embd.weight")
    assert emb["dims"] == [h, vocab]
    totals, layer_bytes = Counter(), Counter()
    for row in rows:
        totals[row["quant"]] += row["nbytes"]
        if row["name"].startswith("blk."):
            layer_bytes[int(row["name"].split(".")[1])] += row["nbytes"]
    assert len(layer_bytes) == layers
    weights, padding = sum(totals.values()), sum(r["padding"] for r in rows)
    assert weights + padding + header_size == size
    kv_bytes = {}
    for slots in (512, 1024, 2048, 4096):
        nval = slots * layers * kvh * (k + v)
        kv_bytes[slots] = dict(f16=nval * 2, q8_0=nval // 32 * 34)
    out = next((r for r in rows if r["name"] == "output.weight"), None)
    return dict(filename=path.name, arch=arch, hidden_dim=h, vocab_size=vocab, layers=layers,
                q_heads=qh, kv_heads=kvh, key_dim=k, value_dim=v, context_train=meta[f"{arch}.context_length"],
                n_tensors=count, stored_parameters=sum(math.prod(r["dims"]) for r in rows),
                file_bytes=size, header_aligned_bytes=header_size,
                tensor_bytes=weights, padding_bytes=padding, quant_bytes=totals, layer_bytes=layer_bytes,
                token_embedding_bytes=emb["nbytes"], output_weight_bytes=out["nbytes"] if out else 0,
                tied_output=out is None,
                kv_bytes=kv_bytes, tensors=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"tensor_audit.json")
    args = parser.parse_args()
    models = json.loads((SHARED/"manifest.json").read_text(encoding="utf-8"))["models"]
    audit = {alias: inspect_model(SHARED/m["path"]) for alias, m in models.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    for alias, v in audit.items():
        print(alias, v["n_tensors"], v["tensor_bytes"], v["kv_bytes"])


if __name__ == "__main__":
    main()
