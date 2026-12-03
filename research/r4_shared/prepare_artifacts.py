"""Fetch pinned Qwen3 GGUFs and the official b6800 Windows CUDA distribution."""
import argparse
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import shutil
import time
import zipfile

import requests

ROOT = Path(__file__).resolve().parent
TAG = "b6800"
COMMIT = "0398752dd450dfabdd1b9e289f6364c2600f6ab5"
BASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}"
MODELS = [
    ("2b", "1.7B", "dcb19155b962dbb6389f4691a982043a8e651022", "72c5c3cb38fa32d5256e2fe30d03e7a64c6c79e668ad84057e3bd66e250b24fb", 1282439584),
    ("4b", "4B", "cb76885dc66d50759b207c5a48c4e78dfa00c638", "fbe1d5edd4ce802ae3ae7c7e4ab7d09789d697fdac1fc7929f8df4ca3c41bae3", 2497280960),
]
ZIPS = [
    ("llama-b6800-bin-win-cuda-12.4-x64.zip", "5614648cd7561c14f7e33c3799089ccc07bfe1c58dc5c03b6e4114a2ebb1dd4a", 176824462),
    ("cudart-llama-bin-win-cuda-12.4-x64.zip", "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6", 391443627),
]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url, path, size, sha, workers):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size == size and digest(path) == sha:
        return
    chunks = path.parent / (path.name + ".chunks")
    chunks.mkdir(exist_ok=True)
    stride = 16 << 20
    offsets = range(0, size, stride)

    def download(start):
        end = min(start + stride, size) - 1
        target = chunks / str(start)
        if target.is_file() and target.stat().st_size == end - start + 1:
            return
        for retry in range(7):
            try:
                with requests.get(url, params={"part": f"{start}-{time.time_ns()}"},
                                  headers={"Range": f"bytes={start}-{end}"},
                                  stream=True, timeout=(20, 90)) as response:
                    response.raise_for_status()
                    if response.headers.get("content-range") != f"bytes {start}-{end}/{size}":
                        raise ValueError(f"Unexpected Content-Range: {response.headers.get('content-range')}")
                    with target.with_suffix(".tmp").open("wb") as out:
                        for block in response.iter_content(1 << 20):
                            out.write(block)
                if target.with_suffix(".tmp").stat().st_size != end - start + 1:
                    raise IOError("short range")
                target.with_suffix(".tmp").replace(target)
                return
            except Exception as exc:
                print(f"{path.name} range {start} retry {retry+1}: {exc!r}", flush=True)
                if retry == 6:
                    raise
                time.sleep(min(10, 1 + retry * 2))
    with cf.ThreadPoolExecutor(workers) as pool:
        list(pool.map(download, offsets))
    tmp = path.with_suffix(".assembling")
    with tmp.open("wb") as out:
        for start in offsets:
            with (chunks / str(start)).open("rb") as f:
                shutil.copyfileobj(f, out, 2 << 20)
    got = digest(tmp)
    if got != sha:
        raise IOError(f"{path.name}: expected {sha}, read {got}")
    tmp.replace(path)
    for start in offsets:
        (chunks / str(start)).unlink()
    chunks.rmdir()
    print(f"Verified: {path.name} {sha}", flush=True)


def runtime(spec, workers):
    name, sha, size = spec
    path = ROOT / "downloads" / name
    fetch(f"{BASE}/{name}", path, size, sha, workers)
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            target = ROOT / "llama_cuda" / Path(info.filename).name
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, target.open("wb") as dest:
                shutil.copyfileobj(src, dest, 2 << 20)


def headers():
    target = ROOT / "llama_cuda" / "include"
    target.mkdir(parents=True, exist_ok=True)
    entries = []
    for folder in ("ggml/include", "include"):
        listing = requests.get(f"https://api.github.com/repos/ggml-org/llama.cpp/contents/{folder}",
                               params={"ref": COMMIT}, timeout=20)
        listing.raise_for_status()
        entries.extend(e for e in listing.json() if e["type"] == "file")

    def get(entry):
        path = target / entry["name"]
        def valid(data):
            return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == entry["sha"]
        if path.is_file() and valid(path.read_bytes()):
            return
        response = requests.get(entry["download_url"], timeout=45)
        response.raise_for_status()
        if not valid(response.content):
            raise IOError(f"Invalid Git blob: {entry['name']}")
        path.write_bytes(response.content)
    with cf.ThreadPoolExecutor(8) as pool:
        list(pool.map(get, entries))
    return COMMIT


def model(spec, workers):
    alias, scale, revision, sha, size = spec
    stem = f"Qwen_Qwen3-{scale}"
    repo = f"bartowski/{stem}-GGUF"
    file = f"{stem}-Q4_K_M.gguf"
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{file}"
    path = ROOT / "models" / file
    mirror_revision = {"2b": "88c7af366a0a55ddfa728c2e91e1fd2f39a4f39e",
                       "4b": "d2ee19ea50ec8c2aace15db131ecc9ab9c831cd3"}[alias]
    mirror = f"https://modelscope.cn/models/{repo}/resolve/{mirror_revision}/{file}"
    fetch(mirror, path, size, sha, workers)
    return dict(alias=alias, family="Qwen3", base_model=f"Qwen/Qwen3-{scale}",
                variant="post-trained hybrid thinking/non-thinking (not Base)", quant="Q4_K_M",
                repository=repo, revision=revision, sha256=sha, size_bytes=size,
                filename=file, path=path.relative_to(ROOT).as_posix(), url=url, mirror_url=mirror)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, help="range workers per artifact")
    args = parser.parse_args()
    with cf.ThreadPoolExecutor(5) as pool:
        h = pool.submit(headers)
        zips = [pool.submit(runtime, s, args.workers) for s in ZIPS]
        models = [pool.submit(model, s, args.workers) for s in MODELS]
        rev = h.result()
        for f in zips:
            f.result()
        entries = [f.result() for f in models]
    import sys
    sys.path.insert(0, str(ROOT.parent / "r4_2b4b_hw"))
    from tensor_audit import inspect_model
    for m in entries:
        a = inspect_model(ROOT / m["path"])
        m.update({k: a[k] for k in ("hidden_dim", "vocab_size", "layers", "kv_heads", "key_dim", "value_dim")})
    manifest = {"schema": 1, "models": {m["alias"]: m for m in entries},
                "runtime": {"repository": "ggml-org/llama.cpp", "tag": TAG, "commit": rev,
                            "cuda": "12.4", "directory": "llama_cuda",
                            "archives": [{"filename": n, "url": f"{BASE}/{n}", "sha256": s, "size_bytes": b} for n, s, b in ZIPS]}}
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
