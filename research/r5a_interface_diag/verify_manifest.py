"""Check the delivered file bytes without loading a model or writing artifacts."""
from pathlib import Path
import hashlib
import json


def verify():
    root=Path(__file__).resolve().parent
    path=root/'results/manifest.json'
    expected=json.loads(path.read_bytes())['files']
    errors=[]
    for name,digest in expected.items():
        p=(root/name).resolve()
        if not p.is_relative_to(root) or not p.is_file():
            errors.append(name)
            continue
        with p.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
                errors.append(name)
    if errors:
        raise ValueError(f'{len(errors)} missing or changed artifacts: '+', '.join(errors[:20]))
    print(f'SHA-256 verified: {len(expected)} files')


if __name__=='__main__':
    verify()
