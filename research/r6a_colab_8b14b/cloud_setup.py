"""Prepare the named Colab runtime using immutable public revisions."""
import importlib.metadata as md
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path('/content/r6a')
ROOT.mkdir(exist_ok=True)
probe = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,driver_version',
                                 '--format=csv,noheader'], text=True).strip()
assert 'T4' in probe or 'L4' in probe, probe
print(probe, flush=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==4.57.1',
                'bitsandbytes==0.48.2', 'accelerate==1.11.0',
                'huggingface_hub>=0.34.0,<1.0'], check=True)
from huggingface_hub import snapshot_download

revisions = {'8B':'b968826d9c46dd6066d109eabc6255188de91218',
             '14B':'40c069824f4251a91eefaf281ebe4c544efd3e18'}
sizes = ['8B', '14B'] if 'L4' in probe else ['8B']
if os.getenv('R6A_ONLY_14B') == '1':
    assert 'L4' in probe
    sizes = ['14B']
for size in sizes:
    model = 'Qwen/Qwen3-'+size
    snapshot_download(model, revision=revisions[size], max_workers=4,
                      allow_patterns=['*.safetensors', '*.json', '*.txt', '*.jinja'])
    print(model, revisions[size], 'downloaded', flush=True)
(ROOT/'setup.json').write_text(json.dumps({'gpu':probe, 'sizes':sizes, 'revisions':revisions,
    'packages':{x:md.version(x) for x in ['torch','transformers','bitsandbytes','accelerate','huggingface_hub']}}))
