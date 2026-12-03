"""Prepare the VM using pinned model revisions and save package versions."""
import os
import subprocess
import sys
from pathlib import Path

remote = Path("/content/r8b")
remote.mkdir(exist_ok=True)
env8 = dict(os.environ, HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
            TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
worker8 = """
import json, sys, subprocess, time
from importlib.metadata import version
from pathlib import Path
import torch
root=Path('/content/r8b')
gpu=torch.cuda.get_device_properties(0)
assert any(k in gpu.name for k in ('T4','L4')),gpu.name
subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','-q',
                'transformers==4.57.6','peft==0.17.1','bitsandbytes>=0.45.5','accelerate>=1.3'],check=True)
from huggingface_hub import snapshot_download
for repo,rev in [('Qwen/Qwen3-4B','1cfa9a7208912126459214e8b04321603b3df60c'),
                 ('Qwen/Qwen3-1.7B','70d244cc86ccca08cf5af4e1e306ecf908b1ad5e')]:
    for attempt in range(3):
        try:
            path=snapshot_download(repo,revision=rev,token=False,allow_patterns=['*.json','*.txt','*.safetensors'],max_workers=3)
            print(repo,rev,path,flush=True)
            break
        except Exception as e:
            if attempt==2: raise
            print(repr(e),flush=True)
            time.sleep(4)
info=dict(gpu=gpu.name,vram=gpu.total_memory,python=sys.version,cuda=torch.version.cuda,
          packages={k:version(k) for k in ['torch','transformers','peft','bitsandbytes','accelerate','huggingface_hub']})
(root/'environment.json').write_text(json.dumps(info,indent=2))
print('SETUP_COMPLETE',info)
"""
with (remote / "setup.log").open("w") as out:
    process8 = subprocess.Popen([sys.executable, "-u", "-c", worker8], env=env8,
                                stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
print("Setup PID", process8.pid)
