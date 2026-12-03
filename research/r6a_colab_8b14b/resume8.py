"""Resume the owned worker after a notebook kernel restart, preserving committed batches."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

root = Path('/content/r6a')
for path in Path('/proc').glob('[0-9]*/cmdline'):
    try:
        args = path.read_bytes().split(b'\0')
        if b'/content/r6a/cloud_runner.py' in args and b'8B' in args:
            os.kill(int(path.parent.name),signal.SIGTERM)
    except (ProcessLookupError,FileNotFoundError,PermissionError):
        pass
time.sleep(2)
rows = [json.loads(s) for s in (root/'8B.jsonl').read_text().splitlines()]
assert len(rows)==len({r['id'] for r in rows})
assert not any(r['budget'] and r['task'] in ('T2','T4') for r in rows)
extra = ['<|fim_pad|>','<|repo_name|>','<|file_sep|>']
ledgers = [r for r in rows if 'answer' in r]
assert len(ledgers)==192 and not any(x in r['answer'] for r in ledgers for x in extra)
(root/'resume-audit.json').write_text(json.dumps({'rows_preserved':len(rows),'checked_ledgers':len(ledgers),
 'additional_eog_encounters':0,'positive_budget_cognitive_before_update':0}))
subprocess.run([sys.executable,'-u',str(root/'cloud_runner.py'),'8B'],
               env={**os.environ,'HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false',
                    'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'},check=True)
