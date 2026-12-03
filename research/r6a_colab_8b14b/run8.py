import os
import subprocess
import sys
subprocess.run([sys.executable,'-u','/content/r6a/cloud_runner.py','8B'],
               env={**os.environ, 'TOKENIZERS_PARALLELISM':'false',
                    'HF_HUB_OFFLINE':'1','PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'},
               check=True)
