"""Smoke test the official b6800 CLI and loopback server including CUDA offload."""
import argparse
import json
from pathlib import Path
import re
import socket
import subprocess as sp
import time
from urllib.request import Request, urlopen


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    out=ap.parse_args().out.resolve(); out.mkdir(parents=True,exist_ok=True)
    shared=Path(__file__).resolve().parents[1]/'r4_shared'
    rt=shared/'llama_cuda'
    common=['-m',str(shared/'models'/'Qwen_Qwen3-1.7B-Q4_K_M.gguf'),'-ngl','99','-c','512','-t','2','--no-warmup']
    prompt='The capital of France is'
    cli=sp.run([rt/'llama-cli.exe',*common,'-no-cnv','--no-display-prompt','--simple-io','-p',prompt,'-n','1','--temp','0'],
               input=b'',capture_output=True,timeout=30,creationflags=sp.CREATE_NO_WINDOW)
    (out/'cli.log').write_bytes(cli.stderr); (out/'cli.out').write_bytes(cli.stdout)
    cli.check_returncode()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0)); port=sock.getsockname()[1]
    base=f'http://127.0.0.1:{port}'
    with (out/'server.log').open('wb') as log:
        proc=sp.Popen([rt/'llama-server.exe',*common,'--host','127.0.0.1','--port',str(port),'-np','1'],
                      stdout=log,stderr=sp.STDOUT,creationflags=sp.CREATE_NO_WINDOW)
        try:
            for i in range(120):
                if proc.poll() is not None: raise RuntimeError('server exited before /health')
                try:
                    with urlopen(base+'/health',timeout=.5) as response:
                        if json.load(response).get('status')=='ok': break
                except OSError: pass
                time.sleep(.25)
            else: raise TimeoutError('server startup')
            req=Request(base+'/completion',json.dumps(dict(prompt=prompt,n_predict=1,temperature=0)).encode(),
                        headers={'Content-Type':'application/json'})
            with urlopen(req,timeout=20) as response:
                result=json.load(response)
        finally:
            proc.terminate(); proc.wait(timeout=10)
    logs=[(out/f'{s}.log').read_text(encoding='utf-8',errors='replace') for s in ('cli','server')]
    layers=[re.findall(r'offloaded (\d+/\d+) layers to GPU',x)[-1] for x in logs]
    cli_text=cli.stdout.decode(errors='replace').strip()
    record=dict(cli=cli_text,server=result['content'],n_predict=result['tokens_predicted'],layers=layers,
                server_timings=result['timings'])
    (out/'runtime_smoke.json').write_text(json.dumps(record,indent=2),encoding='utf-8'); print(record)
    if layers!=['29/29','29/29'] or result['tokens_predicted']!=1 or not result['content'].strip() or result['content'].strip() not in cli_text:
        raise AssertionError('CUDA CLI/server consistency gate failed')


if __name__=='__main__': main()
