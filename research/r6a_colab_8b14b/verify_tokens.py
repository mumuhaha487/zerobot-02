"""Check every prompt against the R5 token assembly and published native template."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from jinja2 import Environment
import requests
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
REVISIONS = {'8B':'b968826d9c46dd6066d109eabc6255188de91218',
             '14B':'40c069824f4251a91eefaf281ebe4c544efd3e18'}

def check(size):
    rev = REVISIONS[size]
    base = 'https://huggingface.co/Qwen/Qwen3-'+size+'/resolve/'+rev+'/'
    def public(name):
        r = requests.get(base+name, timeout=90)
        r.raise_for_status()
        return r.content
    tokraw = public('tokenizer.json')
    t = Tokenizer.from_str(tokraw.decode())
    cfg = json.loads(public('tokenizer_config.json'))
    tmpl = Environment(trim_blocks=True, lstrip_blocks=True).from_string(cfg['chat_template'])
    @lru_cache(maxsize=4096)
    def enc(text):
        return t.encode(text, add_special_tokens=False).ids
    start, end, think, close = [enc(x) for x in ['<|im_start|>','<|im_end|>','<think>','</think>']]
    assert all(len(x)==1 for x in [start,end,think,close])
    tail0 = enc('\n\n')+close+enc('\n\n')
    checked = 0
    for name in ['cognitive','perception']:
        for s in (HERE/name/'requests.jsonl').read_text(encoding='utf-8').splitlines():
            r = json.loads(s)
            txt, b = r['prompt'], r['budget']
            chat = tmpl.render(messages=[{'role':'user','content':txt}],tools=None,
                               add_generation_prompt=True,enable_thinking=bool(b))
            if b and not chat.endswith('<think>\n'):
                chat+='<think>\n'
            user = enc('user\n'+txt)
            if name=='cognitive':
                assert user == enc('user\n')+enc(txt), r['id']
            ref = start+user+end+enc('\n')+start+enc('assistant\n')+think+(enc('\n') if b else tail0)
            assert ref==enc(chat), r['id']
            checked+=1
    assert checked==7794
    result={'model':'Qwen/Qwen3-'+size,'revision':rev,'matched':checked,
            'tokenizer_sha256':hashlib.sha256(tokraw).hexdigest(),
            'template_sha256':hashlib.sha256(cfg['chat_template'].encode()).hexdigest(),
            'cognitive_split_matches_runner':True,'published_template_matches_every_request':True}
    (HERE/'raw'/('tokens-'+size+'.json')).write_text(json.dumps(result, indent=2),encoding='utf-8')
    print(json.dumps(result))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('size',choices=list(REVISIONS))
    check(p.parse_args().size)
