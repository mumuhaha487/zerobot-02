"""Verify the local report, named inputs and replay traces; inventory the published files."""
import gzip
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from replay_cloud import inputs, verify

HERE = Path(__file__).resolve().parent
def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    req = inputs()
    paths = set()
    def add(rel):
        path = (HERE/rel).resolve()
        assert HERE in path.parents and path.is_file(), rel
        paths.add(path)
        return path
    def read(rel):
        return json.loads(add(rel).read_bytes())
    report = add('REPORT_R6A_L4_BREAKTHROUGH.md').read_text(encoding='utf-8')
    for link in re.findall(r'\]\(([^)]+)\)',report):
        path = add(link)
        if path.suffix=='.svg':
            assert ET.parse(path).getroot().tag.endswith('}svg')
    for p in HERE.glob('*.py'):
        add(p)
    read('body/regression_4b.json')
    read('perception/paired_worlds.json')
    read('raw/session_audit.json')
    assert read('raw/session_audit.json')['released'] is True
    telemetry = {}
    for size in ('8B','14B'):
        model = size.lower()
        if not (HERE/'raw'/(size+'.jsonl')).exists():
            continue
        n = verify(HERE/'raw',size,req)
        raw = add('raw/'+size+'.jsonl')
        assert read('raw/'+size+'-meta.json')['output_sha256'] == digest(raw)
        assert read('raw/tokens-'+size+'.json')['matched']==7794
        telemetry[size] = {'unique_remote_requests':n,'arm_traces':{}}
        for cfg in ('p0','p1_cal','p1_think','p1_think_cal'):
            analysis=read(f'body/{model}/{cfg}/analysis.json')
            for mode,obj in analysis['arms'].items():
                if mode=='stateless' and cfg!='p0':
                    continue
                key = 'stateless_p0' if mode=='stateless' else cfg+'/'+mode
                root=Path('body')/model/key
                add(root/'pure_praise.json')
                add(root/'primary.json')
                trace=add(root/'trials.jsonl.gz')
                with gzip.open(trace,'rb') as f:
                    num=sum(1 for line in f if json.loads(line))
                assert num==obj['recorded_sampled_actions'] and obj['independent_local_exact_blocks']==24
                telemetry[size]['arm_traces'][key]=num
            add(f'perception/{model}/{cfg}/readings.jsonl')
    for folder in ('cognitive','perception','figures','body'):
        for p in (HERE/folder).glob('*.json*'):
            add(p)
    for p in (HERE/'figures'/'qa').iterdir():
        if p.is_file():
            add(p)
    for p in (HERE/'raw').glob('cloud-lifecycle-*.json'):
        add(p)
    manifest={p.relative_to(HERE).as_posix():{'sha256':digest(p),'bytes':p.stat().st_size} for p in sorted(paths)}
    (HERE/'MANIFEST_R6A.json').write_text(json.dumps({'models':telemetry,'published_files':manifest},
                                        indent=2)+'\n',encoding='utf-8')
    print('Verified',len(manifest),'published files;',[(m,sum(t['arm_traces'].values())) for m,t in telemetry.items()])

if __name__=='__main__':
    main()
