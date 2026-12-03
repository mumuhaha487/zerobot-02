"""Watch the previously launched owned T4 job and release after local verification."""
from datetime import datetime, timezone
import json
import time
from replay_cloud import HERE, REMOTE, cli, inputs, release, require, sessions, verify

RAW=HERE/'raw'
AUDIT=RAW/'session_audit.json'
def event(name, detail, **fields):
    rec=json.loads(AUDIT.read_text(encoding='utf-8'))
    date=datetime.now(timezone.utc).isoformat()
    rec['events'].append({'event':name,'utc':date,'detail':detail})
    rec.update(fields)
    if fields.get('released'):
        rec['verified_utc']=date
    AUDIT.write_text(json.dumps(rec,ensure_ascii=False,indent=2)+'\n', encoding='utf-8')

def main():
    own,_,orphans=sessions()
    require(own and 'T4' in own[1], 'not the expected named T4 assignment')
    req=inputs()
    deadline=time.monotonic()+75*60
    ok=False
    try:
        while time.monotonic() < deadline:
            rc,_=cli(['download',REMOTE+'/8B-meta.json', RAW/'inflight-meta.json'],check=False)
            if not rc:
                m=json.loads((RAW/'inflight-meta.json').read_bytes())
                if m.get('output_sha256'):
                    cli(['download',REMOTE+'/8B.jsonl',RAW/'8B.jsonl'],timeout=240)
                    (RAW/'inflight-meta.json').replace(RAW/'8B-meta.json')
                    n=verify(RAW,'8B',req,hardware='T4')
                    event('t4_local_verified',f'{n} unique requests; remote/local SHA-256: '+m['output_sha256'])
                    ok=True
                    break
            time.sleep(25)
        require(ok,'T4 watch deadline reached')
    finally:
        try:
            if not ok:
                cli(['download',REMOTE+'/8B.jsonl',RAW/'inflight.jsonl'],timeout=140,check=False)
        finally:
            release(own[0],orphans)
            event('t4_release_confirmed','colab stop -s round6a-run; colab sessions confirmed both name and original endpoint absent.',released=True)

if __name__=='__main__':
    main()
