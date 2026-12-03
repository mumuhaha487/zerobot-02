"""Post-hoc paired tests of probe readouts; no treating time bins as replicates."""
import csv
import gzip
from collections import defaultdict

from experiments import OUT, np, save
from stats_lab import paired, holm


def main():
    raw=defaultdict(list)
    with gzip.open(OUT/'e4_probes.csv.gz','rt',encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['branch'] in ('A0','B0','A1','B1'):
                raw[int(r['seed']),r['branch']].append(r)
    rows=[]
    for seed in range(301,313):
        mats={}; signed=[]
        for key in ('A0','B0','A1','B1'):
            tape=raw[seed,key]
            v={k:np.array([np.fromstring(r[k],sep=' ') for r in tape]) for k in ('pad','mods','state','hidden','probs')}
            f=np.array([int(r['fire']) for r in tape]); v['metrics']=np.column_stack([v['pad'],v['mods'],1-f,v['probs'][:,0]*f]); mats[key]=v
        for j in ('0','1'):
            signed.append((mats['A'+j]['metrics']-mats['B'+j]['metrics']).mean(0))
        d=dict(zip(('pleasure','arousal','dominance','DA','NE','5HT','ACh','fatigue','unignited','active_idle'),np.mean(signed,axis=0)))
        for metric in ('state','hidden'):
            def dist(a,b):
                x,y=mats[a][metric],mats[b][metric]; norm=np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1); ok=norm>1e-12
                return np.mean(1-np.clip((x[ok]*y[ok]).sum(1)/norm[ok],-1,1))
            d[metric+'_excess_cosine']=(dist('A0','B1')+dist('A1','B0')-dist('A0','A1')-dist('B0','B1'))/2
        rows.append(d)
    save('probe_metrics.json',dict(seeds=list(range(301,313)),rows=rows,tests=holm({k:paired([r[k] for r in rows]) for k in rows[0]})))


if __name__=='__main__':
    main()
