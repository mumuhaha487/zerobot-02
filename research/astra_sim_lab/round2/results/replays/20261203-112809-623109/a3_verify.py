"""Re-score serialized blind tests, physical ledgers and finite-action sensitivity."""
import hashlib
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"


def blind_score(gallery,query,order):
    distance = np.abs(gallery[order][None,:,:]-query[:,None,:]).mean(-1)
    tied = abs(distance-distance.min(1,keepdims=True)) <= 1e-12
    fractions = tied/tied.sum(1,keepdims=True)
    return np.mean(fractions[np.arange(8),np.argsort(order)])


def verify():
    summary=json.loads((OUT/"a3.json").read_text(encoding="utf-8"))
    assert summary["seeds"] == list(range(4300,4332))
    digest=lambda x: hashlib.sha256(x.read_bytes()).hexdigest()
    assert digest(HERE/"a3_protocol.md")==summary["protocol_sha256"]
    assert digest(HERE/"a3_run.py")==summary["script_sha256"]
    sample_sizes=(4,16,64)
    finite={n:[] for n in sample_sizes}
    raw_diffs, deaths, active, passive, test_count = [], 0, [], [], 0
    details=[]
    for f,seed in zip(summary["files"],summary["seeds"]):
        path=OUT/f["path"]
        assert digest(path)==f["sha256"]
        b=json.loads(path.read_text(encoding="utf-8"))
        assert b["seed"]==seed and b["active_training_windows"]==200
        g=np.asarray(b["gallery"])
        train=b["training"]
        assert train["frozen_readout_writeable"] is False
        assert np.allclose(70+np.array(train["total_gains"])-train["total_losses"],
                           train["energy_end"],atol=2e-8,rtol=0)
        for arm,r in b["arms"].items():
            qs=[np.array(r[k]) for k in ("q1","q2")]
            tr=g[:8].mean()-g[8:].mean()
            d24=qs[0][:8].mean()-qs[0][8:].mean()
            assert abs(r["d_train"]-tr)<2e-8 and abs(r["d24"]-d24)<2e-8
            for idx,hour in (("1",1),("24",24)):
                sleep=r["sleep"][idx]
                assert sleep["total_windows"] == hour*18000
                assert sleep["passive_windows"]+sleep["replay_windows"] == hour*18000
                assert np.allclose(np.array(train["energy_end"])-sleep["energy"],
                                   sleep["metabolic_loss"],rtol=0,atol=2e-8)
            for item in r["identity"]["records"]:
                h,j=item["eco"]*8,item["repeat"]
                result=blind_score(g[h:h+8],qs[j][h:h+8],np.array(item["gallery_order"]))
                raw_diffs.append(abs(result-item["accuracy"]))
            for kind,v in r["surgeries"].items():
                donor=qs[0][v["pairs"]]
                d0=abs(qs[0]-donor).mean()
                assert abs(v["d0"]-d0)<2e-8
                for bit,m in v["matrix"].items():
                    q=np.array(m["probe_probabilities"])
                    dist=np.abs(q-donor).mean()
                    assert abs(dist-m["dj"])<2e-8
                    twin=v["matrix"][bit[:2]+("1" if bit[-1]=="0" else "0")]
                    assert np.array_equal(q,twin["probe_probabilities"])
                    test_count+=1
            if arm=="ordered":
                deaths+=r["sleep"]["24"]["deaths"]
                active.append(r["sleep"]["24"]["replay_windows"])
                passive.append(r["sleep"]["24"]["passive_windows"])
        # Exploratory measurement: only Bernoulli action choices, not model probabilities.
        rng=np.random.default_rng([seed,3526])
        full=b["arms"]["ordered"]
        qs=[np.array(full[k]) for k in ("q1","q2")]
        one={}
        for n in sample_sizes:
            scores=[]
            for _ in range(32):
                obs_g=rng.binomial(n,g)/n
                for q in qs:
                    obs_q=rng.binomial(n,q)/n
                    for h in (0,8):
                        scores.append(blind_score(obs_g[h:h+8],obs_q[h:h+8],rng.permutation(8)))
            one[n]=float(np.mean(scores))
            finite[n].append(one[n])
        details.append(dict(seed=seed,mean_finite_action_accuracy=one))
    assert max(raw_diffs)<1e-9
    assert active==[160]*32 and passive==[431840]*32
    stats={}
    rng=np.random.default_rng(3251)
    for n,v in finite.items():
        v=np.array(v); means=v[rng.integers(0,32,(10000,32))].mean(1)
        stats[n]=dict(mean=v.mean(),ci95=np.quantile(means,[.025,.975]).tolist())
    res=dict(verified_block_sha256=32, matrix_cells_recomputed=test_count,
             raw_identification_max_abs_error=max(raw_diffs),
             cold_persistent_readout_swap_bitwise_equal=True,
             focus="ordered", sleep_deaths=deaths, sleep_active_replay_windows=160,
             sleep_passive_windows=431840, finite_action_samples_per_form=stats,
             monte_carlo_repeats_per_block=32, blocks=details)
    (OUT/"a3_audit.json").write_text(json.dumps(res,separators=(",",":")),encoding="utf-8")
    print("A3 audit: 32 checksums; 1536 surgery cells; action sensitivity",stats,flush=True)


if __name__=="__main__":
    verify()
