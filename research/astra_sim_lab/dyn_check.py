"""Validate avalanche boundaries, coherence and saved paired trajectories."""
import json
from pathlib import Path
import numpy as np
from dyn_run import avalanches, coherence, metrics


def main():
    root=Path(__file__).resolve().parent/"results"
    a=avalanches(np.array([2,0,1,2,0,3,0,0,4]),1)
    assert a["size_hist"]=={"3":2} and a["duration_ms_hist"]=={"1":1,"2":1}
    assert avalanches(np.ones(50,dtype=int),1)["n"]==0
    assert avalanches(np.zeros(50,dtype=int),2)["n"]==0
    z=np.random.default_rng(41).poisson(.2,size=(20000,1))
    m,n=coherence(np.repeat(z,16,axis=1),41)
    np.testing.assert_allclose(m,1.,atol=1e-10)
    assert n<0.1
    report=json.loads((root/"dyn.json").read_text(encoding="utf-8"))
    seen={}
    with np.load(root/"dyn_traces.npz") as data:
        for r in report["rows"]:
            key=f"{r['condition']}_{r['seed']}_{r['rule']}"
            seed=r["seed"]; sig=(r["initial_hash"],r["input_rng_end"])
            assert seen.setdefault(seed,sig)==sig
            x=data[key+"_spikes"]; w=data[key+"_100ms"]
            assert x.shape==(report["ticks"],16) and x.max()<=20
            np.testing.assert_array_equal(x.reshape(-1,100,16).sum(axis=(1,2)),w[:,:2].sum(axis=1))
            if r["rule"]=="frozen":
                assert np.array_equal(w[:,4:7],np.broadcast_to(w[0,4:7],w[:,4:7].shape))
            if seed==report["seeds"][0]:
                recalc=metrics(x,w,seed)
                for k,v in recalc.items():
                    if isinstance(v,float):
                        np.testing.assert_allclose(v,r["metrics"][k],rtol=1e-9,atol=1e-9)
                    else:
                        assert v==r["metrics"][k]
    print(f"Passed: synthetic boundary/coherence tests; {len(report['rows'])} trajectory "
          f"counts; {len(seen)} paired initial states/drives; seed {report['seeds'][0]} full metrics.")


if __name__=="__main__":
    main()
