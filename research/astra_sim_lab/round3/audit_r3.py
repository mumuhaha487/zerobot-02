"""Reconstruct block scores from counts; cross-check matched arms and causal wiring."""
import numpy as np
from brain import Brain

def model_contracts():
    # The first action has no immediate payoff; only the learned second edge can revalue it.
    b=Brain(1)
    b.counts[0,4,2,1]=20;b.counts[0,1,0,16]=20;b.cost.fill(.018)
    b._q=np.zeros((1,13,4));b._valid=np.zeros(1,bool)
    values=[]
    for v in (.19,-.045):
        b.r[0,3]=v;b._backup(b.i);values.append(float(b._q[0,4,2]))
    np.testing.assert_allclose(values,[-.018+.94*(v-.018) for v in (.19,-.045)],atol=1.e-7)
    snap=b.as_arrays()
    try:Brain.from_arrays(dict(snap,rng=np.array([2])))
    except ValueError:pass
    else:raise AssertionError('cold restore accepted RNG')
    for mode in ('full','no_mb','no_body','neither'):
        c=b.take([0]).mode(mode).freeze()
        before=c.as_arrays()
        p=c.choose_probs([4],np.zeros((1,4)))
        c.event([4],[1],[2],[-1],p);c.credit([-1],[0.],[-.018]);c.consolidate(.025)
        for k,v in before.items():np.testing.assert_array_equal(v,c.as_arrays()[k])
    return dict(analytic_backup=values,extra_field_rejected=True,frozen_fields_unchanged=True)

def check(raw,q,controls):
    arm_modes=list(raw)
    eligible=0
    for a in arm_modes:
        assert len(raw[a])==32
        for ref,r in zip(raw['full'],raw[a],strict=True):
            assert r['seed']==ref['seed']
            d=r['d4'];i=r['d5'];l=r['d1']
            if a!='rate':assert i['cold_hash']==ref['d5']['cold_hash']
            for cond in ('full','blocked','sham','devalued'):
                m=d[cond]
                assert m['probe_n']==1024 and m['hvs_den']==5120
                assert m['seq_num']<=m['first_num']
                assert m['hvs']==m['hvs_num']/m['hvs_den']
                assert m['seq']==m['seq_num']/m['probe_n'] and m['init']==m['first_num']/m['probe_n']
                np.testing.assert_allclose(np.mean(m['member_seq']),m['seq'])
                np.testing.assert_allclose(np.mean(m['member_hvs']),m['hvs'])
                eligible+=1
            assert d['full']==d['sham']
            assert d['passed']==(d['gain']>=.08 and abs(d['placebo'])<=.03 and d['seq_drop']>=.2)
            assert i['d5_pass']==all(i['d5_gates'].values())
            assert i['id8']==np.mean(i['id8_subscores'])
            assert r['d15']==(i['d5_pass'] and i['d1_branch'] and l['loop_pass'])
            assert r['d45']==(i['d5_pass'] and d['passed'])
            assert i['same_history_equal_panel_mad']==0. and i['anonymous_permutation_mad']==0.
            if a in ('no_mb','neither'):
                assert d['init_probability_drop']==0. and d['seq_drop']==0.
            if a=='neither':
                assert i['id8']==.125
    for ref,t in zip(raw['full'],controls,strict=True):
        assert ref['seed']==t['seed']
        for tag in ('full','devalued'):
            np.testing.assert_allclose(t[tag]['init_probability'],ref['d4'][tag]['init_probability'],atol=1e-7)
            assert t[tag]['seq']==ref['d4'][tag]['seq']
        assert t['devalued']['first_gate_rate']==t['sham_surprise']['first_gate_rate']
        assert t['devalued']['first_backup_rate']==t['sham_surprise']['first_backup_rate']
    return dict(seed_blocks=len(raw['full']),arms=arm_modes,condition_rows_recounted=eligible,
                same_snapshot_in_snn_factorial=True,locked_sequence=q,model_contracts=model_contracts())
