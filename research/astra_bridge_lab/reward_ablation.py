"""Cold M1, sensory reconstruction for M4, random-action energy returns for W_a."""

from model_io import REVISION, fixed_query, load_model

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from b2 import LMReader, current, design, external_innovation, m4row, ridge
from phase_task import Bridge, cue, survival_step, target_snapshot


OUT = Path(__file__).resolve().parent / 'results'
M1_SEED, TRAIN_SEED = 96211, 97101
TESTS = list(range(98300, 98324))
MODES = ['full', 'query']


class World:
    """Ground truth is private to the simulator; the learner sees realized balances."""
    def __init__(self, seed, n, split):
        bits, offset, ask, sense = design(seed,n,split)
        self.observed = [(cue(b,s),int(j),external_innovation(o))
                         for b,s,j,o in zip(bits,offset,ask,sense)]
        self._right = bits[np.arange(n),ask]
        self._shock = np.random.default_rng(seed+1000000).choice([0,1,2],n,p=[.71,.19,.10])

    def balances(self, action):
        before, after = np.empty(len(action),int), np.empty(len(action),int)
        for i, a in enumerate(action):
            if i%12==0:
                energy=3
            before[i]=energy
            energy=survival_step(energy, a==self._right[i], self._shock[i])
            after[i]=energy
        return before, after

    def score(self, action):
        _,e=self.balances(action)
        correct=action==self._right
        return dict(n=len(e),correct=int(correct.sum()),accuracy=float(correct.mean()),
                    HVS=float((e>=2).mean()),healthy=int((e>=2).sum()),
                    dead_episodes=int((e[11::12]==0).sum()))


def learn_actions(target_indices, hidden, executed_action, observed_energy_change):
    """Fit each actuator's expected realized energy delta on the states it tried."""
    weights, counts=[],[]
    for a in (0,1):
        use=executed_action==a
        count=np.bincount(target_indices[use],minlength=len(hidden))
        assert count.min()>0
        gain=np.bincount(target_indices[use],weights=observed_energy_change[use],minlength=len(hidden))
        weights.append(ridge(hidden,torch.tensor((gain/count)[:,None]))[:,0])
        counts.append(count.tolist())
    return torch.stack(weights,dim=1), counts


def snapshot(observed, feedback):
    z,j,inn=observed
    return target_snapshot(feedback[z][inn], j)


def fit(mode, lm,tok,bridge,observations,action,before,after):
    reader=LMReader(lm,tok,bridge,mode)
    seen=sorted({z for z,j,i in observations})
    # The learning target is current-window sensory activity before the request.
    expected=torch.tensor([list(z[:4]) for z in seen],dtype=torch.float32)/2.5-1.
    hs=reader.batch(seen,generate=True)
    features=torch.stack([m4row(h,entropy) for h,entropy,ids in hs])
    U=ridge(features,expected)
    rec=features@U
    feedback={z:{i:current(decoded.numpy(),i) for i in [-1,1]} for z,decoded in zip(seen,rec)}
    target_z=[snapshot(obs,feedback) for obs in observations]
    targets=sorted(set(target_z))
    target_to_ix={z:i for i,z in enumerate(targets)}
    ix=np.array([target_to_ix[z] for z in target_z])
    hidden=torch.stack(reader.batch(targets,generate=False))
    alive=before>0
    delta=(after-before)[alive]
    Wa,visits=learn_actions(ix[alive],hidden,action[alive],delta)
    # Negative control: reassign energy outcomes only within identical initial
    # energy and chosen actuator. The marginal reward histogram is unchanged.
    shuffled=delta.copy()
    rng=np.random.default_rng(97337)
    for e in range(1,6):
        for a in (0,1):
            group=np.flatnonzero((before[alive]==e)&(action[alive]==a))
            shuffled[group]=rng.permutation(delta[group])
    Wshuff,_=learn_actions(ix[alive],hidden,action[alive],shuffled)
    heads={'observed':Wa,'shuffled':Wshuff}
    policy={g:{z:int(a) for z,a in zip(targets,(hidden@w).argmax(1))} for g,w in heads.items()}
    diag=dict(unique_cues=len(seen),unique_target_snapshots=len(targets),visit_counts_by_action=visits,
              recon_max_abs=float((rec-expected).abs().max()),internal_tokens=[row[2] for row in hs],
              cue_spike_snapshots=[list(z) for z in seen],token_text=[tok.decode(row[2]) for row in hs],
              target_value_fits=[{'z':list(z),'q_observed':obs,'q_shuffled':shuf}
                                 for z,obs,shuf in zip(targets,(hidden@Wa).tolist(),(hidden@Wshuff).tolist())])
    return dict(reader=reader,U=U,Wa=Wa,feedback=feedback,policy=policy,diag=diag)


def summarize(blocks):
    pick=np.random.default_rng(97580).integers(len(blocks),size=(10000,len(blocks)))
    by={}
    for mode in MODES:
        for rew in ['observed','shuffled']:
            name=mode+'_'+rew
            by[name]={}
            for var in ['accuracy','HVS']:
                seq=np.array([b[name][var] for b in blocks])
                by[name][var]=dict(mean=float(seq.mean()),block_bootstrap95=np.quantile(seq[pick].mean(1),[.025,.975]).tolist())
    deltas={}
    for a,b,threshold in [('full_observed','query_observed',.05),('full_observed','full_shuffled',0.)]:
        seq=np.array([block[a]['HVS']-block[b]['HVS'] for block in blocks])
        nonzero=seq[seq!=threshold]
        wins=int((nonzero>threshold).sum())
        den=len(nonzero)
        deltas[a+'-'+b]=dict(mean=float(seq.mean()),block_bootstrap95=np.quantile(seq[pick].mean(1),[.025,.975]).tolist(),
                               threshold=threshold,blocks_ge_threshold=int((seq>=threshold).sum()),
                               one_sided_sign_p=sum(math.comb(den,k) for k in range(wins,den+1))/2**den)
    return by,deltas


def check_live(p,obs):
    z,ask,inn=obs
    h,ent,ids=p['reader'].batch([z],generate=True)[0]
    decoded=m4row(h,ent)@p['U']
    target=target_snapshot(current(decoded.numpy(),inn),ask)
    assert target==snapshot(obs,p['feedback'])
    act=int((p['reader'].batch([target],generate=False)[0]@p['Wa']).argmax())
    assert act==p['policy']['observed'][target]
    return dict(prompt_tokens=0,internal_tokens=ids,target_snapshot=list(target),action=act,cached_action_matches=True)


def main():
    torch.set_num_threads(4)
    lm,tok=load_model()
    assert not any(p.requires_grad for p in lm.parameters())
    rms=lm.get_input_embeddings().weight.detach().square().mean().sqrt().item()
    bridge=Bridge(lm.config.hidden_size,rms,seed=M1_SEED).eval().requires_grad_(False)
    bridge.q.copy_(fixed_query(lm))
    def checksum():
        h=hashlib.sha256()
        for v in bridge.state_dict().values():
            h.update(v.contiguous().numpy().tobytes())
        return h.hexdigest()
    original=checksum()
    forwards=[]
    def count_forward(m, args, kwargs):
        x=kwargs['inputs_embeds'] if 'inputs_embeds' in kwargs else kwargs['input_ids']
        forwards.append(list(x.shape[:2]))
    hook=lm.base_model.register_forward_pre_hook(count_forward,with_kwargs=True)
    world=World(TRAIN_SEED,6144,'train')
    action=np.random.default_rng(TRAIN_SEED+7).integers(0,2,len(world.observed))
    before,after=world.balances(action)
    policies={name:fit(name,lm,tok,bridge,world.observed,action,before,after) for name in MODES}
    fit_calls=list(forwards)
    blocks=[]
    for seed in TESTS:
        hold=World(seed,32*12,'test')
        result={'seed':seed}
        for name,p in policies.items():
            targets=[snapshot(o,p['feedback']) for o in hold.observed]
            for kind,policy in p['policy'].items():
                result[name+'_'+kind]=hold.score(np.array([policy[z] for z in targets]))
        blocks.append(result)
    totals,deltas=summarize(blocks)
    live={name:check_live(p,hold.observed[0]) for name,p in policies.items()}
    hook.remove()
    assert checksum()==original
    report=dict(model_revision=REVISION,threads=torch.get_num_threads(),seed_fixed_random_M1=M1_SEED,
                M1_hash_before_after=original,loads_supervised_B2_checkpoint=False,LM_and_M1_frozen=True,
                input_text_tokens=0,train_seed=TRAIN_SEED,random_actions_seed=TRAIN_SEED+7,
                world='Matched B2: 200ms cue, 200ms compute, fresh target, external shock; 12 decisions per episode. HVS counts scheduled endpoints with E>=2.',
                M4_training='Ridge reconstructs observed cue population counts (4 unique snapshots), no target bit or reward. U is separately fitted for both arms.',
                Wa_training='Both use identical randomized actions and actual delta energy from world.balances. Absorbed rows excluded. Each action fits conditional mean delta against target h only, no z bypass/bit/correct flag. Greedy evaluation.',
                shuffled_control='Same training samples, permute observed delta among equal prior energy and actual action. No target-conditioned reward information.',
                train_scheduled_steps=len(action),train_alive_executed=int((before>0).sum()),
                train_random_act_counts=np.bincount(action[before>0]).tolist(),
                reward_histogram={str(int(v)):int(n) for v,n in zip(*np.unique((after-before)[before>0],return_counts=True))},
                heldout_world_seeds=TESTS,episodes_per_block=32,shift_split='train offsets mod 4 = 0; holdout mod 4 = 2 or 3',
                shared_policy_and_finite_support=True,fit_forward_shapes_batch_slots=fit_calls,
                independent_live_forward_shapes_batch_slots=forwards[len(fit_calls):],live=live,
                diagnostics={n:p['diag'] for n,p in policies.items()},stats=totals,HVS_differences=deltas,blocks=blocks)
    OUT.mkdir(exist_ok=True)
    (OUT/'reward_ablation.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({'stats':totals,'deltas':deltas,'executed':report['train_alive_executed']}),flush=True)


if __name__=='__main__':
    main()
