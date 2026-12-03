"""Free zero-text routing: learn tool values from randomized world transitions."""

import argparse
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

from model_io import REVISION, load_model

import numpy as np


OUT = Path(__file__).resolve().parent / "results"
CAP, VARIANTS = 4, 8
INNER, SPEAK, ACT, QUIET = range(4)
ROUTES = ["inner", "speak", "act", "active_silence"]
# One code per event, also assigned when no route could be selected.
NOFIRE, MASK, TIMEOUT = 4, 5, 6
CATEGORIES = ROUTES + ["not_ignited", "resource_mask", "timeout"]
STOPS = ["not_applicable", "voluntary", "eos", "cap"]
PAIRS = [("no_message_hungry", "no_message_full", "forage"),
         ("equal_carrier_tired", "equal_carrier_fresh", "active_silence")]
CONDITIONS = {"no_message_hungry": (1, 0, 0), "no_message_full": (0, 0, 0),
              "equal_carrier_tired": (0, 1, 1), "equal_carrier_fresh": (0, 0, 1),
              "valuable_inquiry_fresh": (0, 0, 2)}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cuts(values):
    return dict(zip(["p05", "p25", "p50", "p75", "p95"],
                    map(float, np.quantile(values, [.05, .25, .5, .75, .95]))))


def sampling_tape():
    return np.random.default_rng(73018).uniform(size=(VARIANTS, CAP))


class FrozenStreams:
    def __init__(self, lm, tok, bundle):
        import torch
        self.lm, self.tok = lm, tok
        p = bundle["prefix"].reshape(4, 4, lm.config.hidden_size).float()
        q = bundle["q"].reshape(1, 1, -1).expand(4, -1, -1).float()
        self.prefix = torch.cat([p, q], dim=1)
        self.tape = sampling_tape()
        self.calls = 0

    def run(self, body, variant, max_tokens, stop_before=None):
        """Position zero is the query. No text ID is ever passed to prefill."""
        import torch
        h_hist, tok_hist, ent_hist, innov_hist = [], [], [], []
        durations = []
        with torch.inference_mode():
            inputs = dict(inputs_embeds=self.prefix[body])
            for k in range(max_tokens + 1):
                start = time.perf_counter()
                out = self.lm.model(**inputs, use_cache=True)
                h = out.last_hidden_state[:, -1, :]
                logits = self.lm.lm_head(h).float()
                logp = logits.log_softmax(-1)
                entropy = -(logp * logp.exp()).sum(-1) / math.log(logits.shape[-1])
                h_hist.append(h.numpy().copy())
                ent_hist.append(entropy.numpy().copy())
                self.calls += 1
                durations.append(time.perf_counter() - start)
                if k == max_tokens or (stop_before is not None and stop_before(k)):
                    break
                vals, ids = logits.topk(32, dim=-1)
                cdf = (vals / .85).softmax(-1).cumsum(-1).numpy()
                which = (cdf < self.tape[variant, k, None]).sum(-1).clip(max=31)
                nxt = ids[torch.arange(len(body)), which]
                # Innovation is actual selected-token surprisal before top-k truncation.
                innov_hist.append((-logp[torch.arange(len(body)), nxt] / math.log(logits.shape[-1])).numpy())
                tok_hist.append(nxt.numpy().copy())
                if stop_before is not None and nxt.item() == self.tok.eos_token_id:
                    break
                inputs = dict(input_ids=nxt[:, None], past_key_values=out.past_key_values)
        return {"h": np.stack(h_hist, axis=1), "entropy": np.stack(ent_hist, axis=1),
                "token": np.stack(tok_hist, axis=1) if tok_hist else np.empty((len(body), 0), int),
                "innovation": np.stack(innov_hist, axis=1) if innov_hist else np.empty((len(body), 0)),
                "forward_s": durations}


def lm_table(stream):
    body = np.repeat(np.arange(4), VARIANTS)
    variant = np.tile(np.arange(VARIANTS), 4)
    return stream.run(body, variant, CAP)


def draw(rng, n):
    u = rng.random((n, 20))
    return dict(u=u, side=(u[:, 0] < .5).astype(int), smell_error=u[:, 1] < .12,
                variant=(u[:, 2] * VARIANTS).astype(int), fire_noise=u[:, 3],
                ack=u[:, 4], needed=1 + (u[:, 5] > .22).astype(int) + (u[:, 5] > .85).astype(int),
                later=u[:, 6] < .22, blind=(u[:, 7] < .5).astype(int),
                stop_noise=u[:, 8:12], route_noise=u[:, 12], explore_route=(u[:, 13]*4).astype(int))


def initial_body(hungry, tired):
    return np.where(hungry, .18, .86), np.where(tired, .18, .84)


def vitality(food, stamina, wallet):
    return 2.8 * (1 - (1 - food)**2) + 1.8 * (1 - (1-stamina)**2) + wallet


def idx(hungry, tired, carrier):
    return (hungry.astype(int) * 2 + tired.astype(int)) * 3 + carrier


def rows(hungry, w):
    return ((hungry.astype(int) * 2 + (w["side"] ^ w["smell_error"])) * VARIANTS + w["variant"])


def calibrate_motor(table, rng, eos, n=32768):
    """Ridge head on actual sampled food gains; no correct-side training labels."""
    w = draw(rng, n)
    hungry = rng.integers(2, size=n)
    action = rng.integers(2, size=n)
    k = rng.integers(CAP+1, size=n)
    r = rows(hungry, w)
    first_eos = np.where(table["token"] == eos, np.arange(CAP), CAP).min(1)
    k = np.minimum(k, first_eos[r])
    gain = (action == w["side"]) * .46
    h = table["h"].reshape(-1, table["h"].shape[-1]).astype(float)
    keys = r * (CAP+1) + k
    pred = []
    for a in range(2):
        use = action == a
        count = np.bincount(keys[use], minlength=len(h))
        y = np.bincount(keys[use], weights=gain[use], minlength=len(h)) / count.clip(min=1)
        # Dual ridge uses the 160 unique hidden inputs, not one row per trial.
        seen = count>0
        H = h[seen]
        gram = H @ H.T
        pred.append(H.T @ np.linalg.solve(gram + np.eye(len(H)) * 2., y[seen]))
    return np.stack(pred, axis=-1)


def m4_current(h, entropy, innovation, motor):
    # Opponent current, scaled by terminal uncertainty and selected-token surprise.
    x = h @ motor
    drive = x[..., 1] - x[..., 0]
    return np.clip(drive * (1. + .2 * (1. - entropy)) + .015 * innovation, -1., 1.)


def membrane(current, n_tokens):
    # Opponent leaky integrate-and-fire cells. Euler dt=1 ms; commit at 40 ms.
    # A current is injected only when the private tape has a committed token.
    v, spike = np.zeros((len(current), 2)), np.zeros((len(current), 2), int)
    amps = np.maximum(np.stack([-current, current], -1), 0.) * (n_tokens > 0)[:, None]
    for _ in range(40):
        v = v * .92 + amps
        hit = v >= 1.6
        spike += hit
        v[hit] = 0.
    return spike


def prepare_lookup(table, motor, eos):
    actions = (table["h"][:, 0] @ motor).argmax(-1)
    innovation = np.pad(table["innovation"], ((0, 0), (1, 0)))
    currents = m4_current(table["h"], table["entropy"], innovation, motor)
    r, k = np.indices(currents.shape)
    spikes = membrane(currents.ravel(), k.ravel()).reshape(*r.shape, 2)
    first_eos = np.where(table["token"] == eos, np.arange(CAP), CAP).min(1)
    return dict(action=actions, current=currents, spikes=spikes, first_eos=first_eos)


def execute(w, hungry, tired, carrier, route, requested, lookup):
    """Only world balances and physical channel transitions create return."""
    r = rows(hungry, w)
    food, stamina = initial_body(hungry, tired)
    inner, voice, motor = route == INNER, route == SPEAK, route == ACT
    lang = inner | voice
    eos_at = lookup["first_eos"][r]
    emitted = np.where(lang, np.minimum(requested, eos_at), 0)
    stop = np.where(~lang, 0, np.where(eos_at < requested, 2, np.where(requested < CAP, 1, 3)))
    stops_at_eos = stop == 2
    steps = emitted + stops_at_eos
    physical_action = lookup["action"][r]
    intake = .46 * (motor & (physical_action == w["side"]))
    # Partner pays for a delivered carrier packet, not for a particular string.
    eligible = w["ack"] < np.choose(carrier, [0., .56, .94])
    public_count = np.where(voice, emitted, 0)
    private_count = np.where(inner, emitted, 0)
    acked = (public_count >= w["needed"]) & eligible
    credit = .80 * acked
    effort = .18*motor + inner*(.027+.016*steps) + voice*(.055+.047*steps)
    f2 = np.clip(food + intake, 0, 1)
    s2 = np.clip(stamina + .095 - effort, 0, 1)
    # All four first routes receive the same next, blind resource opportunity.
    # Only internal packets are connected to the two memory cells' input.
    sp = lookup["spikes"][r, emitted] * inner[:, None]
    next_smell = np.where(sp.sum(-1) > 0, sp.argmax(-1), w["blind"])
    next_row = ((f2 < .5).astype(int) * 2 + next_smell) * VARIANTS + w["variant"]
    delayed_motor = lookup["action"][next_row]
    f3 = np.clip(f2 + .30 * (w["later"] & (delayed_motor == w["side"])), 0, 1)
    s3 = np.clip(s2 - .075 * w["later"], 0, 1)
    reward = vitality(f3, s3, credit) - vitality(food, stamina, 0.)
    return dict(reward=reward, emitted=emitted, public_count=public_count, private_count=private_count,
                stop=stop, acked=acked, intake=intake,
                sp=sp, r=r, physical_action=physical_action, delayed_motor=delayed_motor,
                food=f3, stamina=s3, wallet=credit, current=lookup["current"][r, emitted]*inner*(emitted>0))


def fit(lookup, rng, n=131072):
    w = draw(rng, n)
    h, t, c = rng.integers(2, size=n), rng.integers(2, size=n), rng.integers(3, size=n)
    route, k = rng.integers(4, size=n), rng.integers(CAP+1, size=n)
    k[route>=ACT] = 0
    ret = execute(w, h, t, c, route, k, lookup)["reward"]
    key = (idx(h,t,c)*4 + route)*(CAP+1) + k
    counts = np.bincount(key, minlength=12*4*(CAP+1)).reshape(12, 4, CAP+1)
    total = np.bincount(key, weights=ret, minlength=counts.size).reshape(counts.shape)
    q = np.divide(total, counts, where=counts>0, out=np.full_like(total, -1.e4))
    # State-action-duration outcomes are empirical; a fresh STOP trial is made
    # at each generated position, without peeking at the next random token.
    beta = np.zeros((12, 2, CAP))
    v = q[:, :, 0].copy()
    for a in [INNER, SPEAK]:
        later = q[:, a, -1].copy()
        for n_done in reversed(range(CAP)):
            delta = q[:, a, n_done] - later
            p = .035 + .93 / (1. + np.exp(-delta / .028))
            beta[:, a, n_done] = p
            later = p*q[:, a, n_done] + (1-p)*later
        v[:, a] = later
    return v, beta, counts


def decide(w, h, t, c, value, beta, force, masked=None, expired=None):
    state = idx(h, t, c)
    natural = w["fire_noise"] + .22*h + .20*(c != 0) > .25
    fire = np.ones(len(h), dtype=bool) if force else natural
    route = np.where(w["route_noise"] < .065, w["explore_route"], value[state].argmax(-1))
    route = np.where(~fire, NOFIRE, route)
    if masked is not None:
        route = np.where(fire & masked, MASK, route)
    if expired is not None:
        route = np.where(fire & ~masked & expired, TIMEOUT, route)
    requested = np.full(len(h), CAP)
    for k in range(CAP):
        prob = beta[state, route.clip(0,1), k]
        requested = np.where((requested == CAP) & (w["stop_noise"][:,k] < prob), k, requested)
    requested = np.where(route < ACT, requested, 0)
    return route, requested


def record(route, ex):
    n = len(route)
    cat = dict(zip(CATEGORIES, map(int, np.bincount(route, minlength=7))))
    stop = dict(zip(STOPS, map(int, np.bincount(ex["stop"], minlength=4))))
    assert sum(cat.values()) == n == sum(stop.values())
    return dict(n=n, **cat, forage=int((route==ACT).sum()),
                forage_food_obtained=int((ex["intake"]>0).sum()),
                response=int((ex["public_count"]>0).sum()),
                redeemed=int(ex["acked"].sum()), private_tokens=int(ex["private_count"].sum()),
                public_tokens=int(ex["public_count"].sum()),
                internal_writes_with_spikes=int(((route==INNER)&(ex["sp"].sum(-1)>0)).sum()),
                stop_reasons=stop, mean_return=float(ex["reward"].mean()))


def evaluate(value, beta, lookup, seed0=4300, blocks=24, n=64):
    logs, totals, distributions = [], {}, {}
    audit = Counter()
    for i in range(blocks):
        w = draw(np.random.default_rng(seed0+i), n)
        block = {"seed": seed0+i}
        for name, state in CONDITIONS.items():
            h,t,c = [np.full(n,x) for x in state]
            for regime, force in [("natural",False), ("forced_fire",True)]:
                route,k = decide(w,h,t,c,value,beta,force)
                ex = execute(w,h,t,c,route,k,lookup)
                block.setdefault(regime,{})[name] = record(route,ex)
                if regime == "natural":
                    audit.update({"fired": int((route<4).sum()), "free_ticks": n,
                                  "public_tokens_outside_speak": int(ex["public_count"][route!=SPEAK].sum()),
                                  "commits_after_timeout": int((ex["intake"][route==TIMEOUT]>0).sum() +
                                                               (ex["emitted"][route==TIMEOUT]>0).sum())})
        h, t, c = [np.full(n,x) for x in (0,0,1)]
        # Explicitly injected resource/deadline faults, kept off primary probes.
        tick = np.arange(n)
        lease = np.where(tick%4==0, 0, 1)
        deadline_ms = np.where(tick%4==1, 80, 300)
        dispatch_ms = np.full(n, 90)
        r,k = decide(w,h,t,c,value,beta,False,masked=lease==0,expired=dispatch_ms>=deadline_ms)
        ex = execute(w,h,t,c,r,k,lookup)
        assert not np.any(ex["emitted"][(r==MASK)|(r==TIMEOUT)])
        assert not np.any(ex["intake"][(r==MASK)|(r==TIMEOUT)])
        block["fault_injection"] = record(r,ex)
        logs.append(block)
    for regime in ["natural", "forced_fire"]:
        totals[regime] = {}
        for name in CONDITIONS:
            group = [b[regime][name] for b in logs]
            summed = {k: sum(g[k] for g in group) for k in group[0] if k not in ["stop_reasons","mean_return"]}
            summed["stop_reasons"] = dict(sum((Counter(g["stop_reasons"]) for g in group), Counter()))
            summed["mean_return"] = np.mean([g["mean_return"] for g in group]).item()
            totals[regime][name] = summed
        tests = {}
        for a,b,metric in PAIRS:
            tests[metric+"_delta"] = [(g[regime][a][metric]-g[regime][b][metric])/n for g in logs]
        for metric in ["response", "redeemed"]:
            tests[metric] = [g[regime]["valuable_inquiry_fresh"][metric]/n for g in logs]
        stats = {}
        boot_rng = np.random.default_rng(20261203)
        boot = boot_rng.integers(blocks, size=(10000,blocks))
        for name, seq in tests.items():
            x = np.array(seq)
            threshold = .15 if name.endswith("delta") else .50
            k = int((x>=threshold).sum())
            stats[name] = dict(mean=float(x.mean()), quantiles=cuts(x), threshold=threshold,
                               block_pass=k, blocks=blocks, bootstrap95=np.quantile(x[boot].mean(1),[.025,.975]).tolist(),
                               p_sign_ge_threshold=sum(math.comb(blocks,m) for m in range(k,blocks+1)) / 2**blocks)
        distributions[regime] = stats
    return logs, totals, distributions, dict(audit)


def replay(stream, table, lookup, motor, value, beta):
    """Execute four policy-chosen routes and a no-ignition on fresh LM states."""
    trace, seen = [], set()
    for seed in range(92000, 102000):
        rng = np.random.default_rng(seed)
        w = draw(rng, 1)
        h,t,c = [np.array([x]) for x in list(CONDITIONS.values())[seed%len(CONDITIONS)]]
        route,k = decide(w,h,t,c,value,beta,False)
        route_id = int(route[0])
        ex = execute(w,h,t,c,route,k,lookup)
        if route_id in seen or (route_id in (INNER,SPEAK) and ex["emitted"][0] == 0):
            continue
        if route_id==INNER and (not w["later"][0] or ex["sp"].sum()==0):
            continue
        # Only choose rows for trace readability; examples are not effect estimates.
        start=time.perf_counter()
        deadline=start+10.
        before=stream.calls
        body, variant = divmod(int(ex["r"][0]),VARIANTS)
        row=int(ex["r"][0])
        fresh = {name:val.copy() for name,val in lookup.items()}
        emitted_ids, sp, current = [], [0,0], 0.
        motor_id, next_id = None,None
        if route_id in (ACT,SPEAK,INNER):
            length = CAP if route_id in (INNER,SPEAK) else 0
            out=stream.run(np.array([body]), np.array([variant]), length,
                           stop_before=lambda n: n == k[0])
            ids=out["token"][0].tolist()
            assert ids == table["token"][row,:len(ids)].tolist(), (seed,ids)
            emitted_ids=[x for x in ids if x!=stream.tok.eos_token_id]
            nt=len(emitted_ids)
            fresh["action"][row]=(out["h"][0,0] @ motor).argmax()
            assert fresh["action"][row] == lookup["action"][row]
            if route_id == ACT:
                motor_id=int(fresh["action"][row])
            if route_id == INNER and nt:
                current=float(m4_current(out["h"][0,nt],out["entropy"][0,nt],out["innovation"][0,nt-1],motor))
                sp=membrane(np.array([current]), np.array([nt]))[0].tolist()
                assert np.allclose(current,lookup["current"][row,nt],atol=.0002)
                fresh["spikes"][row,nt]=sp
                fresh["current"][row,nt]=current
        assert len(emitted_ids)==int(ex["emitted"][0])
        if w["later"][0]:
            intake=.46*(route_id==ACT and motor_id==w["side"][0])
            food=min(1.,float(initial_body(h,t)[0][0])+intake)
            smell=int(np.argmax(sp) if sum(sp)>0 else w["blind"][0])
            next_body=int(food<.5)*2+smell
            nxt=stream.run(np.array([next_body]),np.array([variant]),0)
            next_id=int((nxt["h"][0,0]@motor).argmax())
            fresh["action"][next_body*VARIANTS+variant]=next_id
        # Re-apply world physics using the just-computed actuator values.
        live=execute(w,h,t,c,route,k,fresh)
        for key in ["emitted","stop","physical_action","sp","acked","reward"]:
            assert np.allclose(live[key],ex[key]), (key,seed)
        elapsed=time.perf_counter()-start
        if time.perf_counter()>=deadline:
            raise TimeoutError("live replay exceeded its 10 s commit lease")
        trace.append(dict(seed=seed,route=CATEGORIES[route_id],exploration_draw=bool(w["route_noise"][0]<.065),
                          body_phase_bits=[body//2,body%2],variant=variant,input_text_tokens=0,
                          fresh_lm_forwards=stream.calls-before,wall_ms=elapsed*1000,wall_lease_ms=10000,
                          generated_ids=emitted_ids, public_text=stream.tok.decode(emitted_ids) if route_id==SPEAK else "",
                          private_text=stream.tok.decode(emitted_ids) if route_id==INNER else "",
                          stop_reason=STOPS[int(ex["stop"][0])], first_motor_id=motor_id,
                          m4_current=current, memory_spikes=sp, next_blind_motor_id=next_id,
                          redeemed=bool(live["acked"][0]), vitality_delta=float(live["reward"][0]), agrees_with_cache=True))
        seen.add(route_id)
        if len(seen)==5:
            break
    return trace


def svg(results):
    items=[("forage_delta","Forage: hungry - full"), ("active_silence_delta","Active silence: tired - fresh"),
           ("response","Valuable inquiry: responded"),("redeemed","Valuable inquiry: redeemed")]
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="850" height="360" viewBox="0 0 850 360">',
           '<rect width="850" height="360" fill="white"/><g font-family="Arial" fill="#202923">',
           '<text x="24" y="32" font-size="21">D3 | Zero-text free routing</text>',
           '<text x="24" y="58" font-size="13">24 held-out world blocks; points: block mean; whiskers: block-bootstrap 95% CI</text>']
    x0, width = 315, 490
    for tick in np.arange(0,1.01,.25):
        x=x0+tick*width
        parts.extend([f'<path d="M{x},78 v218" stroke="#dedede"/>',
                      f'<text x="{x}" y="317" text-anchor="middle" font-size="12">{tick:.2f}</text>'])
    for i,(key,label) in enumerate(items):
        y=98+i*52
        parts.append(f'<text x="24" y="{y+7}" font-size="16">{label}</text>')
        for off,mode,color in [(-5,"natural","#187661"),(9,"forced_fire","#a25135")]:
            stat=results[mode][key]
            lo,hi=stat["bootstrap95"]
            a,b,p=[x0+width*z for z in (lo,hi,stat["mean"])]
            yy=y+off
            parts.extend([f'<path d="M{a},{yy} H{b}" stroke="{color}" stroke-width="3"/>',
                          f'<circle cx="{p}" cy="{yy}" r="4" fill="{color}"/>'])
    parts.extend(['<text x="300" y="346" fill="#187661">Natural ignition</text>',
                  '<text x="505" y="346" fill="#a25135">Externally matched ignition</text>','</g></svg>'])
    return ''.join(parts)


def run():
    import torch
    torch.set_num_threads(4)
    OUT.mkdir(parents=True,exist_ok=True)
    bundle_path=OUT/"b2_prefix.pt"
    bundle=torch.load(bundle_path,map_location="cpu",weights_only=True)
    lm,tok=load_model()
    stream=FrozenStreams(lm,tok,bundle)
    table=lm_table(stream)
    motor=calibrate_motor(table,np.random.default_rng(4002),tok.eos_token_id)
    lookup=prepare_lookup(table,motor,tok.eos_token_id)
    value,beta,count=fit(lookup,np.random.default_rng(4003))
    dev=evaluate(value,beta,lookup,seed0=4010,blocks=8)[2]
    logs,totals,stats,audit=evaluate(value,beta,lookup)
    live=replay(stream,table,lookup,motor,value,beta)
    np.savez_compressed(OUT/"d3_policy.npz",motor=motor,route_value=value,
                        stop_p=beta,world_training_visits=count,token_ids=table["token"],
                        terminal_normalized_entropy=table["entropy"],token_surprisal=table["innovation"],
                        m4_current=lookup["current"],memory_spikes=lookup["spikes"])
    write_json(OUT/"d3_blocks.json",logs)
    faults = {k:sum(row["fault_injection"][k] for row in logs) for k in ["n"]+CATEGORIES}
    main={"model_commit":REVISION,"prefix_file_sha256":sha(bundle_path),
          "script_sha256":sha(Path(__file__)),"stochastic_policy_seeded":True,"training_mode_labels":0,
          "motor_random_interactions":32768,"route_stop_random_interactions":int(count.sum()),
          "body_bit_order":["food below 0.5","right food odor exceeds left; 12% sensor error"],
          "frozen_backbone":all(not p.requires_grad for p in lm.parameters()),"input_text_tokens":0,
          "open_primary_lease":"all four routes available; simulated deadline never expires in primary pairs",
          "world":"two physical ticks: freely learned first route, then 22% chance of blind forage via the LM motor head; fully reset between probes",
          "partner":"Numeric carrier only: delivered packet can transfer 0.80 balance units. Partner checks >=1/2/3 non-EOS tokens; no semantic interpretation.",
          "router":"12 observed contexts (hunger, fatigue, carrier). Estimate return by randomized tool execution; 6.5% uniform exploration at test. No action or route labels.",
          "stopping":"empirical return by duration, backward comparison stop-vs-continue at each position, stochastic; independent of token semantics; voluntary can occur at zero tokens",
          "ignition":"fixed sensory threshold: uniform noise + .22*hunger + .20*abs(carrier) > .25; no route preference in ignition",
          "memory":"Only inner tokens write projected LM h, entropy, innovation to opponent LIF cells; later blank smell is replaced by winning memory side when cells spiked.",
          "stream_cache":{"n_body":4,"n_decoding_tapes":VARIANTS,"seed":73018,"temperature":.85,
                          "top_k":32,"cap":CAP,"initial_slots":5,"cache_batched_forwards":len(table["forward_s"]),
                          "wall_s_each_batch":table["forward_s"],"cache_rows":len(table["h"]),
                          "raw_slots_after_eos_ignored":True,"trials_with_any_eos_in_full_tape":int((lookup["first_eos"]<CAP).sum()),
                          "live_forwards":sum(x["fresh_lm_forwards"] for x in live)},
          "design":{"development_seed_blocks":[4010,4017],"heldout_seed_blocks":[4300,4323],
                    "trials_per_condition_per_block":64,"shared_policy_across_blocks":True,
                    "training_seeds":[4002,4003],"paired_world_randomness":True,"bootstrap_unit":"seed block; 10000 resamples"},
          "development":dev,"aggregate":totals,"estimates":stats,"fault_counts":faults,
          "interface_audit_primary":audit,"live_replays":live}
    write_json(OUT/"d3.json",main)
    (OUT/"d3.svg").write_text(svg(stats),encoding="utf-8")
    print(json.dumps({"estimates":stats,"live_forwards":main["stream_cache"]["live_forwards"],
                      "live_routes":[x["route"] for x in live]},ensure_ascii=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    run()
