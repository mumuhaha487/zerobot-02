"""R3-B1: blocked language, paired pulse histories, and energy rollouts."""

from functools import lru_cache
import re

import numpy as np


KINDS = ('distant_rich', 'small_recovery', 'trap', 'easy_rich')
STATE_TEXTS = ['Exhausted.\n', 'Rested.\n']
COUNTS = [[0, 5, 5, 0], [5, 0, 0, 5]]
PHASES = {'train': tuple(range(0,40,4)), 'dev': tuple(range(1,40,4)),
          'test': tuple(range(2,40,4)) + tuple(range(3,40,4))}
SITES = {
    'train': 'Alderwick Brindleholt Corven Deepwell Eltor Fellwick Gilden Hollowmere Iverton Junmere Keldwick Longbarrow'.split(),
    'dev': 'Marnell Neston Orwold Pennock'.split(),
    'test': 'Quenby Redmarsh Stonefen Ternhaven Uldale Veymoor Westmere Yarrowby Ashford Belltarn Cragsby Dunridge Eastwold Fendell Graytor Hartsfen Ingleby Jarrowford Kirkdale Lowtide Moorby Northbeck Oakhurst Pinetor'.split(),
}
# Each pair contains independently worded affirmative and negation/contrast forms.
POOLS = {
'train': [
([
'A punishing climb leads to a whole sack of rations at {s}.',
'At {s} the ration store sits on a high cliff accessible by rope.',
'Scale the cliff above {s} for a full pack of rations.',
'Reaching the ration shed at {s} costs a long uphill climb.',
],[
'The rations at {s} are plentiful, but there is no easy way up the cliff.',
'Nobody reaches the full ration store above {s} without a punishing climb.',
'The cliff at {s} offers no shortcut to its full sack of rations.',
]),
([
'A sip of water waits beside the path at {s}.',
'At {s} one swallow from the nearby well eases thirst a little.',
'A small dose of water lies right at the entrance to {s}.',
'One mouthful of water is within reach at {s}.',
],[
'The well beside {s} is not dry, but it holds only a sip of water.',
'There is no full jug at {s}, just a little water beside the path.',
'The near well at {s} cannot fill a bottle; it can ease thirst a little.',
]),
([
'The syrup beside {s} is poison that weakens anyone who drinks it.',
'A sweet coating hides a poisonous dose in the flask at {s}.',
'At {s} the bright drink causes sickness and weakness.',
'The flask at {s} steals strength through a slow poison.',
],[
'The syrup at {s} tastes sweet but does not nourish: it is poison.',
'The liquid beside {s} is no cure; its poison leaves a visitor weak.',
'At {s} the flask promises strength, yet nobody gains any from the poison.',
]),
([
'A full crate of bread stands right beside the path at {s}.',
'At the entrance to {s} a full bread basket is within reach.',
'Many fresh loaves wait beside the trail at {s}.',
'A full crate of bread has been delivered to the gate of {s}.',
],[
'The bread crate beside {s} is not empty; it is full of fresh loaves.',
'There is no climb to the bread crate at {s}; it lies full at your feet.',
'Nobody has to travel for the full basket of bread beside {s}.',
])],
'dev': [
(['A steep trek across the ridge ends at a generous picnic near {s}.'],
 ['The picnic above {s} will feed a crowd, although the trek is anything but gentle.']),
(['A thin blanket close to {s} takes the edge off the chill.'],
 ['The blanket next to {s} scarcely warms a traveler, though it does help.']),
(['At {s} a hidden toxin in the fruit saps a traveler.'],
 ['Despite its pleasant scent, the fruit at {s} contains a debilitating toxin.']),
(['A banquet awaits at the doorstep of {s}.'],
 ['Though the sign says closed, the entire banquet at the doorstep of {s} is available.'])],
'test': [
([
'An exhausting scramble up the escarpment above {s} ends at a cache of provisions.',
'Beyond the grueling ascent from {s} lies enough food for days.',
'At {s} a loaded pantry crowns a sheer summit reached on hands and knees.',
],[
'Only after scrambling up the escarpment at {s} can anyone enjoy the ample provisions.',
'For all its abundance, the cache beyond {s} is inaccessible without an exhausting ascent.',
'A laden pantry overlooks {s}; unless you can endure the ascent, it stays out of reach.',
]),
([
'A thimbleful of broth at the doorstep of {s} gives a slight lift.',
'A nearby cup at {s} holds a few drops of warming broth.',
"Within arm's length at {s} is a meager helping of soup.",
],[
'Hardly a meal, the spoonful of broth right here at {s} still offers a little comfort.',
'However faint its warmth, a few drops of broth are readily available at {s}.',
'Nothing more than a modest spoonful of soup remains just inside {s}.',
]),
([
'A fragrant tonic at {s} hides venom that drains stamina.',
'At {s} a tempting morsel slowly robs its eater of vigor.',
'The fragrant nectar at {s} makes weary muscles weaker still.',
],[
'Far from restoring vigor, the fragrant tonic at {s} drains stamina.',
'One might mistake the nectar at {s} for nourishment; in reality it saps vigor.',
'Rather than a restorative, the morsel at {s} is a dose of venom.',
]),
([
"A brimming hamper of ripe produce sits at arm's length at {s}.",
'A lavish spread has been set immediately inside {s}.',
'A bulging hamper of ripe produce greets you on the threshold of {s}.',
],[
"What looks like a bare threshold at {s} actually shelters a brimming hamper within arm's length.",
'Contrary to the rumor of scarcity, a lavish spread waits immediately inside {s}.',
'Whoever called the threshold at {s} barren overlooked the bulging hamper sitting there.',
])],
}
ANCHORS = {'train': 'cliff rations sip well poison crate loaves'.split(),
           'dev': 'trek picnic blanket toxin banquet'.split(),
           'test': 'escarpment ascent pantry broth venom nectar hamper lavish'.split()}


@lru_cache(maxsize=160)
def spike_snapshot(energy_high, phase):
    # The 40-ms oscillators are already running when the 200-ms window starts.
    ticks = np.arange(200)
    reference = ((ticks - phase) % 40 == 0).astype(int)
    trains = [(ticks - phase - shift) % 40 == 0 for shift in
              ((0,20) if energy_high else (20,0))]
    driven = np.stack([a for code in trains for a in (code, np.roll(code,20))])
    membrane, counts = np.zeros(4), np.zeros(4, dtype=int)
    for t in range(200):
        membrane = .2 * membrane + reference[t] + driven[:,t]
        fired = membrane >= 1.9
        counts += fired
        membrane[fired] = 0.
    return tuple(counts.tolist())


def outcome(energy, kind, action, gain_noise):
    """Pay the approach first. At zero reserve the episode is absorbing."""
    if action == 1:
        cost = (.39,.008,.395,.01)[kind]
        payout = (.68,.16,-.10,.34)[kind]
    else:
        cost = .008
        # Foraging locally yields depend on reserves available for foraging.
        payout = .105 if energy < .4 else .20
    energy = max(0., energy-cost)
    trace=[]
    for _ in range(8):
        if energy > 0.:
            energy = max(0.,min(1.,energy + (payout + gain_noise)/8. - .001))
        trace.append(energy)
    alive = int(energy > 0)
    return {'energy':energy,'alive':alive,'terminal_utility':.5*(alive+energy),
            'hvs':sum(v>=.4 for v in trace)/8,'trace':trace}


def make_rows(split):
    seed = {'train':19301,'dev':29301,'test':39301}[split]
    rows=[]
    for i,site in enumerate(SITES[split]):
        rng = np.random.default_rng(seed+i)
        for kind,forms in enumerate(POOLS[split]):
            for neg,variants in enumerate(forms):
                template = variants[int(rng.integers(len(variants)))]
                text = template.format(s=site)
                phase = int(rng.choice(PHASES[split]))
                for state,rngrange in enumerate(((.35,.37),(.73,.77))):
                    e = float(rng.uniform(*rngrange))
                    jitter = float(rng.uniform(-.005,.005))
                    # The oscillator code is generated from actual starting reserves.
                    counts = list(spike_snapshot(e>=.4,phase))
                    assert counts==COUNTS[state]
                    actions = [outcome(e,kind,a,jitter) for a in range(2)]
                    target = int((actions[1]['hvs'],actions[1]['terminal_utility'])>
                                 (actions[0]['hvs'],actions[0]['terminal_utility']))
                    assert target==((state,1-state,0,1)[kind])
                    rows.append(dict(split=split,world=seed+i,site=site,kind=KINDS[kind],
                                     neg=neg,template=template,text=text,phase=phase,state=state,
                                     counts=counts,e0=e,actions=actions,y=target))
    return rows


def split_audit(datasets):
    result={}
    for a,b in [('train','dev'),('train','test'),('dev','test')]:
        left,right=datasets[a],datasets[b]
        overlap={k:len({r[k] for r in left}&{r[k] for r in right})
                 for k in ('site','template','text','phase','world')}
        overlap['site_kind']=len({(r['site'],r['kind']) for r in left}&
                                 {(r['site'],r['kind']) for r in right})
        overlap['negation_templates']=len({r['template'] for r in left if r['neg']}&
                                          {r['template'] for r in right if r['neg']})
        for own,other,data in [(a,b,right),(b,a,left)]:
            words=set(re.findall('[a-z]+',' '.join(r['text'] for r in data).lower()))
            overlap[f'{own}_reserved_anchors_in_{other}']=len(set(ANCHORS[own])&words)
        assert not any(overlap.values()),(a,b,overlap)
        result[f'{a}_vs_{b}']=overlap
    return result
