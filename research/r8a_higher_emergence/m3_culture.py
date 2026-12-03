"""Finite lives, shared geography, and observational transition learning."""

from random import Random
from statistics import mean


LIFE, OVERLAP, GENS, TYPES = 250, 50, 10, 12
EXPLORE = 0.12
ARMS = ('intact', 'orphan', 'shuffle')
THRESHOLDS = {
    'late_vs_founder': 0.03, 'late_vs_orphan': 0.03, 'late_vs_shuffle': 0.03,
    'growth_after_handoff': 0.03, 'breadth_growth': 0.05,
    'founder_persistence': 0.10, 'foster_gain': 0.10, 'foster_preference': 0.10,
}


def _idx(cue, route, stage):
    return (2 * cue + route) * 2 + stage - 1


def _draw(vals, u):
    if u < EXPLORE:
        return int(len(vals) * u / EXPLORE)
    high = max(vals)
    tied = [i for i, v in enumerate(vals) if v == high]
    return tied[min(len(tied) - 1, int(len(tied) * (u - EXPLORE) / (1. - EXPLORE)))]


class Body:
    def __init__(self):
        self.up = [[0] * 3 for _ in range(4 * TYPES)]
        self.n = [[0] * 3 for _ in range(4 * TYPES)]
        self.p = [[1. / 3.] * 3 for _ in range(4 * TYPES)]
        self.food = self.meals = 0
        self.energy = 0.38

    def transition(self, cue, route, stage, a, passed):
        k = _idx(cue, route, stage)
        self.n[k][a] += 1
        self.up[k][a] += int(passed)
        self.p[k][a] = (1. + self.up[k][a]) / (3. + self.n[k][a])

    def routes(self, cue):
        food = self.food / self.meals if self.meals else 0.
        start = 4 * cue
        return [food * max(self.p[start + 2 * r]) * max(self.p[start + 2 * r + 1])
                for r in (0, 1)]

    def gate(self, cue, route, stage, u):
        estimates = self.p[_idx(cue, route, stage)]
        return _draw(estimates if self.meals else (0., 0., 0.), u)

    def health(self, extra):
        old = self.energy
        self.energy = min(1., max(0., old + .055 * (.29 - old) - .003 + extra))
        return self.energy - old


def _world(seed):
    env = Random(seed * 1000 + 31)
    safe = [(env.randrange(3), env.randrange(3)) for _ in range(TYPES)]
    calendar = [env.randrange(TYPES) for _ in range((GENS * LIFE) // 4 + 1)]
    tapes = []
    for g in range(GENS):
        decisions = Random(seed * 1000 + 100 + g)
        tapes.append([decisions.random() for _ in range(LIFE)])
    return safe, calendar, tapes


def _observe(body, prev, now):
    # Each motor token contains only the place where movement began and its direction.
    if prev is None or now is None:
        return
    phase, cue, route, action = prev
    if phase in (1, 2) and now[1] == cue and now[2] == route:
        body.transition(cue, route, phase, action, now[0] == phase + 1)


def _scramble(trace, rng):
    trace = trace.copy()
    for phase in (1, 2):
        ind = [i for i, token in enumerate(trace) if token is not None and token[0] == phase]
        actions = [trace[i][3] for i in ind]
        rng.shuffle(actions)
        for i, a in zip(ind, actions):
            trace[i] = (*trace[i][:3], a)
    return trace


def _demo(trace, safe, split):
    pairs = set()
    for i in range(len(trace) - 2):
        if split and i < OVERLAP // 2 <= i + 2:
            continue
        one, two, eat = trace[i:i + 3]
        if one is None or two is None or eat is None or (one[0], two[0], eat[0]) != (1, 2, 3):
            continue
        if one[1:3] == two[1:3] == eat[1:3] and (one[3], two[3]) == safe[one[1]]:
            pairs.add(one[1:3])
    return pairs


def _probe(body, safe, demo):
    a_prob = complete = undemonstrated = 0
    for c in range(TYPES):
        a, b = body.routes(c)
        a_prob += EXPLORE / 2 + (1. - EXPLORE) * (1. if a > b else .5 if a == b else 0.)
        mastered = []
        for r in (0, 1):
            for s in (1, 2):
                k, a = _idx(c, r, s), safe[c][s - 1]
                if (body.up[k][a] == 0 or body.p[k].count(max(body.p[k])) != 1
                        or body.p[k][a] != max(body.p[k])):
                    break
            else:
                mastered.append((c, r))
        complete += bool(mastered)
        undemonstrated += any(pair not in demo for pair in mastered)
    return a_prob / TYPES, complete / TYPES, undemonstrated / TYPES


def _life(world, g, view, lock=None, split=False):
    safe, calendar, tapes = world
    assert len(view) == OVERLAP
    body = Body()
    prev = None
    route, accessible = 0, False
    tail, late_choices = [], []
    healthy, elder_healthy, lived, youth_choices = 0, 0, 0, []
    probe = None
    demo = _demo(view, safe, split)
    for age, u in enumerate(tapes[g]):
        if age == OVERLAP:
            probe = _probe(body, safe, demo) if body.energy > 0. else (.5, 0., 0.)
        token = None
        if body.energy > 0.:
            lived += 1
            if age < OVERLAP:
                if split and age == OVERLAP // 2:
                    prev = None
                _observe(body, prev, view[age])
                prev = view[age]
            phase = age % 4
            cue = calendar[(g * (LIFE - OVERLAP) + age) // 4]
            extra = 0.
            if phase == 0:
                route = lock if lock is not None and age < LIFE - OVERLAP else _draw(body.routes(cue), u)
                accessible = True
                token = (0, cue, -1, route)
                if age >= LIFE - OVERLAP:
                    late_choices.append(route)
                if OVERLAP <= age < 2 * OVERLAP:
                    youth_choices.append(route)
            elif phase in (1, 2) and accessible:
                act = body.gate(cue, route, phase, u)
                token = (phase, cue, route, act)
                accessible = act == safe[cue][phase - 1]
                body.transition(cue, route, phase, act, accessible)
                if not accessible:
                    extra = -.018
            elif phase == 3 and accessible:
                token = (3, cue, route, 0)
                extra = .17
            else:
                token = (-1, cue, route, 0)
            change = body.health(extra)
            if phase == 3 and accessible:
                body.food += change
                body.meals += 1
            if OVERLAP <= age < 2 * OVERLAP:
                healthy += body.energy >= .32
            if age >= LIFE - OVERLAP:
                elder_healthy += body.energy >= .32
        if age >= LIFE - OVERLAP:
            tail.append(token)
    assert probe is not None and len(tail) == OVERLAP
    adult_breadth = _probe(body, safe, set())[1]
    return dict(hvs=healthy / OVERLAP, route_a=probe[0], breadth=probe[1],
                undemonstrated=probe[2], observed_complete_pairs=len(demo), active_steps=lived,
                adult_breadth=adult_breadth, elder_hvs=elder_healthy / OVERLAP,
                youth_route_a=youth_choices.count(0) / len(youth_choices) if youth_choices else None,
                elder_route_a=late_choices.count(0) / len(late_choices) if late_choices else None), tail


def _series(rows, k):
    return [r[k] for r in rows]


def _block(seed):
    world = _world(seed)
    empty = [None] * OVERLAP
    arms = {}
    for arm in ARMS:
        rows, tail = [], empty
        for g in range(GENS):
            if arm == 'orphan':
                view = empty
            elif arm == 'shuffle':
                view = _scramble(tail, Random(seed * 1000 + 200 + g))
            else:
                view = tail
            row, tail = _life(world, g, view)
            rows.append(row)
        arms[arm] = rows
    assert arms['intact'][0] == arms['orphan'][0] == arms['shuffle'][0]
    families, gen4_tail = [], []
    for lock in (0, 1):
        rows, tail = [], empty
        for g in range(GENS):
            row, tail = _life(world, g, tail, lock=lock if g == 0 else None, split=g == 4)
            rows.append(row)
            if g == 3:
                gen4_tail.append(tail)
        families.append(rows)
    swapped = []
    for source in (0, 1):
        view = gen4_tail[source][:25] + gen4_tail[1 - source][25:]
        row, _ = _life(world, 4, view, split=True)
        swapped.append(row)

    f = [r[4]['route_a'] for r in families]
    s = [r['route_a'] for r in swapped]
    founder = (f[0] + 1. - f[1]) / 2.
    foster = (1. - s[0] + s[1]) / 2.
    elder = [r[3]['elder_route_a'] for r in families]
    elder_oriented = all(x is not None for x in elder) and elder[0] > .5 > elder[1]
    def actual(prob, pref):
        if pref is None or pref == .5:
            return .5
        return prob if pref > .5 else 1. - prob
    checks = dict(founder_g5=founder, adopt_g5=foster, sham_adopt_g5=1. - founder,
                  actual_adopt_g5=mean(actual(s[i], elder[1-i]) for i in (0, 1)),
                  actual_source_g5=mean(actual(s[i], elder[i]) for i in (0, 1)),
                  actual_elders_oriented=bool(elder_oriented),
                  perfect=bool(elder_oriented and f[0] > .5 > f[1] and s[0] < .5 < s[1]))
    h = {k: _series(arms[k], 'hvs') for k in ARMS}
    b = _series(arms['intact'], 'breadth')
    late = mean(h['intact'][4:])
    d = dict(late_vs_founder=late - h['intact'][0], late_vs_orphan=late - mean(h['orphan'][4:]),
             late_vs_shuffle=late - mean(h['shuffle'][4:]),
             growth_after_handoff=mean(h['intact'][7:]) - mean(h['intact'][1:4]),
             breadth_growth=mean(b[7:]) - mean(b[1:4]), founder_persistence=founder - .5,
             foster_gain=foster - (1. - founder), foster_preference=foster - .5)
    return dict(seed=seed, arms=arms, families={'A': families[0], 'B': families[1]},
                swapped_g5={'A_to_B': swapped[0], 'B_to_A': swapped[1]}, tradition=checks,
                differences=d)


def run(seeds: list[int]) -> dict:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Expected a nonempty list of independent world seeds')
    blocks = [_block(seed) for seed in seeds]
    curves = {k: {arm: [mean(b['arms'][arm][g][k] for b in blocks) for g in range(GENS)]
                  for arm in ARMS} for k in ('hvs', 'breadth', 'undemonstrated', 'active_steps',
                                             'adult_breadth', 'elder_hvs')}
    curves['route_a'] = {f: [mean(b['families'][f][g]['route_a'] for b in blocks)
                             for g in range(GENS)] for f in ('A', 'B')}
    contrasts = {k: [b['differences'][k] for b in blocks] for k in THRESHOLDS}
    summary = {k: mean(v) for k, v in contrasts.items()}
    summary.update({k: mean(b['tradition'][k] for b in blocks) for k in blocks[0]['tradition']})
    summary['perfect_blocks'] = sum(b['tradition']['perfect'] for b in blocks)
    summary['elder_oriented_blocks'] = sum(b['tradition']['actual_elders_oriented'] for b in blocks)
    return dict(module='M3', parameters=dict(lifespan=LIFE, overlap=OVERLAP, generations=GENS,
                contexts=TYPES, youth_age=[50, 99], generations_late=[5, 10], exploration=EXPLORE),
                curves=curves, blocks=blocks, contrasts=contrasts, thresholds=dict(THRESHOLDS),
                summary=summary)
