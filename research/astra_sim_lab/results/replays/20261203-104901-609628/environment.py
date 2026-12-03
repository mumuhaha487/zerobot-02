"""Paired exogenous tapes and a continuous-rate, bounded resource world."""
from dataclasses import dataclass

import numpy as np


DT = 0.2
ACTIONS = ('idle', 'left', 'right', 'engage', 'rest')
EVENTS = ('quiet', 'praise', 'criticism', 'novelty')


@dataclass
class Tape:
    event: np.ndarray
    novelty: np.ndarray
    cue: np.ndarray
    weather: np.ndarray
    u: np.ndarray
    initial_site: int


def make_tape(seed, n):
    # Separate draws for the world's shocks and the policy's categorical sampling.
    a, b = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(a)
    site = int(rng.integers(1, 3))
    event = rng.choice(4, n, p=[0.42, 0.27, 0.13, 0.18])
    novelty = np.where(event == 3, rng.uniform(.75, 1, n), rng.uniform(.02, .20, n))
    cue = np.clip((site * 2 - 3) * .55 + rng.normal(0, .38, n), -1, 1)
    return Tape(event, novelty, cue, rng.uniform(.72, 1.28, n), np.random.default_rng(b).random(n), site)


class World:
    def __init__(self, tape, flip, ecology='switch'):
        self.tape, self.flip, self.ecology = tape, flip, ecology
        self.x = np.array([.72, .74, .55, .20], dtype=float)  # energy, safety, information, fatigue
        self.load = .0
        self.extreme = 0
        self.dead = False

    def site(self, t):
        return 3 - self.tape.initial_site if self.ecology == 'switch' and t >= self.flip else self.tape.initial_site

    def observe(self, t):
        e, s, i, f = self.x
        ev = self.tape.event[t]
        alarm = np.clip(max(.48 - e, .40 - s, .25 - i, i - .85, f - .70, self.load - .55) * 2, 0, 1)
        return np.array([e, s, i, f, (0., 1., -1., 0.)[ev], self.tape.novelty[t], self.tape.cue[t], alarm])

    def potential(self):
        e, s, i, f = self.x
        return .50 * e + .25 * s - .18 * abs(i - .55) - .15 * f - .10 * self.load

    def advance(self, t, action, fire, entropy01):
        before = self.potential()
        e, s, i, f = self.x
        ev, weather = self.tape.event[t], self.tape.weather[t]
        rich = self.site(t)
        # Rates per simulated second; each action holds for one 200-ms interval.
        de = -.031 - .008 * f - .006 * fire - .012 * self.load
        ds = .052 * (.64 - s)
        di = -.030 + .011 * self.tape.novelty[t]
        df = .012 * fire - .007 * (1 - fire)
        if action in (1, 2):
            de += (.245 if action == rich else .018) * weather - .020
            df += .044
            di += .038
        elif action == 3:
            beneficial = self.ecology == 'gentle' or (self.ecology == 'switch' and t < self.flip)
            consequence = (.18 if beneficial else -.20) if ev == 1 else (-.10 if ev == 2 else .018)
            ds += consequence * weather
            de += .55 * consequence
            di += .20 if ev == 3 else .06
            df += .023
        elif action == 4:
            df -= .19
            de += .013
            ds += .030
        # High sustained uncertainty only accrues load while the cortex is awake.
        self.load += (1 - np.exp(-DT / 3.0)) * (float(fire) * max(0, (entropy01 - .72) / .28) - self.load)
        self.x = np.clip(self.x + DT * np.array([de, ds, di, df]), 0, 1)
        e, s, i, f = self.x
        breach = bool(e < .26 or s < .32 or i < .16 or i > .88 or f > .82 or self.load > .76)
        self.extreme = self.extreme + 1 if (s < .10 or i < .04 or i > .97 or f > .96 or self.load > .91) else 0
        self.dead = bool(e <= 0 or self.extreme >= 20)
        # Only a scalar change in physiological viability and a terminal cost go back.
        reward = float(9.0 * (self.potential() - before) - .70 * self.dead)
        return reward, breach
