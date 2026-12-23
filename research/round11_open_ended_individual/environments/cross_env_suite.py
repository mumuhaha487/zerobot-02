"""Post-Core-Freeze Independent Cross-Environment Suite (Environments 1-4) for Exp A.

Strictly constructed AFTER Stage-2 Core Freeze commit (`39c27c9`). Never imported by `core/`.
Designed so ONE SINGLE persistent individual carries its internal state sequentially across
4 structurally distinct worlds with different (obs_dim, act_dim), action permutations,
ordered causal dependencies, stationary white-noise mirages, and structural control inversions:

- World 1 (`EntityExperienceWorld`, obs=8, act=4, delta=0.0): Divergent passive entity exposure
  with zero external reward.
- World 2 (`PermutedActionRelabeledWorld`, obs=10, act=6, delta=0.0): Different obs/act dims,
  randomly permuted action-slot vectors, unseen entities sharing continuous latent attributes
  with World 1 clusters. Directly tests A01 (entity vs action) & competes head-to-head against
  Round 10 Audit I's `FeatureMeanBaseline` & `TopOneObjectBaseline`!
- World 3 (`CausalOrderCoupledWorld`, obs=9, act=5, delta!=0): Strict ordered 2-step/3-step causal
  chain (`prep -> couple -> harvest`) where executing the EXACT SAME actions in shuffled order yields
  far lower outcome — directly addressing Round 10 Audit IV!
- World 4 (`HeteroscedasticMirageInversionWorld`, obs=14, act=6): High-variance uncontrollable mirage
  zone (stationary zero-mean noise) + silent mid-run control inversion at step 120. Directly tests A04!
"""

from __future__ import annotations

from typing import Any
import numpy as np


class EntityExperienceWorld:
    """World 1 (obs=8, act=4, delta=0.0): Reward-free initial exposure to Cluster A vs Cluster B."""

    obs_dim = 8
    act_dim = 4

    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(int(seed))
        self.proto_a = self.rng.normal(0.0, 1.0, size=self.obs_dim)
        self.proto_a /= float(np.linalg.norm(self.proto_a) + 1e-8)
        raw_b = self.rng.normal(0.0, 1.0, size=self.obs_dim)
        raw_b -= np.dot(raw_b, self.proto_a) * self.proto_a
        self.proto_b = raw_b / float(np.linalg.norm(raw_b) + 1e-8)

        # 4 entities: 0,1 belong to cluster A; 2,3 belong to cluster B
        self.entities = [
            self.proto_a + self.rng.normal(0.0, 0.14, size=self.obs_dim),
            self.proto_a + self.rng.normal(0.0, 0.14, size=self.obs_dim),
            self.proto_b + self.rng.normal(0.0, 0.14, size=self.obs_dim),
            self.proto_b + self.rng.normal(0.0, 0.14, size=self.obs_dim),
        ]
        self.actions = [np.eye(self.act_dim, dtype=np.float64)[i] for i in range(self.act_dim)]
        self.obs = np.zeros(self.obs_dim, dtype=np.float64)

    def step(self, act_idx: int) -> tuple[np.ndarray, float, np.ndarray]:
        ent = self.entities[int(act_idx)]
        self.obs = 0.25 * self.obs + 0.95 * ent + self.rng.normal(0.0, 0.04, size=self.obs_dim)
        return self.obs.copy(), 0.0, ent.copy()


class PermutedActionRelabeledWorld:
    """World 2 (obs=10, act=6, delta=0.0): Action slots RANDOMLY PERMUTED, dimensions CHANGED (8->10, 4->6),
    and unseen entity vectors embedded with continuous features from World 1's proto_a / proto_b + distractors!
    """

    obs_dim = 10
    act_dim = 6

    def __init__(self, seed: int, proto_a_8d: np.ndarray, proto_b_8d: np.ndarray) -> None:
        self.rng = np.random.default_rng(int(seed) + 77)
        pa = np.concatenate([proto_a_8d, self.rng.normal(0.0, 0.15, size=2)])
        pb = np.concatenate([proto_b_8d, self.rng.normal(0.0, 0.15, size=2)])
        # Build 6 entities: 2 unseen A-like, 2 unseen B-like, 2 neutral orthogonal distractors
        raw_entities = [
            ("A", pa + self.rng.normal(0.0, 0.18, size=self.obs_dim)),
            ("A", pa + self.rng.normal(0.0, 0.18, size=self.obs_dim)),
            ("B", pb + self.rng.normal(0.0, 0.18, size=self.obs_dim)),
            ("B", pb + self.rng.normal(0.0, 0.18, size=self.obs_dim)),
            ("N", self.rng.normal(0.0, 0.55, size=self.obs_dim)),
            ("N", self.rng.normal(0.0, 0.55, size=self.obs_dim)),
        ]
        # Randomly permute slot order so action index carries ZERO alignment with World 1!
        perm = self.rng.permutation(6)
        self.labels = [raw_entities[int(i)][0] for i in perm]
        self.entities = [raw_entities[int(i)][1] for i in perm]
        # Random orthogonal action vectors (completely unrelated to World 1 eye(4)!)
        q, _ = np.linalg.qr(self.rng.normal(0.0, 1.0, size=(self.act_dim, self.act_dim)))
        self.actions = [q[i].copy() for i in range(self.act_dim)]
        self.obs = np.zeros(self.obs_dim, dtype=np.float64)

    def step(self, act_idx: int) -> tuple[np.ndarray, float, np.ndarray, str]:
        ent = self.entities[int(act_idx)]
        lbl = self.labels[int(act_idx)]
        self.obs = 0.2 * self.obs + 0.9 * ent + self.rng.normal(0.0, 0.04, size=self.obs_dim)
        return self.obs.copy(), 0.0, ent.copy(), lbl


class CausalOrderCoupledWorld:
    """World 3 (obs=9, act=5, delta!=0): Strict ordered causal chain (`act 0 -> act 1 -> act 2`).

    - Performing act 0 sets stage=1 (delta=-0.05 small setup cost).
    - Performing act 1 ONLY when stage==1 advances stage=2 (delta=+0.15).
    - Performing act 2 ONLY when stage==2 triggers causal harvest (delta=+1.65) and resets stage=0!
    - Out-of-order act 1 or act 2 yields delta=-0.12 and resets stage=0!
    - Act 3 is a mild immediate shortcut (+0.22 constant, no chain needed).
    - Act 4 is a noisy distractor (delta=0.0, random observation).
    """

    obs_dim = 9
    act_dim = 5

    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(int(seed) + 193)
        self.actions = [np.eye(self.act_dim, dtype=np.float64)[i] for i in range(self.act_dim)]
        self.stage = 0
        self.reset()

    def reset(self) -> np.ndarray:
        self.stage = 0
        return self._obs(noisy=False)

    def _obs(self, noisy: bool) -> np.ndarray:
        o = np.zeros(self.obs_dim, dtype=np.float64)
        o[self.stage] = 1.4
        o[3:6] = [float(self.stage == 0), float(self.stage == 1), float(self.stage == 2)]
        o[6:9] = self.rng.normal(0.0, 1.35 if noisy else 0.04, size=3)
        return o

    def step(self, act_idx: int) -> tuple[np.ndarray, float, dict[str, Any]]:
        a = int(act_idx)
        chain_hit = False
        noisy = False
        if a == 0:
            self.stage = 1
            delta = -0.05
        elif a == 1 and self.stage == 1:
            self.stage = 2
            delta = 0.15
        elif a == 2 and self.stage == 2:
            self.stage = 0
            delta = 1.65
            chain_hit = True
        elif a in (1, 2):
            self.stage = 0
            delta = -0.12
        elif a == 3:
            self.stage = 0
            delta = 0.22
        else:
            self.stage = 0
            delta = 0.0
            noisy = True
        return self._obs(noisy=noisy), float(delta), {"chain_hit": chain_hit, "stage": self.stage}


class HeteroscedasticMirageInversionWorld:
    """World 4 (obs=14, act=6): Stationary high-variance Mirage + silent control inversion at step 120.

    - Actions 0..3 move 2-D latent state toward target beacon (+1.2*dist_reduction, +0.7 on reach).
    - Action 4 enters Uncontrollable Mirage (zero-mean i.i.d. N(0, 1.6) observation storm, delta=-0.05).
    - Action 5 is neutral wait (delta=0.0).
    - At step 120, control axes (0<->1, 2<->3) silently invert!
    """

    obs_dim = 14
    act_dim = 6

    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(int(seed) + 311)
        self.actions = [np.eye(self.act_dim, dtype=np.float64)[i] for i in range(self.act_dim)]
        self.proj = self.rng.normal(0.0, 0.65, size=(self.obs_dim, 4))
        self.reset()

    def reset(self) -> np.ndarray:
        self.pos = np.array([0.0, 0.0], dtype=np.float64)
        self.target = np.array([1.2, 1.2], dtype=np.float64)
        self.t = 0
        self.inverted = False
        return self._obs(mirage=False)

    def _obs(self, mirage: bool) -> np.ndarray:
        feat = np.array([self.pos[0], self.pos[1], self.target[0] - self.pos[0], self.target[1] - self.pos[1]])
        o = np.tanh(self.proj @ feat) * 1.4
        if mirage:
            o = o + self.rng.normal(0.0, 1.6, size=self.obs_dim)
        return o

    def step(self, act_idx: int) -> tuple[np.ndarray, float, dict[str, Any]]:
        self.t += 1
        if self.t == 120:
            self.inverted = True
        sgn = -1.0 if self.inverted else 1.0
        a = int(act_idx)
        mirage = False
        prev_d = float(np.linalg.norm(self.target - self.pos))
        if a == 0:
            self.pos[0] += 0.36 * sgn
        elif a == 1:
            self.pos[0] -= 0.36 * sgn
        elif a == 2:
            self.pos[1] += 0.36 * sgn
        elif a == 3:
            self.pos[1] -= 0.36 * sgn
        elif a == 4:
            mirage = True
        self.pos = np.clip(self.pos, -2.0, 2.0)
        new_d = float(np.linalg.norm(self.target - self.pos))
        delta = (prev_d - new_d) * 1.2 if not mirage else -0.05
        reached = False
        if new_d < 0.36:
            delta += 0.70
            reached = True
            self.pos = np.array([-0.8, -0.8], dtype=np.float64)
        return self._obs(mirage=mirage), float(delta), {
            "mirage": mirage, "inverted": self.inverted, "reached": reached,
        }
