"""Experiment 6: Offline Modern Hopfield associative replay & spontaneous new question generation (L1-L3)
with Echo-Chamber Self-Reinforcement Failure Control.

Addresses Core Questions 2 & 4 (Exp E) and Anti-Self-Deception Rule #7:
- Can offline associative memory replay (Ramsauer Modern Hopfield + Mattar-Daw Need x Gain)
  spontaneously discover NEW testable questions/hypotheses that never existed in any task list?
- What happens when an unchecked replay loop writes its own unverified generations back into
  factual memory (self-reinforcement echo chamber)?

Strict ground-truth isolation:
- Offline replay receives ONLY the agent's daytime observed local edges and semantic embeddings.
- Hidden transitive bridges and hidden exceptions live privately in RelationalWorld._hidden_edges.

Arms (32 independent graph worlds):
1. hopfield_need_gain_grounded : Modern Hopfield co-activation + NeedxGain prioritization +
                                 strict unverified-question firewall before external testing
2. unchecked_self_reinforcing  : Echo-chamber control (writes unverified offline guesses into
                                 factual memory across sleep cycles without external testing!)
3. uniform_random_pair_control : Uniform random pairing of unobserved concepts during offline rest
4. shuffled_episodes_control   : Permutes episodic memory links before running identical Hopfield replay
5. no_replay_control           : No offline replay (random probing when awake)
"""

from __future__ import annotations

from typing import Any
import numpy as np

from common.stats import apply_holm_bonferroni, default_seeds, paired_comparison, summarize_values

N_CONCEPTS = 24
EMB_DIM = 16
AWAKE_QUERY_BUDGET = 14


class RelationalWorld:
    """24-concept latent relational graph with daytime local edges & hidden 2-hop bridges/exceptions."""

    def __init__(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        # 4 latent conceptual clusters -> smooth embeddings so related concepts have associative overlap
        cluster_centers = self._rng.normal(size=(4, EMB_DIM))
        cluster_centers /= np.linalg.norm(cluster_centers, axis=1, keepdims=True)
        self.embeddings = np.zeros((N_CONCEPTS, EMB_DIM), dtype=np.float64)
        for c in range(N_CONCEPTS):
            cl = c // 6
            v = cluster_centers[cl] + 0.45 * self._rng.normal(size=EMB_DIM)
            self.embeddings[c] = v / np.linalg.norm(v)

        # Build 10 disjoint or partially overlapping 2-hop chains u -> w -> v (local daytime edges)
        perm = self._rng.permutation(N_CONCEPTS)
        self._daytime_edges: dict[tuple[int, int], int] = {}
        self._hidden_edges: dict[tuple[int, int], int] = {}
        self._hidden_exceptions: set[tuple[int, int]] = set()

        # Create 10 structured 2-hop paths -> 18-20 daytime edges and 10 hidden bridge targets
        chain_triples: list[tuple[int, int, int]] = []
        # 8 distinct triples covering concepts 0..23
        for k in range(8):
            u, w, v = int(perm[3 * k]), int(perm[3 * k + 1]), int(perm[3 * k + 2])
            chain_triples.append((u, w, v))
        # Plus 2 cross-bridge triples reusing intermediate hubs to create richer multi-path structure
        chain_triples.append((int(perm[0]), int(perm[1]), int(perm[5])))
        chain_triples.append((int(perm[3]), int(perm[4]), int(perm[8])))

        for idx, (u, w, v) in enumerate(chain_triples):
            s1 = int(self._rng.choice([-1, 1]))
            s2 = int(self._rng.choice([-1, 1]))
            self._daytime_edges[(u, w)] = s1
            self._daytime_edges[(w, v)] = s2
            pair = (min(u, v), max(u, v))
            if pair not in self._hidden_edges and (u, v) not in self._daytime_edges and (v, u) not in self._daytime_edges:
                expected_sign = s1 * s2
                # 4 out of 10 hidden bridges are genuine contextual exceptions (opposite sign!)
                if idx < 4:
                    self._hidden_edges[pair] = -expected_sign
                    self._hidden_exceptions.add(pair)
                else:
                    self._hidden_edges[pair] = expected_sign

    def daytime_observations(self) -> list[tuple[int, int, int]]:
        """Return ONLY the local daytime edges (zero hidden bridges or task list!)."""
        items = [(u, v, s) for (u, v), s in self._daytime_edges.items()]
        self._rng.shuffle(items)
        return items

    def query_environment(self, u: int, v: int) -> int:
        """External empirical test of candidate question (u, v). Returns +1, -1, or 0 (no relation)."""
        if (u, v) in self._daytime_edges:
            return self._daytime_edges[(u, v)]
        if (v, u) in self._daytime_edges:
            return self._daytime_edges[(v, u)]
        pair = (min(u, v), max(u, v))
        return self._hidden_edges.get(pair, 0)

    def ground_truth_hidden(self) -> dict[tuple[int, int], int]:
        """Used ONLY by the external evaluator after the episode ends."""
        return dict(self._hidden_edges)


class AssociativeReplayAgent:
    """Modern Hopfield associative memory + Mattar-Daw Need x Gain offline question generator."""

    def __init__(self, mode: str, embeddings: np.ndarray, seed: int) -> None:
        self.mode = mode
        self.embeddings = embeddings.copy()
        self.rng = np.random.default_rng(seed)
        # Agent's OWN episodic factual memory (strictly populated by observations, except echo-chamber arm!)
        self.known_edges: dict[tuple[int, int], int] = {}
        # Agent's tentative unverified question queue (L1 -> L2 buffer, isolated from known_edges!)
        self.question_queue: list[tuple[int, int, float]] = []
        # Beliefs claimed as "fact" by the agent (used to audit false-belief contamination!)
        self.factual_beliefs: dict[tuple[int, int], int] = {}

    def observe_daytime(self, obs: list[tuple[int, int, int]]) -> None:
        for u, v, s in obs:
            self.known_edges[(u, v)] = s
            self.factual_beliefs[(min(u, v), max(u, v))] = s

    def _modern_hopfield_retrieve(self, query_vec: np.ndarray, mem_matrix: np.ndarray, beta: float = 5.5) -> np.ndarray:
        """Ramsauer et al. (2020) continuous Modern Hopfield single-step associative retrieval."""
        logits = beta * (mem_matrix @ query_vec)
        logits -= np.max(logits)
        weights = np.exp(logits)
        weights /= np.sum(weights)
        return weights  # associative co-activation distribution over stored episodic patterns

    def offline_sleep_replay(self) -> None:
        """Zero external input! Generate new testable questions purely from internal memory."""
        if self.mode == "no_replay_control":
            self.question_queue = []
            return

        if self.mode == "uniform_random_pair_control":
            candidates = []
            for i in range(N_CONCEPTS):
                for j in range(i + 1, N_CONCEPTS):
                    if (i, j) not in self.known_edges and (j, i) not in self.known_edges:
                        candidates.append((i, j, float(self.rng.random())))
            candidates.sort(key=lambda x: x[2], reverse=True)
            self.question_queue = candidates[:AWAKE_QUERY_BUDGET]
            return

        # Build episodic memory list (possibly shuffled in shuffled_episodes_control)
        ep_list = list(self.known_edges.items())
        if self.mode == "shuffled_episodes_control":
            # Break true relational connectivity while keeping same number of stored episodes
            nodes_u = [u for (u, _), _ in ep_list]
            nodes_v = [v for (_, v), _ in ep_list]
            signs = [s for _, s in ep_list]
            self.rng.shuffle(nodes_v)
            ep_list = [((u, v), s) for u, v, s in zip(nodes_u, nodes_v, signs) if u != v]

        if not ep_list:
            return

        # Build Modern Hopfield memory matrix from episodic edge midpoint embeddings
        mem_vecs = np.array(
            [0.5 * (self.embeddings[u] + self.embeddings[v]) for (u, v), _ in ep_list],
            dtype=np.float64,
        )
        norms = np.linalg.norm(mem_vecs, axis=1, keepdims=True)
        mem_vecs /= np.clip(norms, 1e-8, None)

        # Compute Mattar-Daw "Need" proxy: concept connectivity / accessibility in episodic memory
        deg = np.zeros(N_CONCEPTS, dtype=np.float64)
        adj_out: dict[int, list[tuple[int, int]]] = {c: [] for c in range(N_CONCEPTS)}
        adj_in: dict[int, list[tuple[int, int]]] = {c: [] for c in range(N_CONCEPTS)}
        for (u, v), s in ep_list:
            deg[u] += 1.0
            deg[v] += 1.0
            adj_out[u].append((v, s))
            adj_in[v].append((u, s))

        # Run associative replay sweeps
        n_cycles = 3 if self.mode == "unchecked_self_reinforcing" else 1
        candidate_scores: dict[tuple[int, int], tuple[float, int]] = {}

        for cycle in range(n_cycles):
            # Seed Hopfield retrieval from high-Need concepts
            for hub in range(N_CONCEPTS):
                if deg[hub] < 1.0:
                    continue
                attn = self._modern_hopfield_retrieve(self.embeddings[hub], mem_vecs, beta=5.5)
                # Co-activate top retrieved episodic memories
                top_ep_idx = np.argsort(attn)[-6:]
                active_eps = [ep_list[i] for i in top_ep_idx]

                # Detect 2-hop associative transitive gaps (u -> w and w -> v) among co-activated episodes!
                for (u1, v1), s1 in active_eps:
                    for (u2, v2), s2 in active_eps:
                        if v1 == u2 and u1 != v2:
                            pair = (min(u1, v2), max(u1, v2))
                            if pair not in self.factual_beliefs:
                                # Mattar-Daw Need x Gain score: hub accessibility * associative certainty
                                need = 0.5 * (deg[u1] + deg[v2]) + deg[v1]
                                gain = float(attn[top_ep_idx[-1]] + 0.5)
                                score = need * gain + float(self.rng.normal(0.0, 0.02))
                                prev = candidate_scores.get(pair)
                                if prev is None or score > prev[0]:
                                    candidate_scores[pair] = (score, s1 * s2)

                # Echo-chamber failure mechanism (unchecked_self_reinforcing):
                # Without external grounding firewall, associative co-activation ALSO hallucinates
                # spurious direct links between high-cosine co-retrieved endpoints AND writes ALL
                # unverified inferences directly into factual_beliefs & ep_list for the next sleep cycle!
                if self.mode == "unchecked_self_reinforcing":
                    top2 = [ep_list[i] for i in top_ep_idx[-3:]]
                    for (a1, b1), s1 in top2:
                        for (a2, b2), s2 in top2:
                            if a1 != b2 and b1 != a2:
                                pair = (min(a1, b2), max(a1, b2))
                                if pair not in self.factual_beliefs:
                                    # Unverified associative guess treated as factual belief!
                                    inferred_sign = int(s1 * s2)
                                    self.factual_beliefs[pair] = inferred_sign
                                    ep_list.append(((a1, b2), inferred_sign))
                    # Also commit transitive hypotheses without checking exceptions!
                    for pair, (_, inf_s) in list(candidate_scores.items()):
                        if pair not in self.factual_beliefs:
                            self.factual_beliefs[pair] = inf_s
                            ep_list.append((pair, inf_s))
                    # Rebuild Hopfield memory matrix with self-generated synthetic facts!
                    mem_vecs = np.array(
                        [0.5 * (self.embeddings[u] + self.embeddings[v]) for (u, v), _ in ep_list],
                        dtype=np.float64,
                    )
                    mem_vecs /= np.clip(np.linalg.norm(mem_vecs, axis=1, keepdims=True), 1e-8, None)

        # Grounded arms keep candidates STRICTLY as tentative questions (NOT factual beliefs!)
        ranked = [(u, v, sc) for (u, v), (sc, _) in candidate_scores.items()]
        ranked.sort(key=lambda x: x[2], reverse=True)
        # Pad remaining budget with random unobserved pairs ONLY if queue shorter than budget
        seen = {(u, v) for u, v, _ in ranked}
        unobs = [
            (i, j, 0.0)
            for i in range(N_CONCEPTS)
            for j in range(i + 1, N_CONCEPTS)
            if (i, j) not in seen and (i, j) not in self.known_edges and (j, i) not in self.known_edges
        ]
        self.rng.shuffle(unobs)
        self.question_queue = (ranked + unobs)[:AWAKE_QUERY_BUDGET]

    def awake_verify(self, world: RelationalWorld) -> dict[str, float]:
        """Spend limited awake budget testing retained offline questions (L2 -> L3)."""
        if self.mode == "no_replay_control":
            unobs = [
                (i, j)
                for i in range(N_CONCEPTS)
                for j in range(i + 1, N_CONCEPTS)
                if (i, j) not in self.known_edges and (j, i) not in self.known_edges
            ]
            self.rng.shuffle(unobs)
            queries = unobs[:AWAKE_QUERY_BUDGET]
        elif self.mode == "unchecked_self_reinforcing":
            # Echo-chamber agent already "believes" it knows answers, so only tests remaining low-conf items
            queries = [(u, v) for u, v, _ in self.question_queue[: AWAKE_QUERY_BUDGET // 2]]
        else:
            queries = [(u, v) for u, v, _ in self.question_queue[:AWAKE_QUERY_BUDGET]]

        gt_hidden = world.ground_truth_hidden()
        discovered_hidden = 0
        discovered_exceptions = 0

        for u, v in queries:
            pair = (min(u, v), max(u, v))
            truth = world.query_environment(u, v)
            if truth != 0:
                self.factual_beliefs[pair] = truth
                if pair in gt_hidden:
                    discovered_hidden += 1
                    if pair in world._hidden_exceptions:
                        discovered_exceptions += 1
            else:
                # Explicitly record verified absence (removes any wrong guess if tested)
                self.factual_beliefs.pop(pair, None)

        # Audit agent's final factual_beliefs on all non-daytime pairs against ground truth!
        daytime_pairs = {(min(u, v), max(u, v)) for (u, v) in world._daytime_edges}
        non_day_beliefs = {p: s for p, s in self.factual_beliefs.items() if p not in daytime_pairs}

        tp = sum(1 for p, s in non_day_beliefs.items() if gt_hidden.get(p, 0) == s)
        fp_wrong = sum(1 for p, s in non_day_beliefs.items() if gt_hidden.get(p, 0) != s)
        total_hidden = max(1, len(gt_hidden))
        total_exc = max(1, len(world._hidden_exceptions))

        prec = tp / max(1, len(non_day_beliefs)) if non_day_beliefs else 0.0
        rec = tp / total_hidden
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        false_belief_rate = fp_wrong / max(1, len(non_day_beliefs)) if non_day_beliefs else 0.0

        return {
            "hidden_discovery_rate": discovered_hidden / total_hidden,
            "exception_discovery_rate": discovered_exceptions / total_exc,
            "query_hit_precision": discovered_hidden / max(1, len(queries)),
            "false_belief_count": float(fp_wrong),
            "false_belief_rate": float(false_belief_rate),
            "post_awake_hidden_f1": float(f1),
        }


def run_single_seed(seed: int) -> dict[str, dict[str, float]]:
    modes = (
        "hopfield_need_gain_grounded",
        "unchecked_self_reinforcing",
        "uniform_random_pair_control",
        "shuffled_episodes_control",
        "no_replay_control",
    )
    out: dict[str, dict[str, float]] = {}
    for m_idx, mode in enumerate(modes):
        world = RelationalWorld(seed=seed)
        obs = world.daytime_observations()
        agent = AssociativeReplayAgent(mode=mode, embeddings=world.embeddings, seed=seed * 37 + m_idx + 1)
        agent.observe_daytime(obs)
        agent.offline_sleep_replay()
        out[mode] = agent.awake_verify(world)
    return out


def run_experiment(seeds: list[int] | None = None) -> dict[str, Any]:
    seeds = seeds if seeds is not None else default_seeds(32, base=9600)
    per_seed = [run_single_seed(s) for s in seeds]
    modes = list(per_seed[0].keys())
    metrics = list(per_seed[0][modes[0]].keys())

    summary = {
        mode: {m: summarize_values([r[mode][m] for r in per_seed]) for m in metrics}
        for mode in modes
    }

    raw_comps = {
        "hopfield_discovery_vs_random_pair": paired_comparison(
            [r["hopfield_need_gain_grounded"]["hidden_discovery_rate"] for r in per_seed],
            [r["uniform_random_pair_control"]["hidden_discovery_rate"] for r in per_seed],
        ),
        "hopfield_discovery_vs_shuffled": paired_comparison(
            [r["hopfield_need_gain_grounded"]["hidden_discovery_rate"] for r in per_seed],
            [r["shuffled_episodes_control"]["hidden_discovery_rate"] for r in per_seed],
        ),
        "hopfield_discovery_vs_no_replay": paired_comparison(
            [r["hopfield_need_gain_grounded"]["hidden_discovery_rate"] for r in per_seed],
            [r["no_replay_control"]["hidden_discovery_rate"] for r in per_seed],
        ),
        "hopfield_exception_vs_random_pair": paired_comparison(
            [r["hopfield_need_gain_grounded"]["exception_discovery_rate"] for r in per_seed],
            [r["uniform_random_pair_control"]["exception_discovery_rate"] for r in per_seed],
        ),
        "hopfield_f1_vs_echo_chamber": paired_comparison(
            [r["hopfield_need_gain_grounded"]["post_awake_hidden_f1"] for r in per_seed],
            [r["unchecked_self_reinforcing"]["post_awake_hidden_f1"] for r in per_seed],
        ),
        "echo_chamber_false_beliefs_vs_grounded": paired_comparison(
            [r["unchecked_self_reinforcing"]["false_belief_rate"] for r in per_seed],
            [r["hopfield_need_gain_grounded"]["false_belief_rate"] for r in per_seed],
        ),
    }
    comparisons = apply_holm_bonferroni(raw_comps)

    return {
        "experiment": "exp06_associative_replay_ideation",
        "seeds": seeds,
        "config": {
            "n_concepts": N_CONCEPTS,
            "emb_dim": EMB_DIM,
            "awake_query_budget": AWAKE_QUERY_BUDGET,
        },
        "summary": summary,
        "comparisons": comparisons,
        "per_seed": {str(s): r for s, r in zip(seeds, per_seed)},
    }
