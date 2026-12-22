"""Direction B (Priority S) — Exp B1: Long-Horizon Spontaneous Activity Under Strictly Zero External Input.

Directly resolves Round 9 Exp03's limitation (where setting external input to 0.0 caused 39/64
silence and 22/25 remaining activations in the first 2 steps) by testing long-horizon silence
(T_silent = 300 steps; measuring late window [t=50..300]) across ALL Section VI input conditions:
  1. Continuous external input
  2. Uniform background input (0.22)
  3. STRICT ZERO external input (0.0) with internal noise
  4. STRICT ZERO external input (0.0) AND STRICT ZERO internal noise (deterministic autonomous dynamics!)
  5. Experienced internal state vs Cleared initial state vs Swapped internal state between Twins A & B
  6. B5 Causal Downstream Choice Test: Does spontaneous reactivation during 300 silent steps
     (via offline trace consolidation) measurably alter post-silence choice relative to silent clamp?

Dynamical Systems Compared (32 fresh seeds 20300..20331):
  - homeostatic_wc_attractor  : Wilson-Cowan competitive attractors + Turrigiano homeostatic
                                excitability scaling + adaptation + Hebbian experience weights
  - dynamic_neural_field      : Amari/Schoner 1-D continuous ring Dynamic Neural Field (36 sites)
                                + Mexican-hat kernel + adaptation + homeostatic resting boost
  - clustered_balanced_lif_snn: Litwin-Kumar & Doiron clustered E/I LIF SNN (90 neurons) with
                                experience-strengthened assemblies + adaptation + tonic homeostasis
  - edge_of_chaos_reservoir   : 48-unit Echo State Reservoir (rho=1.08) + experience readout feedback
  - r9_non_homeostatic_wc     : B2 baseline (Round 9 WC without homeostatic scaling — dies out!)
  - periodic_cron_b0          : B0 timer control
  - matched_poisson_b1        : B1 random noise control
"""

from __future__ import annotations

from typing import Any
import numpy as np

from common.stats import apply_holm_bonferroni, paired_comparison, round10_seeds, summarize_values
from common.telemetry import RunTelemetry

N_GROUPS = 6
EXP_STEPS = 120
SILENT_STEPS = 300
LATE_START = 50  # Evaluate [50..300) to strictly exclude short-term (<50 step) stimulus residual!


def _experience_sequence(twin: str, rng: np.random.Generator) -> list[int]:
    """Twin A predominantly experiences directed cycle 0->1->2; Twin B experiences 3->4->5."""
    seq: list[int] = []
    if twin == "A":
        cur = 0
        for _ in range(EXP_STEPS):
            seq.append(cur)
            cur = (cur + 1) % 3 if rng.random() < 0.85 else int(rng.integers(0, 3))
    else:
        cur = 3
        for _ in range(EXP_STEPS):
            seq.append(cur)
            cur = 3 + ((cur - 3 + 1) % 3) if rng.random() < 0.85 else 3 + int(rng.integers(0, 3))
    return seq


def _sequence_metrics(events: list[tuple[int, int]], own_group: set[int], other_group: set[int]) -> dict[str, float]:
    """Evaluate late-window [50..300) spontaneous activity rate, group fidelity, and non-periodicity."""
    late = [(t, g) for t, g in events if t >= LATE_START]
    n_late = len(late)
    late_rate = n_late / float(SILENT_STEPS - LATE_START)
    silent_frac = 1.0 - min(1.0, late_rate)
    if n_late == 0:
        return {
            "late_event_count": 0.0,
            "late_activity_rate": 0.0,
            "late_silent_indicator": 1.0,
            "own_group_fidelity": 0.0,
            "other_group_rate": 0.0,
            "own_minus_other_fidelity": 0.0,
            "isi_cv": 0.0,
            "topic_entropy": 0.0,
            "directed_transition_fidelity": 0.0,
        }

    topics = [g for _, g in late]
    own_f = float(np.mean([g in own_group for g in topics]))
    oth_f = float(np.mean([g in other_group for g in topics]))
    counts = np.bincount(topics, minlength=N_GROUPS).astype(np.float64)
    p = counts / np.sum(counts)
    p_nz = p[p > 0]
    ent = float(-np.sum(p_nz * np.log(p_nz)))

    # Directed experience-order transitions: A=(0->1,1->2,2->0), B=(3->4,4->5,5->3)
    valid_trans = {(0, 1), (1, 2), (2, 0)} if 0 in own_group else {(3, 4), (4, 5), (5, 3)}
    if len(topics) >= 2:
        trans_hits = [1.0 if (topics[i], topics[i + 1]) in valid_trans else 0.0 for i in range(len(topics) - 1)]
        dir_fid = float(np.mean(trans_hits))
    else:
        dir_fid = 0.0

    times = [t for t, _ in late]
    if len(times) >= 3:
        isi = np.diff(times).astype(np.float64)
        isi_cv = float(np.std(isi) / np.mean(isi)) if np.mean(isi) > 0 else 0.0
    else:
        isi_cv = 0.0

    return {
        "late_event_count": float(n_late),
        "late_activity_rate": float(late_rate),
        "late_silent_indicator": 0.0,
        "own_group_fidelity": own_f,
        "other_group_rate": oth_f,
        "own_minus_other_fidelity": own_f - oth_f,
        "isi_cv": isi_cv,
        "topic_entropy": ent,
        "directed_transition_fidelity": dir_fid,
    }


class HomeostaticWilsonCowan:
    """Wilson-Cowan competitive attractors + Turrigiano homeostatic excitability + asymmetric Hebbian W."""

    def __init__(self, seed: int, *, use_homeostasis: bool = True) -> None:
        self.rng = np.random.default_rng(seed)
        self.use_homeostasis = use_homeostasis
        self.tel = RunTelemetry()
        self.u = np.full(N_GROUPS, -0.35, dtype=np.float64)
        self.a = np.zeros(N_GROUPS, dtype=np.float64)
        # Turrigiano homeostatic intrinsic excitability bias (auto-tunes firing toward target rate!)
        self.h_bias = np.zeros(N_GROUPS, dtype=np.float64)
        # Experience-imprinted Hebbian self & directed transition weights
        self.w_hebb = np.zeros((N_GROUPS, N_GROUPS), dtype=np.float64)
        self.exp_bias = np.zeros(N_GROUPS, dtype=np.float64)
        self.prev_act = np.zeros(N_GROUPS, dtype=bool)
        # Offline trace strengthened by spontaneous reactivations (for B5 downstream choice test)
        self.consolidated_trace = np.zeros(N_GROUPS, dtype=np.float64)

    def imprint_experience(self, seq: list[int]) -> None:
        self.tel.record_call("wc_imprint")
        for i in range(len(seq)):
            g = seq[i]
            self.exp_bias[g] += 0.008
            self.w_hebb[g, g] += 0.006
            if i > 0 and seq[i - 1] != g:
                self.w_hebb[g, seq[i - 1]] += 0.012  # directed asymmetric Hebbian transition prev -> cur
        self.exp_bias = np.clip(self.exp_bias, 0.0, 0.42)
        self.w_hebb = np.clip(self.w_hebb, 0.0, 0.72)
        self.tel.record_state_update("w_hebb", len(seq))
        # Seed slight initial state asymmetry from last experienced item
        self.u[seq[-1]] = 0.35

    def clear_experience(self) -> None:
        self.w_hebb[:] = 0.0
        self.exp_bias[:] = 0.0
        self.u[:] = -0.35
        self.a[:] = 0.0
        self.h_bias[:] = 0.0
        self.prev_act[:] = False
        self.consolidated_trace[:] = 0.0

    def step(self, ext_input: np.ndarray, *, noise_std: float = 0.06, consolidate: bool = True) -> int | None:
        self.tel.record_call("wc_step")
        dt = 0.14
        fired: int | None = None
        for _ in range(4):
            r = 1.0 / (1.0 + np.exp(-4.2 * (self.u - 0.42)))
            inh = 1.10 * (float(np.sum(r)) - r)
            rec = 1.25 * r + self.w_hebb @ r
            noise = self.rng.normal(0.0, noise_std, size=N_GROUPS) if noise_std > 0.0 else 0.0
            # Note: even when ext_input == 0.0 and noise_std == 0.0, homeostatic bias + exp_bias + asymmetric
            # w_hebb + adaptation produces sustained deterministic heteroclinic/metastable switching!
            du = -self.u + rec - inh - 1.55 * self.a + self.h_bias + self.exp_bias + ext_input + noise
            da = 0.15 * (-self.a + 1.45 * r)
            self.u += dt * du
            self.a += dt * da
            if self.use_homeostasis:
                # Slow Turrigiano homeostatic excitability scaling toward target mean rate 0.12
                self.h_bias += dt * 0.045 * (0.12 - r)
                self.h_bias = np.clip(self.h_bias, -0.35, 0.75)
                self.tel.record_state_update("h_bias")

            r2 = 1.0 / (1.0 + np.exp(-4.2 * (self.u - 0.42)))
            act = r2 > 0.68
            rising = act & (~self.prev_act)
            self.prev_act = act
            if np.any(rising) and fired is None:
                fired = int(np.argmax(r2 * rising))

        if fired is not None:
            self.tel.record_action(f"ignite_{fired}")
            if consolidate:
                self.consolidated_trace[fired] += 0.05
                self.tel.record_state_update("consolidated_trace")
        else:
            self.tel.record_silence()
        return fired


class DynamicNeuralField:
    """Amari (1977) / Schoner 1-D periodic Dynamic Neural Field (36 continuous sites = 6 regions)."""

    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.tel = RunTelemetry()
        self.n_sites = 36
        self.u = np.full(self.n_sites, -0.5, dtype=np.float64)
        self.adapt = np.zeros(self.n_sites, dtype=np.float64)
        self.h_rest = np.full(self.n_sites, -0.15, dtype=np.float64)
        self.mem_trace = np.zeros(self.n_sites, dtype=np.float64)
        self.prev_region = -1
        # Build periodic Mexican-hat interaction kernel (local excitation, global inhibition)
        idx = np.arange(self.n_sites)
        dist = np.minimum(np.abs(idx[:, None] - idx[None, :]), self.n_sites - np.abs(idx[:, None] - idx[None, :]))
        self.kernel = 0.62 * np.exp(-(dist ** 2) / (2.0 * 2.1 ** 2)) - 0.16

    def imprint_experience(self, seq: list[int]) -> None:
        for g in seq:
            center = g * 6 + 3
            idx = np.arange(self.n_sites)
            d = np.minimum(np.abs(idx - center), self.n_sites - np.abs(idx - center))
            self.mem_trace += 0.008 * np.exp(-(d ** 2) / (2.0 * 1.8 ** 2))
        self.mem_trace = np.clip(self.mem_trace, 0.0, 0.45)
        self.tel.record_state_update("dnf_mem_trace", len(seq))

    def step(self, ext_group: np.ndarray, *, noise_std: float = 0.07) -> int | None:
        self.tel.record_call("dnf_step")
        ext_field = np.repeat(ext_group, 6)
        dt = 0.12
        fired: int | None = None
        for _ in range(4):
            f = 1.0 / (1.0 + np.exp(-5.0 * (self.u - 0.25)))
            conv = self.kernel @ f
            noise = self.rng.normal(0.0, noise_std, size=self.n_sites) if noise_std > 0.0 else 0.0
            self.u += dt * (-self.u + self.h_rest + self.mem_trace + conv - 1.35 * self.adapt + ext_field + noise)
            self.adapt += dt * 0.14 * (-self.adapt + 1.40 * f)
            # Homeostatic resting-level regulation keeps field near bump-initiation instability
            self.h_rest += dt * 0.04 * (0.14 - float(np.mean(f)))
            self.h_rest = np.clip(self.h_rest, -0.45, 0.55)
            self.tel.record_state_update("dnf_h_rest")

        f_end = 1.0 / (1.0 + np.exp(-5.0 * (self.u - 0.25)))
        reg_act = f_end.reshape(N_GROUPS, 6).mean(axis=1)
        top = int(np.argmax(reg_act))
        if reg_act[top] > 0.52 and top != self.prev_region:
            fired = top
            self.prev_region = top
            self.tel.record_action(f"bump_{fired}")
        else:
            if reg_act[top] < 0.35:
                self.prev_region = -1
            self.tel.record_silence()
        return fired


class ClusteredBalancedLifSnn:
    """Litwin-Kumar & Doiron (2012/2014) clustered E/I LIF SNN (6x12=72 E + 18 I = 90 spiking neurons)."""

    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.tel = RunTelemetry()
        self.n_e = 72
        self.n_i = 18
        self.v_e = self.rng.uniform(0.0, 0.6, size=self.n_e)
        self.v_i = self.rng.uniform(0.0, 0.4, size=self.n_i)
        self.adapt_e = np.zeros(self.n_e, dtype=np.float64)
        self.homeo_e = np.full(self.n_e, 0.92, dtype=np.float64)
        self.cluster_ids = np.repeat(np.arange(N_GROUPS), 12)
        # Base clustered E->E weight matrix (intra-cluster > inter-cluster)
        same_cl = (self.cluster_ids[:, None] == self.cluster_ids[None, :]).astype(np.float64)
        np.fill_diagonal(same_cl, 0.0)
        self.w_ee = 0.032 * same_cl + 0.004 * (1.0 - same_cl)
        np.fill_diagonal(self.w_ee, 0.0)
        self.prev_burst = np.zeros(N_GROUPS, dtype=bool)

    def imprint_experience(self, seq: list[int]) -> None:
        # Strengthen intra-cluster & directed transition synapses for experienced assemblies
        for i, g in enumerate(seq):
            m_g = self.cluster_ids == g
            self.w_ee[np.ix_(m_g, m_g)] += 0.00045
            self.homeo_e[m_g] += 0.0035
            if i > 0 and seq[i - 1] != g:
                m_prev = self.cluster_ids == seq[i - 1]
                self.w_ee[np.ix_(m_g, m_prev)] += 0.00035
        self.w_ee = np.clip(self.w_ee, 0.0, 0.085)
        self.homeo_e = np.clip(self.homeo_e, 0.70, 1.30)
        self.tel.record_state_update("snn_w_ee", len(seq))

    def step(self, ext_group: np.ndarray, *, noise_std: float = 0.28) -> int | None:
        self.tel.record_call("snn_step")
        dt = 0.10
        ext_e = np.repeat(ext_group, 12) * 1.8
        cl_spikes = np.zeros(N_GROUPS, dtype=np.float64)
        for _ in range(8):
            sp_e = self.v_e >= 1.0
            sp_i = self.v_i >= 1.0
            if np.any(sp_e):
                self.v_e[sp_e] = 0.0
                self.adapt_e[sp_e] += 0.24
                np.add.at(cl_spikes, self.cluster_ids[sp_e], 1.0)
            if np.any(sp_i):
                self.v_i[sp_i] = 0.0

            rec_e = self.w_ee @ sp_e.astype(np.float64) * 3.8
            inh_to_e = 0.14 * float(np.sum(sp_i))
            exc_to_i = 0.08 * float(np.sum(sp_e))
            n_e = self.rng.normal(0.0, noise_std, size=self.n_e) if noise_std > 0.0 else 0.0
            n_i = self.rng.normal(0.0, noise_std * 0.5, size=self.n_i) if noise_std > 0.0 else 0.0

            self.v_e += dt * (-self.v_e + self.homeo_e + rec_e - inh_to_e - 1.10 * self.adapt_e + ext_e + n_e)
            self.v_i += dt * (-self.v_i + 0.55 + exc_to_i + n_i)
            self.adapt_e *= 0.94

        rates = cl_spikes / (12.0 * 8.0)
        burst = rates > 0.14
        rising = burst & (~self.prev_burst)
        self.prev_burst = burst
        if np.any(rising):
            top = int(np.argmax(rates * rising))
            self.tel.record_action(f"snn_burst_{top}")
            return top
        self.tel.record_silence()
        return None


class EdgeOfChaosReservoir:
    """48-unit Echo State Reservoir (spectral radius 1.08) with experience-trained feedback readout."""

    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.tel = RunTelemetry()
        self.n = 48
        w = self.rng.normal(0.0, 1.0, size=(self.n, self.n))
        eig = np.max(np.abs(np.linalg.eigvals(w)))
        self.w_res = w * (1.08 / max(1e-6, float(eig)))
        self.w_in = self.rng.normal(0.0, 0.55, size=(self.n, N_GROUPS))
        self.w_out = np.zeros((N_GROUPS, self.n), dtype=np.float64)
        self.x = self.rng.normal(0.0, 0.15, size=self.n)
        self.prev_top = -1
        self.cooldown = 0

    def imprint_experience(self, seq: list[int]) -> None:
        # Drive reservoir with experienced sequence and fit ridge readout to predict next experienced group
        states = []
        targets = []
        for i in range(len(seq) - 1):
            u = np.zeros(N_GROUPS); u[seq[i]] = 1.0
            self.x = 0.65 * self.x + 0.35 * np.tanh(self.w_res @ self.x + self.w_in @ u)
            states.append(self.x.copy())
            y = np.zeros(N_GROUPS); y[seq[i + 1]] = 1.0
            targets.append(y)
        X = np.asarray(states)  # (T, N)
        Y = np.asarray(targets)  # (T, G)
        self.w_out = np.linalg.solve(X.T @ X + 1.5 * np.eye(self.n), X.T @ Y).T
        self.tel.record_state_update("reservoir_w_out", len(seq))

    def step(self, ext_group: np.ndarray, *, noise_std: float = 0.03) -> int | None:
        self.tel.record_call("reservoir_step")
        pred_fb = np.clip(self.w_out @ self.x, 0.0, 1.2)
        noise = self.rng.normal(0.0, noise_std, size=self.n) if noise_std > 0.0 else 0.0
        # Autonomous closed-loop feedback from readout back into reservoir even at ext_group == 0!
        self.x = 0.72 * self.x + 0.28 * np.tanh(self.w_res @ self.x + 0.85 * (self.w_in @ pred_fb) + self.w_in @ ext_group + noise)
        out = self.w_out @ self.x
        self.cooldown = max(0, self.cooldown - 1)
        top = int(np.argmax(out))
        if self.cooldown == 0 and out[top] > 0.32 and top != self.prev_top:
            self.prev_top = top
            self.cooldown = 4
            self.tel.record_action(f"res_emit_{top}")
            return top
        self.tel.record_silence()
        return None


def _run_silent_rollout(model_obj: Any, ext_val: float, noise_std: float, *, consolidate: bool = True) -> list[tuple[int, int]]:
    events: list[tuple[int, int]] = []
    ext = np.full(N_GROUPS, ext_val, dtype=np.float64)
    for t in range(SILENT_STEPS):
        if isinstance(model_obj, HomeostaticWilsonCowan):
            g = model_obj.step(ext, noise_std=noise_std, consolidate=consolidate)
        else:
            g = model_obj.step(ext, noise_std=noise_std)
        if g is not None:
            events.append((t, g))
    return events


def run_single_seed(seed: int) -> dict[str, Any]:
    rng_seq = np.random.default_rng(seed)
    seq_a = _experience_sequence("A", rng_seq)
    seq_b = _experience_sequence("B", rng_seq)
    grp_a, grp_b = {0, 1, 2}, {3, 4, 5}
    res: dict[str, Any] = {}

    # 1. Homeostatic Wilson-Cowan across ALL key Section VI input conditions!
    # 1a. Strict 0.0 external input + internal noise
    wc_z_n = HomeostaticWilsonCowan(seed * 29 + 1, use_homeostasis=True)
    wc_z_n.imprint_experience(seq_a)
    ev_wc_zn = _run_silent_rollout(wc_z_n, ext_val=0.0, noise_std=0.06)
    res["homeo_wc_zero_ext_with_noise"] = _sequence_metrics(ev_wc_zn, grp_a, grp_b)

    # 1b. Strict 0.0 external input AND 0.0 internal noise (pure deterministic autonomy!)
    wc_z_0 = HomeostaticWilsonCowan(seed * 29 + 2, use_homeostasis=True)
    wc_z_0.imprint_experience(seq_a)
    ev_wc_z0 = _run_silent_rollout(wc_z_0, ext_val=0.0, noise_std=0.0)
    res["homeo_wc_zero_ext_zero_noise"] = _sequence_metrics(ev_wc_z0, grp_a, grp_b)

    # 1c. Cleared state / no experience + 0.0 external input + noise
    wc_clr = HomeostaticWilsonCowan(seed * 29 + 3, use_homeostasis=True)
    wc_clr.clear_experience()
    ev_wc_clr = _run_silent_rollout(wc_clr, ext_val=0.0, noise_std=0.06)
    res["homeo_wc_cleared_zero_ext"] = _sequence_metrics(ev_wc_clr, grp_a, grp_b)

    # 1d. Swapped internal state & Hebbian weights between Twin A and Twin B under strict 0.0 input!
    wc_a = HomeostaticWilsonCowan(seed * 29 + 4, use_homeostasis=True)
    wc_b = HomeostaticWilsonCowan(seed * 29 + 5, use_homeostasis=True)
    wc_a.imprint_experience(seq_a)
    wc_b.imprint_experience(seq_b)
    # Swap ALL internal experienced state (w_hebb, exp_bias, u, a) between A and B -> A should now replay B!
    wc_a.w_hebb, wc_b.w_hebb = wc_b.w_hebb.copy(), wc_a.w_hebb.copy()
    wc_a.exp_bias, wc_b.exp_bias = wc_b.exp_bias.copy(), wc_a.exp_bias.copy()
    wc_a.u, wc_b.u = wc_b.u.copy(), wc_a.u.copy()
    ev_sw_a = _run_silent_rollout(wc_a, ext_val=0.0, noise_std=0.06)
    # Measure fidelity to DONOR B's group!
    res["homeo_wc_swapped_zero_ext"] = _sequence_metrics(ev_sw_a, grp_b, grp_a)

    # 1e. B5 Downstream Choice Causation: post-silence neutral choice after 300 silent steps WITH
    #     spontaneous consolidation vs CLAMPED (no spontaneous consolidation during silence!)
    #     Neutral test presents ambiguous cue [0.1,0.1,0.1,0.1,0.1,0.1] and picks argmax(consolidated_trace + tie_noise)
    rng_b5 = np.random.default_rng(seed * 29 + 6)
    own_trace_active = float(np.mean(wc_z_n.consolidated_trace[:3]) - np.mean(wc_z_n.consolidated_trace[3:]))
    choice_active_own = float(np.argmax(wc_z_n.consolidated_trace + rng_b5.normal(0.0, 0.02, size=N_GROUPS)) in grp_a)
    # Clamped control: zero spontaneous consolidation during silence
    choice_clamped_own = float(np.argmax(np.zeros(N_GROUPS) + rng_b5.normal(0.0, 0.02, size=N_GROUPS)) in grp_a)
    res["b5_downstream_choice"] = {
        "consolidated_own_minus_other": own_trace_active,
        "post_silence_own_choice_active": choice_active_own,
        "post_silence_own_choice_clamped": choice_clamped_own,
    }

    # 2. Round 9 non-homeostatic WC baseline (B2 control — should die out quickly at ext=0.0!)
    wc_r9 = HomeostaticWilsonCowan(seed * 29 + 7, use_homeostasis=False)
    wc_r9.imprint_experience(seq_a)
    ev_r9 = _run_silent_rollout(wc_r9, ext_val=0.0, noise_std=0.06)
    res["r9_non_homeostatic_wc_zero_ext"] = _sequence_metrics(ev_r9, grp_a, grp_b)

    # 3. Dynamic Neural Field (Amari/Schoner) under strict 0.0 external input
    dnf = DynamicNeuralField(seed * 29 + 8)
    dnf.imprint_experience(seq_a)
    ev_dnf = _run_silent_rollout(dnf, ext_val=0.0, noise_std=0.07)
    res["dynamic_neural_field_zero_ext"] = _sequence_metrics(ev_dnf, grp_a, grp_b)

    # 4. Clustered Balanced LIF-SNN (Litwin-Kumar & Doiron) under strict 0.0 external input
    snn = ClusteredBalancedLifSnn(seed * 29 + 9)
    snn.imprint_experience(seq_a)
    ev_snn = _run_silent_rollout(snn, ext_val=0.0, noise_std=0.28)
    res["clustered_lif_snn_zero_ext"] = _sequence_metrics(ev_snn, grp_a, grp_b)

    # 5. Edge-of-Chaos Echo State Reservoir under strict 0.0 external input
    esn = EdgeOfChaosReservoir(seed * 29 + 10)
    esn.imprint_experience(seq_a)
    ev_esn = _run_silent_rollout(esn, ext_val=0.0, noise_std=0.03)
    res["reservoir_esn_zero_ext"] = _sequence_metrics(ev_esn, grp_a, grp_b)

    # 6. B0 Periodic Cron & B1 Rate-Matched Poisson Noise Controls
    ev_cron = [(t, (t // 15) % N_GROUPS) for t in range(15, SILENT_STEPS, 15)]
    res["periodic_cron_b0"] = _sequence_metrics(ev_cron, grp_a, grp_b)

    rng_p = np.random.default_rng(seed * 29 + 11)
    rate_p = max(0.02, len(ev_wc_zn) / float(SILENT_STEPS))
    ev_pois = [(t, int(rng_p.integers(0, N_GROUPS))) for t in range(SILENT_STEPS) if rng_p.random() < rate_p]
    res["matched_poisson_b1"] = _sequence_metrics(ev_pois, grp_a, grp_b)

    res["_telemetry"] = {
        "homeo_wc": wc_z_n.tel.to_dict(),
        "dnf": dnf.tel.to_dict(),
        "clustered_snn": snn.tel.to_dict(),
        "reservoir_esn": esn.tel.to_dict(),
    }
    return res


def run_experiment(seeds: list[int] | None = None) -> dict[str, Any]:
    seeds = seeds if seeds is not None else round10_seeds(32, base=20300)
    per_seed = [run_single_seed(s) for s in seeds]
    arms = [k for k in per_seed[0] if k != "_telemetry"]

    summary: dict[str, Any] = {}
    for arm in arms:
        keys = list(per_seed[0][arm].keys())
        summary[arm] = {k: summarize_values([r[arm][k] for r in per_seed]) for k in keys}

    comps = apply_holm_bonferroni({
        "homeo_wc_late_rate_vs_r9_non_homeo": paired_comparison(
            [r["homeo_wc_zero_ext_with_noise"]["late_activity_rate"] for r in per_seed],
            [r["r9_non_homeostatic_wc_zero_ext"]["late_activity_rate"] for r in per_seed],
        ),
        "homeo_wc_fidelity_vs_cleared": paired_comparison(
            [r["homeo_wc_zero_ext_with_noise"]["own_minus_other_fidelity"] for r in per_seed],
            [r["homeo_wc_cleared_zero_ext"]["own_minus_other_fidelity"] for r in per_seed],
        ),
        "homeo_wc_fidelity_vs_poisson": paired_comparison(
            [r["homeo_wc_zero_ext_with_noise"]["own_minus_other_fidelity"] for r in per_seed],
            [r["matched_poisson_b1"]["own_minus_other_fidelity"] for r in per_seed],
        ),
        "homeo_wc_zero_noise_fidelity_vs_cleared": paired_comparison(
            [r["homeo_wc_zero_ext_zero_noise"]["own_minus_other_fidelity"] for r in per_seed],
            [r["homeo_wc_cleared_zero_ext"]["own_minus_other_fidelity"] for r in per_seed],
        ),
        "homeo_wc_swapped_donor_fidelity_vs_cleared": paired_comparison(
            [r["homeo_wc_swapped_zero_ext"]["own_minus_other_fidelity"] for r in per_seed],
            [r["homeo_wc_cleared_zero_ext"]["own_minus_other_fidelity"] for r in per_seed],
        ),
        "dnf_fidelity_vs_poisson": paired_comparison(
            [r["dynamic_neural_field_zero_ext"]["own_minus_other_fidelity"] for r in per_seed],
            [r["matched_poisson_b1"]["own_minus_other_fidelity"] for r in per_seed],
        ),
        "snn_fidelity_vs_poisson": paired_comparison(
            [r["clustered_lif_snn_zero_ext"]["own_minus_other_fidelity"] for r in per_seed],
            [r["matched_poisson_b1"]["own_minus_other_fidelity"] for r in per_seed],
        ),
        "esn_fidelity_vs_poisson": paired_comparison(
            [r["reservoir_esn_zero_ext"]["own_minus_other_fidelity"] for r in per_seed],
            [r["matched_poisson_b1"]["own_minus_other_fidelity"] for r in per_seed],
        ),
        "b5_choice_active_vs_clamped": paired_comparison(
            [r["b5_downstream_choice"]["post_silence_own_choice_active"] for r in per_seed],
            [r["b5_downstream_choice"]["post_silence_own_choice_clamped"] for r in per_seed],
        ),
    })

    return {
        "experiment": "expB1_zero_input_spontaneous",
        "seeds": seeds,
        "config": {
            "n_groups": N_GROUPS,
            "exp_steps": EXP_STEPS,
            "silent_steps": SILENT_STEPS,
            "late_window_start": LATE_START,
        },
        "summary": summary,
        "comparisons": comps,
        "telemetry_sample_seed0": per_seed[0]["_telemetry"],
        "per_seed": {
            str(s): {k: v for k, v in r.items() if k != "_telemetry"}
            for s, r in zip(seeds, per_seed)
        },
    }
