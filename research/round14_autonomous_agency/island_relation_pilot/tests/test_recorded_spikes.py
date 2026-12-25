"""Cross-check the recorded binary traces without loading a language model."""
from collections import Counter
import json
from pathlib import Path
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / "evidence_r3"


def first_burst(bits, *, exclude_onset=False):
    """Return (start, spike pattern); optionally require and retain only the tail."""
    active = bits.any(axis=1)
    starts = np.flatnonzero(active[1:] & active[:-1]) + 1 if exclude_onset else np.flatnonzero(active)
    if not starts.size:
        return None
    begin = int(starts[0])
    end = begin + 1
    while end < len(active) and active[end]:
        end += 1
    return begin, bits[begin:end].tobytes()


class RecordedSpikes(unittest.TestCase):
    def test_against_packed_activity(self):
        summary = json.loads((ROOT / "r3_summary.json").read_text(encoding="utf8"))
        shape = tuple(summary["bit_array_shape_per_key"])
        self.assertEqual(shape, (64, 256, 64))
        with np.load(ROOT / "spike_bit_arrays.npz", allow_pickle=False) as archive:
            traces = {name: np.unpackbits(archive[name]).reshape(shape) for name in archive.files}
        self.assertEqual(len(traces), 96)
        seen = set()
        with (ROOT / "r3_per_stream_rows.jsonl").open(encoding="utf8") as records:
            for line in records:
                r = json.loads(line)
                name = f"e{r['env_id']}__{r['variant']}__{r['branch']}"
                idx = r["stream_idx"]
                self.assertIn(idx, range(64))
                self.assertNotIn((name, idx), seen)
                seen.add((name, idx))
                self.assertEqual(r["noise_seed"], 130000 + idx)
                seq = traces[name][idx]
                active = seq.any(axis=1)
                first = int(active.argmax()) + 1 if active.any() else None
                self.assertEqual(first, r["first_step"])
                self.assertEqual(int(seq.sum()), r["total_spikes"])
                self.assertEqual(int((active[:-1] | active[1:]).sum()), r["active_lag1_pairs"])
        self.assertEqual(len(seen), 96 * 64)

        for variant in ("raw_v2_stdp", "sorn_homeostatic_stdp"):
            counts = Counter()
            for env in range(8):
                prefix = f"e{env}__{variant}__"
                own = traces[prefix + "keep_ord_W_ord_theta"]
                other = traces[prefix + "swap_rev_W_ord_theta"]
                threshold = traces[prefix + "keep_ord_W_rev_theta"]
                for a, b, c in zip(own, other, threshold):
                    counts["w"] += int(not np.array_equal(a, b))
                    counts["theta"] += int(not np.array_equal(a, c))
                    counts["first"] += first_burst(a) != first_burst(b)
                    aa = first_burst(a, exclude_onset=True)
                    bb = first_burst(b, exclude_onset=True)
                    counts["extended"] += aa != bb
                    counts["available"] += aa is not None
            self.assertEqual(counts["first"], 0)
            actual = tuple(counts[k] for k in ("w", "theta", "extended", "available"))
            expected = (0, 0, 0, 8) if variant == "raw_v2_stdp" else (49, 261, 8, 504)
            self.assertEqual(actual, expected)
