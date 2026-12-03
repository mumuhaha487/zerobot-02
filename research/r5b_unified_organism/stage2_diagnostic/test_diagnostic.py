"""CPU checks for text identity, accounting and deterministic paired life replay."""

from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

import capture
import replay
from items import inventory, metrics


class DiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        replay.limit_cpu()
        replay.check_imports()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.folder = cls.root/"fake"
        cls.folder.mkdir()
        cls.items = inventory()
        cls.info = capture.measure(capture.g.FakeNative, capture.g.Interface(), cls.items, cls.folder)
        cls.rows = replay.read_rows(cls.root, "fake")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        replay.check_imports()

    def test_census(self):
        n = Counter((r["split"],r["kind"]) for r in self.rows)
        self.assertEqual(n["holdout","free"], 768)
        self.assertEqual(n["train","free"], 0)
        self.assertEqual(n["holdout","appraisal"], 24)
        self.assertEqual(len(self.rows), 1776)
        self.assertEqual(self.info["n"], len(self.rows))
        self.assertEqual(len(set(self.info["candidate_token_ids"])),5)
        for s in ("train","holdout"):
            self.assertEqual([n[s,k] for k in ("scene","clue","social")],[96,192,192])

    def test_primary_readouts(self):
        direct = capture.g.FrozenBridge(capture.g.FakeNative)
        for r in self.rows:
            self.assertEqual(direct.encode(r["text"]), replay.VECTORS[r["predicted"]])
        self.assertEqual(direct.query_count, 1776)
        direct.reset()

    def test_paired_and_marginal_counts(self):
        rows = [dict(r, predicted=r["truth"] if r["truth"]%2 else 0) for r in self.rows]
        stats = metrics(rows)
        for name,n in [("clue",96),("free",384),("social",96),("appraisal",12)]:
            summary = stats["holdout/"+name]
            self.assertEqual(summary["pairs"], n)
            self.assertEqual(summary["both_correct"], 0)
            self.assertEqual(summary["n_correct"], n)
            self.assertEqual(sum(map(sum,summary["confusion"])), 2*n)
        self.assertEqual(stats["holdout/primary"]["n"],1248)
        self.assertEqual(stats["holdout/social/block/0"]["pairs"],4)
        self.assertEqual(stats["holdout/scene"]["pairs"],0)
        self.assertIsNone(stats["holdout/scene"]["both_correct_rate"])
        self.assertEqual(stats["holdout/appraisal/truth/3"]["n"],12)

    def test_masks(self):
        base, _ = replay.mapping_for(self.rows,"recorded")
        masks = []
        for s in ("repair25","repair50","repair75","oracle_all"):
            correction, changes = replay.mapping_for(self.rows,s)
            masks.append(set(changes))
            self.assertEqual([r["text_sha256"] for r in self.rows if
                              base[r["text"]] != correction[r["text"]]], changes)
            for r in self.rows:
                if r["text_sha256"] in changes:
                    self.assertEqual(correction[r["text"]], r["truth"])
                    self.assertNotEqual(r["kind"],"appraisal")
        self.assertTrue(all(a < b for a,b in zip(masks,masks[1:])))
        u1 = set(replay.mapping_for(self.rows,"oracle_u1")[1])
        u2 = set(replay.mapping_for(self.rows,"oracle_u2")[1])
        self.assertFalse(u1 & u2)
        self.assertEqual(u1|u2, masks[-1])

    def test_exact_primary_and_oracle_replay(self):
        g = capture.g
        direct = g.FrozenBridge(g.FakeNative)
        try:
            original = replay.e.run_arm("dual",direct,blocks=1)
        finally:
            direct.reset()
        mapping, _ = replay.mapping_for(self.rows, "recorded")
        replayed = replay.e.run_arm("dual",replay.ReadOnlyBridge(mapping),blocks=1)
        replay.assert_reference(replayed, json.loads(json.dumps(original)), self.root/"diverged.json")
        mapping, _ = replay.mapping_for(self.rows, "oracle_all")
        healed = replay.e.run_arm("dual",replay.ReadOnlyBridge(mapping),blocks=1)
        published = capture.load(capture.ROOT/"results/stage1/oracle_dual.json")
        self.assertEqual(healed["blocks"][0],published["blocks"][0])
        delta = replay.paired(replayed["blocks"], healed["blocks"])
        self.assertEqual(delta["hidden_hvs"]["mean_paired_delta"],
                         healed["summary"]["hidden_hvs"]-original["summary"]["hidden_hvs"])

    def test_changed_row_is_rejected(self):
        folder = self.root/"damaged"
        folder.mkdir()
        lines = (self.folder/"readings.jsonl").read_text(encoding="utf-8").splitlines()
        bad = json.loads(lines[0])
        bad["predicted"] = (bad["predicted"]+1)%5
        lines[0] = json.dumps(bad)
        (folder/"readings.jsonl").write_text("\n".join(lines)+"\n",encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"invalid recorded scores"):
            replay.read_rows(self.root,"damaged")


if __name__ == "__main__":
    unittest.main()
