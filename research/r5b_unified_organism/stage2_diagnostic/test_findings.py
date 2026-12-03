"""Appendix checks with deterministic CPU readouts and two published Oracle donors."""

import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import findings as f
from items import inventory


class FindingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f.limit_cpu()
        f.check_imports()
        cls.rows = [dict(r,predicted=r["truth"],miss_wall_ns=123_456) for r in inventory()]
        cls.primary = f.load(f.ROOT/"results/stage1/oracle_dual.json")
        cls.supp = f.load(f.ROOT/"supplement/results/cpu/20261203T063726197043Z/result.json")["arms"]["oracle_dual"]

    def test_readout_only_intervention(self):
        rows = [dict(r,predicted=0) if r["kind"]=="appraisal" else r for r in self.rows]
        data = f.donors(rows,self.supp,self.primary,blocks=2)
        for d in data:
            self.assertTrue(d["supplement_packet_match"])
            self.assertTrue(d["full"]["matches_capture"])
            self.assertFalse(d["appraisal"]["matches_capture"])
            self.assertEqual(d["full"]["max_probability_error"],0)
            self.assertGreater(d["appraisal"]["max_probability_error"],0)
            self.assertEqual(d["corrected"],1)
            self.assertTrue(d["corrected_opposed"])
        out = []
        f.donor_section(out,data)
        md = "\n".join(out)
        self.assertIn("符号差异 2/4",md)
        self.assertIn("两种读数不同 | 0 | 无",md)
        self.assertIn("固定供体纠正后方向",md)

    def test_failures_and_disagreement(self):
        altered = [dict(r,predicted=0) if r["kind"]=="social" and r["template"] in (5,7) else r
                   for r in self.rows]
        picked = dict(f.examples({"4b":self.rows,"2b":altered}))
        title = next(t for t in picked if "2b · 完整评价" in t)
        self.assertIn("模板 5",title)
        expect = min(r["text_sha256"] for r in altered if r["kind"]=="social" and r["split"]=="holdout"
                     and r["template"]==5)
        self.assertEqual(picked[title][0]["text_sha256"],expect)
        twin = next(t for t in picked if "模型分歧 · 完整评价" in t)
        self.assertIn("示例差 2 句",twin)
        self.assertEqual({r["truth"] for r in picked[twin]},{3,4})
        self.assertEqual(len({r["pair_id"] for r in picked[twin]}),1)
        self.assertEqual(len(picked),15)
        self.assertTrue(all(not vals for k,vals in picked.items() if "全部正确" in k or "逐句一致" in k))

    def test_appendix_renderer(self):
        metrics = {key:{"ci95_paired_blocks":[0,0],"mean_paired_delta":0,"corrected":1.}
                   for key in ("hidden_hvs","free_hvs","intact_flip_fraction")}
        stub = dict(wrong_primary_texts=0,scenarios={k:dict(n_repaired=0,metrics=metrics) for k in f.SCENARIOS})
        rows = {m:self.rows for m in f.g.MODELS}
        prim = {m:self.primary for m in f.g.MODELS}
        donated = f.donors(self.rows,self.supp,self.primary,blocks=1)
        out = []
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/"FINDINGS.md"
            f.classification(out,rows,dest,Path(tmp)/"capture")
        with patch.object(f,"donors",return_value=donated):
            f.outcomes(out,rows,prim,{"models":dict.fromkeys(f.g.MODELS,stub)},
                       {"arms":dict.fromkeys(f.g.MODELS,self.supp)})
        f.failure_section(out,rows)
        md = "\n".join(out)
        self.assertIn("384/384 (100.0%)",md)
        self.assertIn("付费后可见线索 · 有毒",md)
        self.assertIn("无变异",md)
        self.assertIn("8B、14B 未实测",md)
        f.check_imports()


if __name__=="__main__":
    unittest.main()
