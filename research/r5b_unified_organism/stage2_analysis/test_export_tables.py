"""Exercise Markdown output with CPU data only. No fixture report is published."""

import copy
import hashlib
import json
import re
import unittest

import export_tables as t
import stats as s


def fixtures():
    src = {a:s.load(s.STAGE1/(a+".json")) for a in s.CPU_ARMS}
    shared = s.load(s.ROOT/"supplement/results/cpu/20261203T063726197043Z/result.json")["arms"]
    data,arms,checks,raw = {},{},{},{}
    for name in t.ORDER:
        fixture = name if name in s.CPU_ARMS else dict(dual="bow_dual",stateless="static",
                                                      model_free="oracle_mf")[name.split("/")[1]]
        packet = src[fixture]
        data[name],arms[name],checks[name] = s.primary_arm(packet,packet["arm"])
        raw[name] = packet["blocks"]
    cs = [s.arm_contrast(data,l,r,k) for l,r in s.PAIRS for k in s.ENDPOINTS]
    cs.extend(s.arm_contrast(data,m+"/dual",m+"/dual",k,j) for m in s.MODELS for k,j in s.WITHIN)
    primary = dict(arms=arms,contrasts=s.holm(cs))
    audit = dict(checks=checks,analysis_plan_sha256=hashlib.sha256(json.dumps(s.plan(),sort_keys=True).encode()).hexdigest())
    data,arms,raw_supp = {},{},{}
    for name in t.SUP_ORDER:
        fixture = "bow_dual" if name in s.MODELS else name
        forms,arms[name] = s.supplement_arm(shared[fixture],s.indexed(src[fixture]["blocks"],24),
                                            "stateless" if fixture == "static" else "stateful")
        for f,r in forms.items():
            data[name+":"+f] = r
        raw_supp[name] = shared[fixture]["blocks"]
    cs = [s.arm_contrast(data,l+":appraisal",r+":appraisal",k) for l,r in s.SUP_PAIRS for k in s.SUP_ENDPOINTS]
    cs.extend(s.arm_contrast(data,a+":appraisal",a+":full",k) for a in t.SUP_ORDER for k in s.SUP_ENDPOINTS)
    return primary,audit,dict(arms=arms,contrasts=s.holm(cs)),raw,raw_supp


class TestTables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = fixtures()
        links = {n:"<"+n+".json>" for n in ("primary","supplement","audit","run","gpu_raw","cpu_raw")}
        cls.md = t.render(*cls.fx, links)

    def test_navigation_and_row_counts(self):
        urls = re.findall(r'\]\(#([a-zA-Z0-9_-]+)\)',self.md)
        ids = re.findall(r'<a id="([a-zA-Z0-9_-]+)"></a>',self.md)
        self.assertEqual(urls,ids)
        self.assertEqual(len(set(ids)),14)
        for key,*_ in t.DISPLAY:
            section = self.md.split(f'<a id="primary-{key}">')[1].split("<a id=")[0]
            self.assertEqual(len([l for l in section.splitlines() if l.startswith("| ")]),15)
        for key in s.SUP_ENDPOINTS:
            section = self.md.split(f'<a id="supp-{key}">')[1].split("<a id=")[0]
            self.assertEqual(len([l for l in section.splitlines() if l.startswith("| ")]),17)

    def test_direction_vs_bilateral_and_payment_counts(self):
        self.assertIn("| BoW 双系统 | 3/24 | 2/24 | 1/24 | 0/24 | 5/48 |",self.md)
        self.assertIn("| Oracle 双系统 | 6493/7616 (85.25%) |",self.md)
        self.assertIn("| 静态体 | 0/24 | 0/24 | 0/24 | 0/24 | 0/48 | 0/0 × 24 |",self.md)
        self.assertIn("| Oracle 双系统 | 24/24 | 24/24 | 0/24 | 0/24 | 48/48 | 15/15 × 24 |",self.md)
        self.assertIn("| 4B 双系统 − 2B 双系统 | 0.00 | 0.00 至 0.00 | 0/24 (0/0/24) | 1 | 1 |",self.md)
        self.assertIn("| Oracle 双系统 | 100.00% 至 100.00% | 100.00% 至 100.00% | 24/24 | 48/48 |",self.md)
        self.assertIn("| 静态体 | 0.00% 至 0.00% | 0.00% 至 0.00% | 无机会 | 无机会 |",self.md)

    def test_bad_donor_scalar_count(self):
        rows = copy.deepcopy(self.fx[3]["oracle_dual"])
        rows[0]["surgery"]["donor_slow_scalars"][0] -= 3
        with self.assertRaisesRegex(ValueError,"harmed donor scalar"):
            t.supply(rows)

    def test_exact_p_and_point_units(self):
        self.assertEqual(t.p_value(2/2**24),"1/8388608")
        self.assertEqual(t.p_value(1.),"1")
        c = dict(positive=24,negative=0,ties=0,n=24,delta=.125,ci95=[.125,.125],
                 p_sign=2/2**24,p_holm=227*2/2**24)
        row = t.effect_row("A − B",c)
        self.assertEqual(row[1:],("12.50","12.50 至 12.50","24/24 (24/0/0)","1/8388608","227/8388608"))


if __name__ == "__main__":
    unittest.main()
