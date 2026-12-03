"""CPU fixture, arithmetic, family and data-integrity checks."""

import copy
import hashlib
import json
import unittest
from unittest.mock import patch

import stats as s


class TestInference(unittest.TestCase):
    def test_sign_exact_and_ties(self):
        x = dict(enumerate([1., -2., 1., 1., 0., 3e-14]))
        t = s.paired(x, dict.fromkeys(reversed(x), 0))
        self.assertEqual((t["positive"], t["negative"], t["ties"]), (3,1,2))
        self.assertEqual(t["p_sign"], 10/16)
        l = dict.fromkeys(range(24), 1)
        r = dict.fromkeys(range(24), 0)
        self.assertEqual(s.paired(l,r)["p_sign"], 2/2**24)
        self.assertEqual(s.paired(l,r)["ci95"], [1,1])
        self.assertEqual(s.paired(l,l)["p_sign"], 1)
        with self.assertRaises(ValueError):
            s.paired({0:1,1:2}, {1:0,2:0})

    def test_paired_bootstrap(self):
        left = {i:i for i in range(24)}
        right = {i:i-5 for i in reversed(range(24))}
        self.assertEqual(s.paired(left,right)["ci95"], [5,5])
        d = [1,2,3,4]
        t = s.paired(dict(enumerate(d)),dict.fromkeys(range(4),0))
        self.assertEqual(t["delta"], 2.5)
        self.assertEqual(t["ci95"], [1.5,3.5])

    def test_holm_monotone(self):
        rows = s.holm([dict(p_sign=x) for x in (.04, .01, .03, 1, .01)])
        self.assertEqual([r["p_holm"] for r in rows], [.09,.05,.09,1,.05])
        self.assertEqual([r["significant_05"] for r in rows], [False,True,False,False,True])

    def test_families(self):
        p = s.plan()
        self.assertEqual((p["primary_tests"],p["supplement_tests"]), (227,45))
        self.assertEqual(hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest(),
                         "8dc87f47c95e3b3440993ac571d281bed5e63e7d00012814daca6dd5ea4001bf")


class TestInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = next((s.ROOT/"results/stage2_cpu_smoke").glob("*/2b/dual/arm_result.json"))
        cls.cpu = s.load(s.STAGE1/"bow_dual.json")
        cls.sup = s.load(s.ROOT/"supplement/results/cpu/20261203T063726197043Z/result.json")["arms"]["bow_dual"]

    def test_smoke_structure_and_formal_rejection(self):
        run = self.fixture.parents[2]
        for arm in s.GPU_ARMS:
            with self.subTest(arm=arm):
                _,_,audit = s.primary_arm(s.load(run/arm/"arm_result.json"), arm.split("/")[1], n=1)
                self.assertEqual(audit["summary_fields"], 24)
        with self.assertRaisesRegex(ValueError,"24-block"):
            s.primary_analysis(run)

    def test_smoke_corruption(self):
        original = s.load(self.fixture)
        for keys in (("u1_hidden","ticks"), ("u1_free","probe_debits"), ("u1_hidden","hvs"),
                     ("cold_checkpoints","B","wake_rng_seed"), ("surgery","intact_flip_fraction")):
            data = copy.deepcopy(original)
            node = data["blocks"][0]
            for k in keys[:-1]:
                node = node[k]
            node[keys[-1]] += 1
            with self.subTest(field=keys), self.assertRaises(ValueError):
                s.primary_arm(data,"dual",1)
        original["summary"]["free_probe"] += .1
        with self.assertRaisesRegex(ValueError,"official summary"):
            s.primary_arm(original,"dual",1)

    def test_stage1_block_recomputation(self):
        _,res,audit = s.primary_arm(self.cpu,"dual")
        self.assertEqual(audit["distinct_wake_seeds"],48)
        self.assertEqual(res["surgery_counts"]["bilateral"],2)
        self.assertEqual(res["surgery_counts"]["flipped_directions"],5)
        t = res["actual_actions"]["hidden"]
        self.assertEqual(t["actual_first_slot_rate_pooled"], t["asked"]/t["offers"])
        self.assertLess(audit["max_summary_error"],1e-12)

    def test_supplement_independent_replay(self):
        raw = s.indexed(self.cpu["blocks"],24)
        _,r = s.supplement_arm(self.sup, raw, "stateful")
        self.assertEqual(r["primary_drift_blocks"],0)
        self.assertEqual(r["forms"]["appraisal"]["surgery_counts"]["flipped_directions"],5)
        for key in ("sham","swap_back"):
            bad = copy.deepcopy(self.sup)
            bad["blocks"][0]["full"][key][0] += .01
            with self.subTest(key=key), self.assertRaises(ValueError):
                s.supplement_arm(bad,raw,"stateful")
        bad = copy.deepcopy(self.sup)
        bad["blocks"][0]["donor_packet_sha256"][0] = "x"
        with self.assertRaisesRegex(ValueError,"donor packet"):
            s.supplement_arm(bad,raw,"stateful")

    def test_indexed_preserves_pairing(self):
        raw = self.cpu["blocks"]
        self.assertEqual(s.indexed(raw,24), s.indexed(list(reversed(raw)),24))
        with self.assertRaises(ValueError):
            s.indexed(raw[:-1]+raw[:1],24)

    def test_end_to_end_in_memory_cpu_fixture(self):
        memory = s.Path("in-memory-test-fixture")
        cpu_path = s.ROOT/"supplement/results/cpu/20261203T063726197043Z/result.json"
        sup = s.load(cpu_path)
        def source(name):
            return {"model_free":"oracle_mf","stateless":"static","dual":"bow_dual"}[name.split("/")[1]]
        run = dict(status="complete",execution="stage2_gpu",blocks_per_arm=24,
                   completed=[dict(model=m,arm=a,queries=1) for m in s.MODELS for a in s.MODES],
                   lock=dict(manifest_sha256=s.digest(s.ROOT/"world_locked/manifest.json")),
                   models={},interfaces={},interface_evidence={})
        extra = {**sup,"execution":"gpu","arms":{m:sup["arms"]["bow_dual"] for m in s.MODELS},
                 "models":{},"interfaces":{},"interface_evidence":{},
                 "primary_sha256":{str(s.Path(m)/"dual/arm_result.json"):"fixture" for m in s.MODELS}}
        extra["primary_sha256"]["run.json"] = "fixture"
        true_load, true_digest = s.load,s.digest
        def mocked_load(path):
            if not path.is_relative_to(memory):
                return true_load(path)
            if path.name == "run.json":
                return run
            if path.name == "supplement.json":
                return extra
            arm = "/".join(path.parts[-3:-1])
            out = true_load(s.STAGE1/(source(arm)+".json"))
            return {**out,"execution":"stage2_gpu"} if path.name == "arm_result.json" else out
        def mocked_digest(path):
            return "fixture" if path.is_relative_to(memory) else true_digest(path)
        with patch.object(s,"load",mocked_load), patch.object(s,"digest",mocked_digest):
            primary, audit, originals, run = s.primary_analysis(memory)
            extra_out = s.supplement_analysis(memory/"supplement.json",cpu_path,originals,memory,run)
        self.assertEqual(len(primary["contrasts"]),227)
        self.assertEqual(len(audit["checks"]),10)
        self.assertEqual(len(extra_out["contrasts"]),45)
        sizes = [c for c in primary["contrasts"] if c["left"] == "4b/dual" and c["right"] == "2b/dual"]
        self.assertEqual(len(sizes),17)
        self.assertTrue(all(t["ci95"] == [0,0] and t["p_holm"] == 1 for t in sizes))


if __name__ == "__main__":
    unittest.main()
