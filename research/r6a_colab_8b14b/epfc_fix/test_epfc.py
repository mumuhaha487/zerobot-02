"""Check the pre-specified linear adjustment and two-stage winner without loading labels."""
import json
import math
import sys
import unittest

import epfc as e


class Rules(unittest.TestCase):
    def test_relative_centering(self):
        raw=[8,2,5,9,3]; bias=[71,4,8,13,-1]
        a=e.apply('A',raw,raw,bias)['five_logits']
        self.assertEqual(a,[8,4,3,2,10])
        self.assertEqual(sum(a[1:]),sum(raw[1:]))
        self.assertEqual(a,e.apply('A',raw,raw,[934,14,18,23,9])['five_logits'])

    def test_gate_protection_and_hybrid(self):
        concrete=[40,24,25,22,17]; bias=[51,13,3,22,17]
        self.assertEqual(e.apply('B',concrete,concrete,bias)['predicted'],0)
        result=e.apply('B',[40,41,39,22,17],concrete,bias)
        self.assertEqual(result['predicted'],2)
        self.assertEqual(result['five_logits'],[0,0,1,0,0])
        self.assertEqual(result['concrete_scores'],[11,22,0,0])

    def test_ties_and_invalid(self):
        self.assertEqual(e.apply('B',[1]*5,[2]*5,[0]*5)['predicted'],0)
        self.assertEqual(e.apply('B',[0,1,1,1,1],[2]*5,[0]*5)['predicted'],1)
        self.assertEqual(e.apply('A',[1]*5,[1]*5,[1]*5)['predicted'],0)
        for x in ([math.nan]*5,[True]*5,[0]*4):
            with self.assertRaises(ValueError):
                e.apply('A',x,[0]*5,[0]*5)

    def test_exact_three_means(self):
        names=['N/A','...','[omitted]']
        self.assertEqual(e.centers(dict(zip(names,[[0]*5,[2]*5,[4]*5])),names),[2]*5)
        with self.assertRaises(ValueError):
            e.centers({names[0]:[0]*5},names)

    def test_published_blind_tables_independent(self):
        rule=json.loads(e.RULE.read_bytes())
        banks,anchors,meta=e.eight(rule)
        folder=e.HERE/'inputs/8b'
        for name,(method,gb,cb) in rule['configs'].items():
            stored=list(e.jsonl(folder/name/'readings.jsonl'))
            self.assertEqual([r['text_sha256'] for r in stored],sorted(banks[gb]))
            b=[sum(a[i] for a in anchors[cb].values())/3 for i in range(5)]
            for r in stored:
                h=r['text_sha256']; gate=banks[gb][h][1]; src=banks[cb][h][1]
                q=[src[i]-b[i] for i in range(1,5)]
                if method=='A':
                    expected_vector=[src[0]]+[src[i]-(b[i]-sum(b[1:])/4) for i in range(1,5)]
                    wanted=expected_vector.index(max(expected_vector))
                    self.assertEqual(r['five_logits'],expected_vector)
                else:
                    wanted=0 if gate[0]==max(gate) else 1+q.index(max(q))
                self.assertEqual(r['predicted'],wanted)
                self.assertEqual(r['predicted'],r['five_logits'].index(max(r['five_logits'])))
                self.assertTrue(set(r).isdisjoint({'truth','split','kind','block','pair_id','text'}))
        self.assertNotIn('body_runner',sys.modules)

    def test_four_b_anchors_and_all_reads(self):
        rule=json.loads(e.RULE.read_bytes())
        banks,anchors,meta=e.four(rule,e.ARCHIVE,e.HERE/'four_b/anchors_4b.json')
        b=[sum(v[i] for v in anchors[0].values())/3 for i in range(5)]
        for name in ('p0_a','p0_b','conventional','raw_p0'):
            path=e.HERE/'inputs/4b'/name/'readings.jsonl'
            result=list(e.jsonl(path))
            self.assertEqual([r['text_sha256'] for r in result],sorted(banks[0]))
            for r in result:
                v=banks[0][r['text_sha256']][1]
                all_sub=[x-y for x,y in zip(v,b,strict=True)]
                if name=='p0_a':
                    v=[v[0]]+[v[i]-(b[i]-sum(b[1:])/4) for i in range(1,5)]
                    pred=v.index(max(v))
                elif name=='p0_b':
                    pred=0 if max(v)==v[0] else 1+all_sub[1:].index(max(all_sub[1:]))
                elif name=='conventional':
                    pred=all_sub.index(max(all_sub))
                else:
                    pred=v.index(max(v))
                self.assertEqual((r['predicted'],r['five_logits'].index(max(r['five_logits']))),(pred,pred))


if __name__=='__main__':
    unittest.main()
