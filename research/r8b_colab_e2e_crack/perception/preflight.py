"""CPU tests: split isolation, native prompt identity, argmax orientation and switchable LoRA gradients."""

import ast
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
import torch
from torch import nn

import prepare
from runtime import Rank8, question
import score

HERE = Path(__file__).resolve().parent


class TestTrack(unittest.TestCase):
    def test_parse(self):
        for p in HERE.glob('*.py'):
            ast.parse(p.read_bytes(),filename=str(p))

    def test_fit_lock(self):
        expected = score.load(HERE/'train_lock.json')
        self.assertEqual({p.name:score.sha(p) for p in (HERE/'fit_input').iterdir()},expected)
        train = score.stream(HERE/'fit_input'/'train.jsonl')
        idx = score.load(HERE/'fit_input'/'split.json')
        self.assertEqual(len(train),480)
        self.assertEqual(set(idx['fit'])&set(idx['validate']),set())
        self.assertEqual(sorted(idx['fit']+idx['validate']),list(range(480)))
        golden = {r['text']:r for r in score.stream(HERE/'local_only'/'answers.jsonl')}
        def frames(ii):
            return {(golden[train[i]['text']]['kind'],golden[train[i]['text']]['template']) for i in ii}
        self.assertFalse(frames(idx['fit'])&frames(idx['validate']))
        self.assertTrue(all(set(r)=={'text','y'} and golden[r['text']]['split']=='train' and golden[r['text']]['truth']==r['y'] for r in train))

    def test_prompts(self):
        senses=score.load(HERE/'fit_input'/'senses.json')
        bridge=prepare.Capture(None)
        for r in score.stream(HERE/'blind_input'/'sense_requests.jsonl'):
            self.assertEqual(set(r),{'text','text_sha256'})
            bridge.encode(r['text'])
            self.assertEqual(question(r['text'],senses),bridge.question)
        self.assertEqual(len(score.stream(HERE/'blind_input'/'action_requests.jsonl')),1740)

    def test_gradient_and_hot_switch(self):
        torch.manual_seed(88)
        x=torch.randn(7,16)
        base=nn.Linear(16,9,bias=False).requires_grad_(False)
        z=base(x)
        module=Rank8(base)
        self.assertTrue(torch.equal(z,module(x)))
        opt=torch.optim.AdamW([module.a,module.b],lr=.01)
        for _ in range(2):
            opt.zero_grad(); module(x).square().mean().backward(); opt.step()
        self.assertIsNone(base.weight.grad)
        self.assertGreater(module.a.grad.abs().max().item(),0.)
        self.assertFalse(torch.equal(z,module(x)))
        module.active=False
        self.assertTrue(torch.equal(z,module(x)))

    def test_pair_scoring(self):
        truth=[1,2,1,2]
        pred=[1,2,1,1]
        rows=[dict(truth=t,predicted=p,correct=t==p,pair_id=i//2) for i,(t,p) in enumerate(zip(truth,pred))]
        s=score.summarize(rows)
        self.assertEqual((s['correct'],s['pairs'],s['both_correct']),(3,2,1))
        with self.assertRaises(ValueError):
            score.summarize(rows[1:])


if __name__=='__main__':
    unittest.main(verbosity=2)
