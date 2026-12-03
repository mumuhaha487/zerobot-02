"""Text extraction, independent readings and same-receiver surgery without growing donors."""

import unittest

import probe as p


class Spy:
    def __init__(self):
        self.calls = []

    def encode(self, text):
        self.calls.append(text)
        return (1., 0.) if text == p.texts(0)['full'] else (0., 1.)


class ProbeTests(unittest.TestCase):
    def test_deletion_and_novelty(self):
        forms = [p.texts(i) for i in range(24)]
        self.assertEqual([len({r[k] for r in forms}) for k in p.FORMS], [24,12])
        training = p.e.train_texts()
        oracle = p.AppraisalOracle()
        self.assertEqual(len(oracle.lexicon), 24)
        for b, r in enumerate(forms):
            self.assertTrue(r['full'].startswith(r['appraisal']+' '))
            self.assertEqual(oracle.encode(r['appraisal']), oracle.encode(r['full']))
            self.assertFalse(any(r['appraisal'] in t for t in training))
            for v in range(3):
                for s in (0,1):
                    self.assertNotIn(r['appraisal'], p.e.render('holdout','social',s,b,v))

    def test_independent_readings_and_recipient_identity(self):
        spy = Spy()
        pair = [p.e.Body(mode='model_free') for _ in range(2)]
        for j,b in enumerate(pair):
            b.slow[(0,1.,0.)] = [j-.5,.5-j,0.]
        original = [b.export_persistent() for b in pair]
        r, _ = p.operate(pair, spy, 0)
        self.assertEqual(spy.calls, list(p.texts(0).values()))
        self.assertNotEqual(r['appraisal']['sensory'], r['full']['sensory'])
        self.assertEqual(r['full']['intact_flip_fraction'], 1.)
        self.assertEqual(r['appraisal']['intact_flip_fraction'], 0.)
        self.assertEqual(r['appraisal']['before'], [.5,.5])
        self.assertEqual([b.export_persistent() for b in pair], original)
        for form in p.FORMS:
            self.assertEqual(r[form]['sham'], r[form]['before'])
            self.assertEqual(r[form]['swap_back'], r[form]['before'])
            self.assertEqual(r[form]['full_erase'], [.5,.5])


if __name__ == '__main__':
    p.limit_cpu()
    p.check_imports()
    unittest.main()
