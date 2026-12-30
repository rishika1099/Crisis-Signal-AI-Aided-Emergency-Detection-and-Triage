import unittest
import numpy as np
import json
from crisissignal.models.intent_train import weak, SAVE, WORK, HELD, OUT
from crisissignal.models.intent_examples import examples
from crisissignal.models.intent_blend import select
from crisissignal.models.build import tokens


class TestIntent(unittest.TestCase):
    def test_labels(self):
        def label(text,urgent=0):
            return weak(dict(label='rescue_volunteering_or_donation_effort',words=tokens(text),y=urgent))
        self.assertEqual(label('I can provide food and water'),1)
        self.assertEqual(label('Thank you for delivering water yesterday'),2)
        self.assertEqual(label('We need food',1),0)
        self.assertIsNone(label('Please help deliver food'))
        self.assertIsNone(label('Rescue response update'))

    def test_recall_floor(self):
        from crisissignal.evaluation.context_study import choose
        y=np.array([0,0,1,0,1,1])
        old=np.array([1.,.9,.8,.7,.6,.5])
        new=np.arange(6,dtype=float)
        w,cut=select(y,old,new)
        required=y[old>=choose(y,old)].sum()
        self.assertGreaterEqual(y[(1-w)*old+w*new>=cut].sum(),required)

    def test_disjoint_contrasts(self):
        train={tuple(tokens(t)) for t,k in examples()}
        check={tuple(tokens(t)) for t,k in examples(True)}
        self.assertFalse(train & check)

    @unittest.skipUnless((SAVE/'blend.json').exists(),'Run intent_blend.py first')
    def test_counts(self):
        old=json.loads((OUT/'report.json').read_text())
        report=json.loads((SAVE/'report.json').read_text())
        self.assertEqual(report['audit']['size'],70)
        self.assertEqual(np.trace(report['audit']['confusion']),report['audit']['correct'])
        for results in (report['results'],json.loads((SAVE/'blend.json').read_text())):
            for name,scores in results.items():
                if name=='joint':name='unseen'
                for mode,setting in [('fixed','budget'),('matched','workload')]:
                    m=scores[mode]
                    self.assertEqual(m['tp']+m['fp'],old[name][setting])
                    self.assertEqual(m['tp']+m['fn'],old[name]['positive'])

    @unittest.skipUnless((SAVE/'blend.json').exists(),'Run intent_blend.py first')
    def test_cli(self):
        from crisissignal.triage.predict_intent import predict
        from crisissignal.models.tune import corpus,split
        from crisissignal.models.context_vectors import attach
        rows,*sizes=corpus()
        attach(rows)
        idx=split(rows,sizes,None)[2][:10]
        out=predict([rows[i]['text'] for i in idx]+[''])
        self.assertIsNone(out[-1])
        ref=np.load(SAVE/'expanded_scores.npz')
        np.testing.assert_allclose([o['margin'] for o in out[:-1]],ref['margin'][:10],atol=.08)
        blend=np.load(SAVE/'expanded_blend.npz')
        np.testing.assert_allclose([o['blendMargin'] for o in out[:-1]],blend['scores'][:10],atol=.08)
