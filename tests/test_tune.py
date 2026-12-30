import unittest
import json
import numpy as np
from crisissignal.archives.expand import eligible
from crisissignal.models.tune import split, corpus, HELD, OUT

class TuningTests(unittest.TestCase):
    def test_place_screen(self):
        self.assertTrue(eligible(['puerto','rico']))
        self.assertTrue(eligible(['miami','area']))
        self.assertFalse(eligible(['miami','and','bahamas']))
        self.assertFalse(eligible(['fema']))

    @unittest.skipUnless((OUT/'expanded.json').exists(),'Train the model first')
    def test_partitions(self):
        rows,*sizes=corpus()
        self.assertEqual(len(rows),len({r['tweet_id'] for r in rows}))
        self.assertEqual(len(rows),len({tuple(r['words']) for r in rows}))
        for event in HELD:
            tr,dev,te=split(rows,sizes,event)
            self.assertFalse(set(tr).intersection(dev))
            self.assertFalse(any(rows[i]['event']==event for i in np.r_[tr,dev]))
            self.assertEqual(set(te),{i for i,r in enumerate(rows) if r['event']==event})
            self.assertFalse(set(range(sum(sizes[:2]),sum(sizes))).intersection(np.r_[tr,dev]))

    @unittest.skipUnless((OUT/'expanded.npy').exists(),'Train the model first')
    def test_portable_inference(self):
        from crisissignal.triage.predict import Detector
        rows,*sizes=corpus()
        _,_,test=split(rows,sizes,None)
        examples=[' '.join(rows[i]['words']) for i in test[:12]]
        scores=Detector()(examples+[''])
        self.assertIsNone(scores[-1])
        np.testing.assert_allclose([r['combined'] for r in scores[:-1]],np.load(OUT/'expanded_fusion.npy')[:12],atol=.005)
        np.testing.assert_allclose([r['margin'] for r in scores[:-1]],np.load(OUT/'expanded.npy')[:12],atol=.003)

    @unittest.skipUnless((OUT/'report.json').exists(),'Build comparison first')
    def test_budget(self):
        d=json.loads((OUT/'report.json').read_text())
        for r in d.values():
            for model in ('previous','control','tuned','fusion'):
                q=r[model]['matched']
                self.assertEqual(q['tp']+q['fp'],r['workload'])
                m=r[model]['fixed']
                self.assertEqual(m['tp']+m['fp'],r['budget'])
                self.assertEqual(m['tp']+m['fn'],r['positive'])
        self.assertEqual(d['unseen']['size'],sum(d[k]['size'] for k in HELD))
        self.assertEqual(d['expanded']['previous']['fixed']['tp'],36)
