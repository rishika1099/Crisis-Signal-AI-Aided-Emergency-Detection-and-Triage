import json
import unittest
import numpy as np
from crisissignal.models.build import BASE
from crisissignal.network.evidence import inspect
from crisissignal.evaluation.study import ranking,choose,FLOOR

def example(t,author=None):
    return dict(words=['help','houston'],event='hurricane_harvey_2017',
                tweet_id=str(t<<22),mentions=['a','b'],author_id=author)

class TestEvidence(unittest.TestCase):
    def test_prior_only(self):
        rows=[example(2),example(1),example(1),example(3600003)]
        out=inspect(rows,np.ones((4,1)))
        self.assertEqual([r['duplicates'] for r in out],[2,0,0,0])
        self.assertEqual(out[0]['burst'],2)
        self.assertEqual(out[1]['ties'],0)
        self.assertIsNone(out[0]['authors'])
        self.assertEqual(out[0]['support'],0)

    def test_related_not_same_account(self):
        rows=[example(1,'a'),example(2,'a'),example(3,'b')]
        out=inspect(rows,np.array([[1,0],[1,0],[.8,.6]]))
        self.assertEqual(out[2]['support'],2)
        self.assertEqual(out[2]['authors'],1)
        self.assertTrue(out[2]['local'])

    def test_geo_event_isolation(self):
        rows=[example(1),example(2)]
        rows[1]['event']='maryland_floods_2018'
        result=inspect(rows,np.ones((2,1)))
        self.assertEqual(result[1]['duplicates'],0)
        self.assertTrue(result[1]['outside'])

    def test_budget(self):
        y=np.array([0,1,0,1])
        scores=np.array([.2,.8,.4,.5])
        m,ranks=ranking(y,scores,2)
        self.assertEqual(m['tp'],2)
        self.assertEqual(list(ranks),[4,1,3,2])
        _,cut=choose(y,scores)
        self.assertGreaterEqual(y[scores>=cut].sum()/y.sum(),FLOOR)

    @unittest.skipUnless((BASE/'study.json').exists(),'Run study.py first')
    def test_saved_study(self):
        d=json.loads((BASE/'study.json').read_text())
        cases=sum(d['files'].values(),[])
        self.assertEqual(sorted(c['wordRank'] for c in cases),list(range(1,5029)))
        self.assertEqual(sorted(c['rank'] for c in cases),list(range(1,5029)))
        self.assertEqual(sum(c['margin']>=0 for c in cases),d['network']['tp']+d['network']['fp'])
        for name in ('transformer','hybrid','network'):
            m=d[name]
            self.assertGreaterEqual(m['development']['recall'],FLOOR)
            self.assertEqual(m['fixed']['tp']+m['fixed']['fp'],d['limit'])
