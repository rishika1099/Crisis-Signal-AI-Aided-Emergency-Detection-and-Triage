import json
import unittest
import numpy as np
from crisissignal.models.mine import FOLDS,fold,mine
from crisissignal.models.hard_train import samples,WORK
from crisissignal.models.tune import corpus
from crisissignal.evaluation.compare import ranked


class MiningTests(unittest.TestCase):
    def test_mining_ignores_holdout(self):
        rng=np.random.default_rng(7)
        z=rng.normal(size=(120,8))
        y=np.arange(120)%10==0
        train=np.arange(80)
        ids=mine(z,train,y.astype(int))
        z[80:]*=100
        y[80:]=~y[80:]
        np.testing.assert_equal(ids,mine(z,train,y.astype(int)))
        self.assertTrue(np.isin(ids,train).all())
        self.assertFalse(y[ids].any())

    def test_recall_diagnostic(self):
        from crisissignal.evaluation.hard_eval import reviews_at_recall
        y=np.array([0,1,1,0])
        values=np.array([.8,.7,.2,.7])
        self.assertEqual(reviews_at_recall(y,values,0),0)
        self.assertEqual(reviews_at_recall(y,values,1),3)
        self.assertEqual(reviews_at_recall(y,values,2),4)

    def test_balanced_control(self):
        train=np.arange(200)
        y=(train<20).astype(int)
        pool=np.arange(20,100)
        for mined in (True,False):
            s=samples(train,y,pool,np.random.default_rng(42),mined)
            self.assertEqual(len(set(s)),80)
            self.assertEqual(y[s].sum(),20)
            if mined:
                self.assertEqual(np.isin(s,pool).sum(),20)

    @unittest.skipUnless((WORK/'pools.json').exists(),'Run mine.py first')
    def test_real_pools(self):
        rows,*sizes=corpus()
        for held in FOLDS:
            tr,dev,test=fold(rows,sizes,held)
            pool=np.load(WORK/((held or 'expanded')+'_pool.npy'))
            self.assertFalse(np.isin(pool,np.r_[dev,test]).any())
            self.assertTrue(np.isin(pool,tr).all())
            self.assertFalse(any(rows[i]['y'] for i in pool))

    @unittest.skipUnless((WORK/'benchmark.json').exists(),'Run hard_eval.py first')
    def test_error_totals(self):
        r=json.loads((WORK/'benchmark.json').read_text())
        self.assertEqual(r['unseen']['blend']['matched']['fp'],158)
        for result in r.values():
            for method in result.values():
                for mode,m in method.items():
                    baseline=result['blend'][mode]
                    self.assertEqual(m['tp'],baseline['tp']+m['added']-m['lost'])
                    self.assertEqual(m['fp'],sum(m['errors'].values()))
                    if mode!='threshold':
                        self.assertEqual(m['tp']+m['fp'],baseline['tp']+baseline['fp'])

    @unittest.skipUnless((WORK/'expanded_hard_stack.npz').exists(),'Run hard_eval.py first')
    def test_model_replay(self):
        from crisissignal.triage.predict_hard import predict
        from crisissignal.models.context_vectors import attach
        rows,*sizes=corpus()
        attach(rows)
        ids=fold(rows,sizes,None)[2][:16]
        values=predict([rows[i]['text'] for i in ids])
        ref=np.load(WORK/'expanded_scores.npz')['hardStack'][:len(ids)]
        np.testing.assert_allclose([x['margin'] for x in values],ref,atol=.05)
        pair=np.load(WORK/'expanded_scores.npz')['hardFT'][:len(ids)]
        np.testing.assert_allclose([x['pairMargin'] for x in values],pair,atol=.05)
