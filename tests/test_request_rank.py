import json
import unittest
from pathlib import Path


class RequestReportTests(unittest.TestCase):
    def test_replay_and_budget(self):
        folder=Path(__file__).resolve().parents[1]/'results'
        report=json.loads((folder/'errors.json').read_text())
        first=json.loads((folder/'benchmark.json').read_text())['events']
        later=json.loads((folder/'confirmation.json').read_text())
        for e,data in {**first,**later}.items():
            for field,value in report[e]['previous'].items():
                self.assertEqual(value,data['threshold'][1][field])
        for entry in report.values():
            prev,new=entry['previous'],entry['matched']
            self.assertEqual(prev['tp']+prev['fp'],new['tp']+new['fp'])
            self.assertEqual(prev['tp']+prev['fn'],new['tp']+new['fn'])
            self.assertEqual(new['tp']-prev['tp'],entry['matched_gained']-entry['matched_lost'])

    def test_generalization(self):
        report=json.loads((Path(__file__).resolve().parents[1]/'results/errors.json').read_text())
        for group in ('previous_check','fresh'):
            self.assertGreater(report[group]['matched']['tp'],report[group]['previous']['tp'])
        self.assertEqual(report['linked']['previous']['tp']+report['linked']['previous']['fn'],0)


class RankingTests(unittest.TestCase):
    def test_budget(self):
        import numpy as np
        from crisissignal.triage.request_rank import rank_batch
        self.assertEqual(rank_batch(np.array([-1,0,1]),np.array([2,1,1])).tolist(),[True,True,False])
        self.assertFalse(rank_batch(np.array([-1]),np.array([1])).any())
        with self.assertRaises(ValueError):rank_batch(np.array([0]),np.array([np.nan]))

    def test_disjoint(self):
        from crisissignal.archives.audit_data import FRESH,CONFIRM,TRAIN,TEST
        self.assertFalse(FRESH & (CONFIRM|TRAIN|TEST))
        self.assertFalse(CONFIRM & (TRAIN|TEST))

    @unittest.skipUnless((Path(__file__).resolve().parents[1]/'data/extra/rerank.npz').exists(),'Train first')
    def test_batch_cli(self):
        from crisissignal.triage.predict_incident import predict
        a,b,c=predict(['Water service is back.', '', 'We need rescue now.'],rank_batch=True)
        self.assertIsNone(b)
        self.assertEqual({a['batchRank'],c['batchRank']},{1,2})
        self.assertEqual(a['batchReview']+c['batchReview'],a['requestReview']+c['requestReview'])
