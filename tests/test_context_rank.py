"""Budget and event separation checks for offline request ranking."""
import json
import unittest
from pathlib import Path

HERE=Path(__file__).resolve().parents[1]


class RankingReport(unittest.TestCase):
    def test_accounting(self):
        data=json.loads((HERE/'results/context_eval.json').read_text())
        for record in data.values():
            a,b,c=(record[k] for k in ('before','after','screened'))
            self.assertEqual(a['tp']+a['fp'],b['tp']+b['fp'])
            self.assertEqual(a['tp']+a['fn'],b['tp']+b['fn'])
            self.assertEqual(a['tp']+a['fn'],c['tp']+c['fn'])
            self.assertEqual(a['tp']+record['gained']-record['lost'],b['tp'])
            for k in ('tp','fp'):
                self.assertLessEqual(record['relevant'][k],b[k])
            self.assertLessEqual(c['fp'],b['fp'])
            self.assertLessEqual(c['tp'],b['tp'])
        prior=json.loads((HERE/'results/errors.json').read_text())
        self.assertEqual(data['previous']['before'],prior['previous_check']['matched'])


class ContextRankTests(unittest.TestCase):
    def test_holdouts(self):
        from crisissignal.evaluation.rank_holdout import NEW,REPEAT,TEST,TRAIN,CONFIRM,FRESH
        self.assertTrue(NEW.isdisjoint(REPEAT|TEST|TRAIN|CONFIRM|FRESH))

    def test_service_context(self):
        from crisissignal.triage.context_rank import adjustment
        from crisissignal.models.build import tokens
        def value(t):
            return adjustment(dict(text=t,words=tokens(t)))
        self.assertGreater(value('When will our power come back?'),0)
        self.assertEqual(value('Our power is back on, thank you'),0)
        self.assertEqual(value('New power plant announced'),0)
        self.assertGreater(value('Crash, send an ambulance'),0)
        self.assertEqual(value('Report on the shooting'),0)

    @unittest.skipUnless((HERE/'data/extra/queue_policy.npz').exists(),'Train ranking first')
    def test_cli(self):
        from crisissignal.triage.predict_incident import predict
        docs=['', 'Can anyone send an ambulance?', 'A shelter has opened.']
        for flags in ({'context_rank':True},{'screen_irrelevant':True}):
            result=predict(docs,**flags)
            self.assertIsNone(result[0])
            a,b=result[1:]
            self.assertEqual({a['batchRank'],b['batchRank']},{1,2})
            self.assertLessEqual(a['batchReview']+b['batchReview'],
                                 a['requestReview']+b['requestReview'])
