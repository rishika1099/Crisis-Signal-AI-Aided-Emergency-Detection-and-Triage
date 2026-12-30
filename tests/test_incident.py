import json
import unittest
from pathlib import Path

HERE=Path(__file__).resolve().parents[1]
RESULTS=HERE/'results'


class BenchmarkTests(unittest.TestCase):
    def test_totals(self):
        b=json.loads((RESULTS/'benchmark.json').read_text())
        for mode in ['matched','rate','threshold']:
            for i,total in enumerate(b['totals']['all_'+mode]):
                for k in ['tp','fp','fn','tn']:
                    self.assertEqual(total[k],sum(e[mode][i][k] for e in b['events'].values()))
                self.assertEqual(total['tp']+total['fn'],b['testing'][0])
                self.assertEqual(sum(total[k] for k in ['tp','fp','fn','tn']),sum(b['testing']))
        for record in b['events'].values():
            for policy in ['matched','rate']:
                a,c=record[policy]
                self.assertEqual(a['tp']+a['fp'],c['tp']+c['fp'])

    def test_separation(self):
        b=json.loads((RESULTS/'benchmark.json').read_text())
        c=json.loads((RESULTS/'confirmation.json').read_text())
        self.assertFalse(set(b['events']) & set(c))
        for m in b['intent']:
            self.assertEqual(m['size'],sum(b['testing'][:3]))
            self.assertEqual(m['correct'],sum(row[i] for i,row in enumerate(m['confusion'])))

    def test_archive_free_results(self):
        for path in RESULTS.glob('*.json'):
            def check(obj):
                if isinstance(obj,dict):
                    for v in obj.values():check(v)
                elif isinstance(obj,list):
                    for v in obj:check(v)
                else:self.assertIsInstance(obj,(int,float))
            check(json.loads(path.read_text()))


@unittest.skipUnless((HERE/'data/extra/reports.npz').exists(),'Build local models first')
class LocalTests(unittest.TestCase):
    def test_roles(self):
        from crisissignal.archives.trec_data import role,TRAIN,TEST
        self.assertFalse(TRAIN & TEST)
        self.assertEqual(role(['Discussion','GoodsServices']),0)
        self.assertEqual(role(['SearchAndRescue','ServiceAvailable']),0)
        self.assertEqual(role(['ServiceAvailable']),1)
        self.assertEqual(role(['Discussion']),2)
        self.assertEqual(role(['News']),3)

    def test_offline(self):
        from crisissignal.triage.predict_incident import predict
        self.assertEqual(predict([]),[])
        with self.assertRaises(ValueError):predict('text')
        a,b=predict(['The street is closed after a fire.',''])
        self.assertIsNone(b)
        for k in ['incidentReview','requestReview']:
            self.assertIsInstance(a[k],bool)
            self.assertEqual(a[k],a[k.replace('Review','Margin')]>=0)
