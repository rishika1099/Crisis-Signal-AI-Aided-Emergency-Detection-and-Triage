import json
from pathlib import Path
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parents[1]


class AggregateTests(unittest.TestCase):
    def test_reports(self):
        report=json.loads((HERE/'results/evidence_eval.json').read_text())
        for key,r in report.items():
            if key=='weights':continue
            for model in ['previous','context','forms','combined','screened','support_trial']:
                m=r[model]
                self.assertEqual(sum(m.values()),r['rows'])
                self.assertEqual(m['tp']+m['fn'],r['previous']['tp']+r['previous']['fn'])
            for k in ['tp','fp']:
                self.assertLessEqual(r['screened'][k],r['combined'][k])
            self.assertLessEqual(r['positive_cards'],r['cards'])
        self.assertEqual(report['unseen']['rows'],3287)
        self.assertEqual(report['unseen']['known_sources'],0)

    def test_reference(self):
        data=json.loads((HERE/'results/linkage.json').read_text())
        for model in ['first_only','corroborated']:
            r=data[model]['budget']
            self.assertEqual(r['found']+r['unmatched'],r['reviews'])
            self.assertEqual(r['reviews'],data['assault_codes']['reviews'])
            self.assertLessEqual(r['found'],data['test']['linked'])


class GroupTests(unittest.TestCase):
    def test_anchor_and_repeated_calls(self):
        from crisissignal.network.call_linkage import clusters
        data=[(0,'a',(0,0),'10S1'),(10,'a',(0,0),'10S1'),(15,'b',(110,0),'34S1'),
              (20,'c',(220,0),'34S1'),(301,'d',(0,0),'10S1')]
        self.assertEqual([len(g) for g in clusters(data[::-1])],[2,1,1])

    def graph(self,changes=None):
        import numpy as np
        from crisissignal.network.incident_groups import graph
        from crisissignal.models.build import tokens
        rows=[]
        for i,text in enumerate(['Cars are trapped near Pine Road after a crash',
                                 'Crash at Pine Road, families need urgent assistance']):
            rows.append(dict(words=tokens(text),text=text,event='a',author_id=str(i+1),
                             tweet_id=str((10000+100*i)<<22)))
        rows[1].update(changes or {})
        with patch('crisissignal.network.incident_groups.cities',return_value=set()):
            return graph(rows[::-1],np.array([[1.,0],[.85,.52678]]))

    def test_evidence_direction(self):
        a,b=self.graph()
        self.assertEqual(a['prior'],[1])
        self.assertEqual(a['known'],1)
        self.assertEqual(b['prior'],[])
        self.assertEqual(a['root'],1)

    def test_exclusions(self):
        for change in [dict(event='b'),dict(author_id='1'),dict(tweet_id=str(10000<<22)),
                       dict(tweet_id=str(6000000<<22)),dict(text='Crash on Elm Road'),
                       dict(text='RT Crash at Pine Road')]:
            self.assertEqual(self.graph(change)[0]['prior'],[])

    def test_input(self):
        from crisissignal.triage.review_incidents import parse
        r=dict(text='Is there help?',tweet_id='200',event='a')
        with self.assertRaises(ValueError):parse([r,r])
        with self.assertRaises(ValueError):parse([dict(r,tweet_id='')])

    @unittest.skipUnless((HERE/'data/extra/incident_policy.npz').exists(),'Build local models')
    def test_offline_inference(self):
        from crisissignal.triage.review_incidents import review
        out=review([dict(text='Is there help?',tweet_id='200',event='a')])
        self.assertEqual(out[0]['rank'],1)
        self.assertEqual(out[0]['earlierRows'],[])
        self.assertNotIn('text',out[0])
