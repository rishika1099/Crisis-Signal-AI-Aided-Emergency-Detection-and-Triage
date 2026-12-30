import json
import unittest
import numpy as np
from crisissignal.network.corroborate import retrieve
from crisissignal.archives.fetch_context import DIR


def sample(t,where='miami',words='need water for families',url=None):
    return dict(words=[where]+words.split(),event='event',tweet_id=str(t<<22),
                links={url} if url else set(),mentions=[])


class EvidenceTests(unittest.TestCase):
    def test_earlier_evidence_only(self):
        rows=[sample(5,words='without water since yesterday'),sample(2),sample(5)]
        z=np.array([[.85,.52678],[1.,0],[1.,0]])
        obs=retrieve(rows,z,range(3))
        self.assertEqual([m['row'] for m in obs[0]['matches']],[1])
        self.assertEqual(obs[1]['matches'],[])
        self.assertEqual(obs[2]['matches'],[])
        self.assertTrue(obs[0]['matches'][0]['local'])

    def test_exclusions(self):
        z=np.array([[1.,0],[.85,.52678]])
        a=sample(1,url='shared')
        b=sample(2,words='urgent water for children',url='shared')
        for changes in ({},{'links':set(),'event':'other'},{'links':set(),'words':['orlando','water']},
                        {'links':set(),'words':['miami','food']},{'links':set(),'tweet_id':str(22000000<<22)},
                        {'links':set(),'words':a['words']}):
            obs=retrieve([a,dict(b,**changes)],z,range(2))
            self.assertFalse(obs[1]['matches'])

    def test_no_labels_or_future_dependency(self):
        z=np.array([[1.,0],[.85,.52678],[.8,.6]])
        rows=[sample(1),sample(2,words='water requested'),sample(3)]
        before=retrieve(rows,z,[0,1])
        after=retrieve([dict(r,y=1) for r in rows],z,range(3))
        self.assertEqual(before[1],after[1])

    @unittest.skipUnless((DIR/'results.json').exists(),'Run context study first')
    def test_budgets(self):
        from crisissignal.models.tune import OUT
        old=json.loads((OUT/'report.json').read_text())
        new=json.loads((DIR/'results.json').read_text())
        for e,r in new.items():
            for k in ['bge','e5','blend','evidence']:
                for mode,limit in [('matched','workload'),('fixed','budget')]:
                    m=r[k][mode]
                    self.assertEqual(m['tp']+m['fp'],old[e][limit])
                    self.assertEqual(m['tp']+m['fn'],old[e]['positive'])

    @unittest.skipUnless((DIR/'results.json').exists(),'Run context study first')
    def test_replay(self):
        from crisissignal.models.context_vectors import attach,vectors
        from crisissignal.models.tune import corpus,split
        from crisissignal.triage.predict_context import infer
        from threadpoolctl import threadpool_limits
        rows,*sizes=corpus()
        attach(rows)
        name='hurricane_dorian_2019'
        ids=split(rows,sizes,name)[2]
        batch=[rows[i] for i in ids]
        z={k:v[ids] for k,v in vectors(rows).items()}
        with threadpool_limits(limits=1):
            out=infer(batch,z,name)
        saved=np.load(DIR/(name+'_scores.npz'))
        np.testing.assert_allclose([r['margin'] for r in out],saved['evidence'],atol=1e-6)
        np.testing.assert_allclose([r['textMargin'] for r in out],saved['blend'],atol=1e-6)

    @unittest.skipUnless((DIR/'results.json').exists(),'Run context study first')
    def test_archive_links(self):
        from crisissignal.models.tune import corpus,split,HELD
        from crisissignal.network.evidence import time_ms
        rows,*sizes=corpus()
        for held in [None,*HELD]:
            ids=split(rows,sizes,held)[2]
            cases=json.loads((DIR/((held or 'expanded')+'_cases.json')).read_text())
            self.assertEqual(len(cases),len(ids))
            for i,obs in zip(ids,cases):
                for m in obs['matches']:
                    j=ids[m['row']]
                    self.assertEqual(rows[i]['event'],rows[j]['event'])
                    self.assertTrue(0<time_ms(rows[i])-time_ms(rows[j])<=21600000)
