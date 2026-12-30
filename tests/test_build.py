import unittest
import numpy as np
import json,subprocess
from crisissignal.models.build import graph,handles,ROOT,BASE,EVENTS,load,metrics

class DetectorTests(unittest.TestCase):
    def test_handles(self):
        self.assertEqual(handles('@Agency @agency @OTHER https://example.com/@unused'),['agency','other'])

    def test_pairs(self):
        g=graph([dict(mentions=['a','b','c']),dict(mentions=['a','b'])])
        self.assertEqual(g.number_of_edges(),3)
        self.assertEqual(g['a']['b']['weight'],2)

    def test_scores(self):
        self.assertEqual(metrics([0,1,1],[1,0,1])['fn'],1)

    @unittest.skipUnless((BASE/'reference.npy').exists(),'Run build.py first')
    def test_browser_parity(self):
        html=(ROOT/'index.html').read_text()
        script=html.split('<script>')[1].split('</script>')[0]
        js=script.split('function run()')[0]+"""
const rows=JSON.parse(require('fs').readFileSync(0,'utf8'));
process.stdout.write(JSON.stringify(rows.map(score)))"""
        rows=[r['tweet_text'] for e in EVENTS for r in json.loads((BASE/e/'test.json').read_text())]
        # Pass text only through a local pipe, never through the command line or logs.
        (BASE/'parity.cjs').write_text(js)
        result=subprocess.run(['node',str(BASE/'parity.cjs')],input=json.dumps(rows),text=True,capture_output=True,check=True)
        actual=np.array(json.loads(result.stdout))
        self.assertEqual(len(actual),5028)
        np.testing.assert_allclose(actual,np.load(BASE/'reference.npy'),atol=1e-8)

    @unittest.skipUnless((BASE/'reference.npy').exists(),'Run build.py first')
    def test_splits(self):
        splits=load()
        self.assertEqual(list(map(len,splits)),[17760,2586,5028])
        self.assertEqual(sum(r['y'] for r in splits[-1]),102)

    @unittest.skipUnless((ROOT/'data/signals/topic.npy').exists(),'Train additional classifiers first')
    def test_signal_parity(self):
        from crisissignal.models.train_signals import datasets, DIR
        html=(ROOT/'index.html').read_text()
        js=html.split('<script>')[1].split('function run()')[0]+"""
const [name,rows]=JSON.parse(require('fs').readFileSync(0,'utf8'));
process.stdout.write(JSON.stringify(rows.map(s=>classify(s,name).scores)))"""
        (DIR/'check.cjs').write_text(js)
        for name,(train,test) in datasets():
            with self.subTest(model=name):
                self.assertFalse({tuple(r['words']) for r in train}.intersection(tuple(r['words']) for r in test))
                rows=[' '.join(r['words']) for r in test]
                result=subprocess.run(['node',str(DIR/'check.cjs')],input=json.dumps([name,rows]),
                                      text=True,capture_output=True,check=True)
                actual=np.array(json.loads(result.stdout)).squeeze()
                np.testing.assert_allclose(actual,np.load(DIR/(name+'.npy')),atol=1e-7)
