"""Exclude all three evaluation storms together, including from calibration."""
from threadpoolctl import threadpool_limits
import numpy as np
import json
from crisissignal.evaluation.context_study import fit_fold,ranked,attach,vectors,matrix,DIR,corpus,HELD,metrics,OUT


def joint_split(rows,sizes,held):
    assert held=='joint'
    a,b,c=sizes
    return (np.arange(a),np.arange(a,a+b),
            np.array([i for i,row in enumerate(rows) if row['event'] in HELD]))


def run():
    rows,*sizes=corpus()
    y=np.array([r['y'] for r in rows])
    attach(rows)
    fit_fold(rows,sizes,vectors(rows),matrix(rows),'joint',y,partition=joint_split)
    idx=joint_split(rows,sizes,'joint')[2]
    s=np.load(DIR/'joint_scores.npz')
    benchmark=json.loads((OUT/'report.json').read_text())
    results={}
    for key in ('bge','e5','blend','evidence'):
        flags=np.zeros(len(idx),dtype=bool)
        for event in HELD:
            mask=np.array([rows[i]['event']==event for i in idx])
            flags[mask]=ranked(s[key][mask])<=benchmark[event]['workload']
        results[key]=dict(matched=metrics(y[idx],flags),threshold=metrics(y[idx],s[key]>=0))
        print(key,results[key])
    (DIR/'joint.json').write_text(json.dumps(results))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
