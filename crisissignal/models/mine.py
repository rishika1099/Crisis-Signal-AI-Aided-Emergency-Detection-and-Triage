"""Generate hard-negative pools using out-of-fold training predictions only."""
import json
from collections import Counter
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from crisissignal.models.context_vectors import attach,vectors
from crisissignal.models.hard_cache import WORK
from crisissignal.models.tune import corpus,split,HELD
from crisissignal.evaluation.joint_check import joint_split

FOLDS=(*HELD,None,'joint')

def fold(rows,sizes,held):
    return (joint_split if held=='joint' else split)(rows,sizes,held)


def mine(z,idx,y):
    target=y[idx]
    out=np.zeros(len(idx))
    cv=StratifiedKFold(4,shuffle=True,random_state=42)
    for tr,va in cv.split(idx,target):
        mean=z[idx[tr]].mean(0)
        clf=LogisticRegression(C=3,class_weight='balanced',max_iter=300)
        clf.fit(normalize(z[idx[tr]]-mean),target[tr])
        out[va]=clf.decision_function(normalize(z[idx[va]]-mean))
    ordered=idx[np.argsort(-out,kind='stable')]
    return ordered[y[ordered]==0][:int(target.sum())*4]


def main():
    rows,*sizes=corpus()
    attach(rows)
    z=np.hstack(list(vectors(rows).values()))
    y=np.array([r['y'] for r in rows])
    summary={}
    for held in FOLDS:
        name=held or 'expanded'
        train,_,_=fold(rows,sizes,held)
        hard=mine(z,train,y)
        np.save(WORK/(name+'_pool.npy'),hard)
        summary[name]=dict(total=len(hard),labels=Counter(rows[i]['label'] for i in hard))
        print(name,summary[name],flush=True)
    (WORK/'pools.json').write_text(json.dumps(summary))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
