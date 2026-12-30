"""Constrain the contribution of direction features using only development predictions."""
import json
import numpy as np
from sklearn.model_selection import StratifiedKFold,cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from crisissignal.evaluation.hard_eval import evaluate
from crisissignal.evaluation.compare import ranked
from crisissignal.evaluation.context_study import choose
from crisissignal.models.intent_train import (SAVE,WORK,OUT,HELD,FOLDS,fold,corpus,attach,vectors,
                          baseline_features,infer,direction,similarities)


def select(y,old,new):
    # Margins are in log odds for both stacks. Keep the original setting as a candidate.
    target=int(np.sum(y[old>=choose(y,old)]))
    choices=[]
    for w in [0.,.25,.5,.75,1.]:
        v=(1-w)*old+w*new
        cut=np.sort(v[y==1])[-target]
        assert int(np.sum(y[v>=cut])) >= target
        choices.append((average_precision_score(y,v),-w,float(cut)))
    _,negw,cut=max(choices)
    return -negw,cut


def run():
    rows,*sizes=corpus()
    attach(rows)
    z=vectors(rows)
    joined=np.hstack(list(z.values()))
    y=np.array([r['y'] for r in rows])
    old=json.loads((OUT/'report.json').read_text())
    results={}
    combined=[]
    for held in FOLDS:
        name=held or 'expanded'
        _,dev,test=fold(rows,sizes,held)
        params=np.load(SAVE/(name+'.npz'))
        devrows=[rows[i] for i in dev]
        x=baseline_features(rows,z,name,dev,test)[:len(dev)]
        roles=infer(devrows,joined[dev],params)
        xx=np.column_stack((x,roles,direction(devrows),similarities(joined[dev])))
        cv=StratifiedKFold(5,shuffle=True,random_state=42)
        def oof(a,c):
            clf=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=1000))
            return cross_val_predict(clf,a,y[dev],cv=cv,method='decision_function')
        base=oof(x,.12)
        new=oof(xx,.025)
        w,cut=select(y[dev],base,new)
        prev=np.load(WORK/(name+'_scores.npz'))['hardStack']
        proposed=np.load(SAVE/(name+'_scores.npz'))['margin']
        bias=(1-w)*choose(y[dev],base)+w*choose(y[dev],new)-cut
        scores=(1-w)*prev+w*proposed+bias
        np.savez(SAVE/(name+'_blend.npz'),scores=scores,weight=w,bias=bias)
        policies={}
        for k,v in [('blend',prev),('candidate',scores)]:
            policies[k]={'threshold':v>=0}
            for mode,limit in [('matched','workload'),('fixed','budget')]:
                if held=='joint':
                    keep=np.zeros(len(test),bool)
                    for event in HELD:
                        mask=np.array([rows[i]['event']==event for i in test])
                        keep[mask]=ranked(v[mask])<=old[event][limit]
                else:
                    keep=ranked(v)<=old[name][limit]
                policies[k][mode]=keep
        results[name]=evaluate(rows,test,y,policies)['candidate']
        print(name,w,flush=True)
        if held in HELD:combined.append((test,policies))
    pred={k:{mode:np.concatenate([p[k][mode] for i,p in combined]) for mode in ('matched','fixed','threshold')} for k in policies}
    results['unseen']=evaluate(rows,np.concatenate([i for i,p in combined]),y,pred)['candidate']
    (SAVE/'blend.json').write_text(json.dumps(results))
    for name,v in results.items():
        print(name,[(k,m['tp'],m['fp']) for k,m in v.items()])


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
