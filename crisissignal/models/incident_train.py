"""Offline TREC-IS intent training and whole-event evaluation."""
import json
import numpy as np
from scipy.sparse import hstack
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfTransformer
from threadpoolctl import threadpool_limits
from crisissignal.models.build import matrix,metrics
from crisissignal.evaluation.compare import ranked
from crisissignal.models.context_vectors import signature,vectors,MODELS
from crisissignal.models.direction import direction,similarities
from crisissignal.models.intent_train import measure
from crisissignal.triage.predict_intent import score_features
from crisissignal.archives.trec_data import ROOT,TRAIN,TEST,key
from crisissignal.archives.urban import batches,TOPICS

RATE=404/7841


def features(rows,z,parts):
    intent,_,old=score_features(rows,z,parts)
    joined=np.hstack(list(z.values()))
    dense=np.column_stack((.25*direction(rows),2*similarities(joined),.35*intent,.25*old))
    return joined,matrix(rows),dense,intent,old


def design(z,x,dense,p):
    words=x.copy()
    words.data=(1+np.log(words.data))*p['idf'][words.indices]
    return hstack([normalize(z-p['center']),normalize(words),dense],format='csr')


def fit(z,x,dense,y):
    p=dict(center=z.mean(0),idf=TfidfTransformer().fit(x).idf_)
    model=LinearSVC(C=.4,dual=True,class_weight='balanced',random_state=42,max_iter=5000)
    model.fit(design(z,x,dense,p),y)
    return dict(**p,coef=model.coef_,bias=model.intercept_)


def apply(z,x,dense,p):
    return design(z,x,dense,p)@p['coef'].T+p['bias']


def calibrate(old,scores,y,groups):
    # Match the baseline's detected count on event-held-out training predictions.
    target=max(1,int(((old>=0)&y).sum()))
    candidates=[]
    # Learn a combination of the four intent margins from training events.
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    x=np.column_stack((old,scores))
    reg=LogisticRegression(C=.25,max_iter=500)
    cv=GroupKFold(5)
    pred=cross_val_predict(reg,x,y,groups=groups,cv=cv,method='decision_function')
    reg.fit(x,y)
    weights=[np.r_[1.,w,0.,0.,0.] for w in (0,.25,.5,1,2,4,8)]
    weights.extend(np.r_[1.,w,-w,0.,0.] for w in (.25,.5,1,2,4))
    weights.extend(np.r_[1.,0.,-w,0.,0.] for w in (.25,.5,1,2))
    weights.extend(np.r_[1.,w,0.,0.,-w] for w in (.25,.5,1,2,4))
    for i,w in enumerate(weights+[None]):
        v=pred if w is None else x@w
        cutoff=np.sort(v[y])[-target]
        candidates.append((-int((v>=cutoff).sum()),average_precision_score(y,v),-i,cutoff))
    neg_count,ap,idx,cut=max(candidates)
    w=(weights+[None])[-idx]
    if w is None:
        w=reg.coef_[0]
        cut-=reg.intercept_[0]
    print('chosen',-idx,'reviews',-neg_count,'weights',w,flush=True)
    return dict(weight=w.tolist(),cutoff=float(cut),devAP=float(ap),target=target)

def evaluate(y,old,new):
    out={}
    for mode in ('matched','rate','threshold'):
        n=int((old>=0).sum()) if mode=='matched' else round(len(y)*RATE)
        out[mode]=[metrics(y,v>=0 if mode=='threshold' else ranked(v)<=n) for v in (old,new)]
    return out


def run():
    blocks=batches()
    rows=sum(blocks,[])
    assert len({key(r['words']) for r in rows})==len(rows)
    assert len({r['tweet_id'] for r in rows})==len(rows)
    vec=[vectors(b) for b in blocks]
    enc={k:np.vstack([v[k] for v in vec]) for k in MODELS}
    parts=[np.concatenate([np.load(ROOT/(signature(b)+k+'.npy')) for b in blocks]) for k in MODELS]
    z,x,d,original,old=features(rows,enc,parts)
    event=np.array([r['event'] for r in rows])
    roles=np.array([r['role'] for r in rows])
    train=np.flatnonzero(np.isin(event,list(TRAIN)))
    test=np.isin(event,list(TEST))
    assert not TRAIN & TEST and np.all(roles[train]>=0)
    assert set(event[test])==TEST and np.all(roles[test]>=0)
    oof=np.zeros((len(train),4))
    for a,b in GroupKFold(5).split(train,groups=event[train]):
        i,j=train[a],train[b]
        p=fit(z[i],x[i],d[i],roles[i])
        oof[b]=apply(z[j],x[j],d[j],p)
    config=calibrate(old[train],oof,roles[train]==0,event[train])
    p=fit(z[train],x[train],d[train],roles[train])
    np.savez_compressed(ROOT/'incident.npz',**p,**config)
    scores=apply(z,x,d,p)
    new=np.column_stack((old,scores))@config['weight']-config['cutoff']
    mask=test&(roles<3)
    report=dict(settings=config,training=np.bincount(roles[train]).tolist(),
                testing=np.bincount(roles[test]).tolist(),events={},topics={},
                intent=[measure(roles[mask],s[mask,:3].argmax(1)) for s in (original,scores)])
    urban=np.array(['shooting' in e.lower() or 'explosion' in e.lower() for e in event])
    totals={}
    for e in sorted(TEST):
        m=event==e
        report['events'][e]=evaluate(roles[m]==0,old[m],new[m])
    for group,events in [('all',test),('public',test&urban),('weather_fire',test&~urban)]:
        for mode in ('matched','rate','threshold'):
            pair=[]
            for k in range(2):
                selected=[report['events'][e][mode][k] for e in sorted(set(event[events]))]
                tp,fp,fn,tn=[sum(s[j] for s in selected) for j in ('tp','fp','fn','tn')]
                pair.append(dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn)))
            totals[group+'_'+mode]=pair
    report['totals']=totals
    for e in sorted(TOPICS):
        m=event==e
        report['topics'][e]=[int(m.sum()),int((old[m]>=0).sum()),int((new[m]>=0).sum())]
    (ROOT/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    print(config,report['training'],report['testing'],report['intent'],totals)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
