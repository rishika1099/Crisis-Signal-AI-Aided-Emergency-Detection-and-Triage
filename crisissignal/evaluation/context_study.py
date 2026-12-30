"""Evaluate contextual encoders with and without unlabeled historical evidence."""
import hashlib
import json
import numpy as np
from scipy.sparse import hstack,csr_matrix
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold,cross_val_predict
from sklearn.metrics import average_precision_score,precision_recall_curve
from threadpoolctl import threadpool_limits
from crisissignal.models.build import BASE,metrics,matrix
from crisissignal.models.tune import corpus,HELD,OUT,split
from crisissignal.evaluation.compare import ranked
from crisissignal.evaluation.benchmark import interval
from crisissignal.models.context_vectors import attach,vectors,DIR
from crisissignal.network.corroborate import retrieve,signals

NAMES=('bge','e5','blend','evidence')
MIN_RECALL=.55


def choose(y,s):
    p,r,t=precision_recall_curve(y,s)
    n=len(y)-np.searchsorted(np.sort(s),t)
    lower,_=interval(p[:-1],n)
    i=np.argmax(np.where(r[:-1]>=MIN_RECALL,lower,-1))
    return float(t[i])


def context_scores(raw,z,train,eval_ids,y,tag):
    center=z[train].mean(0)
    dense=normalize(z-center)
    x=hstack([csr_matrix(dense),raw],format='csr')
    clf=LinearSVC(C=1,class_weight='balanced',dual=True,max_iter=3000,random_state=42)
    clf.fit(x[train],y[train])
    np.savez_compressed(DIR/(tag+'.npz'),center=center,coef=clf.coef_[0],bias=clf.intercept_[0])
    return clf.decision_function(x[eval_ids])


def prior_features(ids,observed,scores):
    def one(i):
        obs=observed[i]
        prior=[scores[m['row']] for m in obs['matches']]
        return [scores[i]]+signals(obs)+[max(prior,default=0),sum(prior)/max(1,len(prior))]
    return np.array([one(i) for i in ids])


def fit_fold(rows,sizes,z,terms,held,y,partition=split):
    name=held or 'expanded'
    train,dev,test=partition(rows,sizes,held)
    ids=np.r_[dev,test]
    tf=TfidfTransformer(sublinear_tf=True)
    x=tf.fit(terms[train]).transform(terms)
    raw={k:context_scores(x,z[k],train,ids,y,name+'_'+k) for k in ('bge','e5')}
    raw['blend']=(raw['e5']+raw['bge'])/2
    # No development or test labels enter retrieval. Partitions cannot cross.
    joint=np.hstack((z['bge'],z['e5']))/np.sqrt(2.)
    observed={**retrieve(rows,joint,dev),**retrieve(rows,joint,test)}
    features=prior_features(ids,observed,dict(zip(ids,raw['blend'])))
    reranker=LogisticRegression(C=.2,max_iter=1000)
    cv=StratifiedKFold(5,shuffle=True,random_state=42)
    oof=cross_val_predict(reranker,features[:len(dev)],y[dev],cv=cv,method='decision_function')
    reranker.fit(features[:len(dev)],y[dev])
    raw['evidence']=np.r_[oof,reranker.decision_function(features[len(dev):])]
    cuts={k:choose(y[dev],s[:len(dev)]) for k,s in raw.items()}
    np.savez_compressed(DIR/(name+'_rerank.npz'),coef=reranker.coef_[0],bias=reranker.intercept_[0],
                        idf=tf.idf_,**cuts)
    results={k:s[len(dev):]-cuts[k] for k,s in raw.items()}
    np.savez(DIR/(name+'_scores.npz'),**results)
    # Store only offsets within the same review batch. No public handles or text.
    offsets={int(i):j for j,i in enumerate(test)}
    cases=[]
    ranks={k:ranked(v) for k,v in results.items()}
    for i in test:
        item=observed[i]
        for m in item['matches']:
            m['row']=offsets[m['row']]
        j=offsets[i]
        cases.append(dict(item,score=float(results['evidence'][j]),rank=int(ranks['evidence'][j]),
                          blend=float(results['blend'][j]),blendRank=int(ranks['blend'][j])))
    (DIR/(name+'_cases.json')).write_text(json.dumps(cases,allow_nan=False))
    print(name,len(test),'with matches',sum(bool(i['matches']) for i in cases),flush=True)


def aggregate(rows,sizes):
    original=json.loads((OUT/'report.json').read_text())
    report={}
    pooled={k:[] for k in NAMES}
    truth=[]
    for held in [None,*HELD]:
        name=held or 'expanded'
        idx=split(rows,sizes,held)[2]
        y=np.array([rows[i]['y'] for i in idx])
        scores=np.load(DIR/(name+'_scores.npz'))
        cases=json.loads((DIR/(name+'_cases.json')).read_text())
        record={'coverage':sum(bool(c['matches']) for c in cases),
                'local':sum(any(m['local'] for m in c['matches']) for c in cases)}
        for k in NAMES:
            s=scores[k]
            ranks=ranked(s)
            flags={'matched':ranks<=original[name]['workload'],'fixed':ranks<=original[name]['budget'],
                   'threshold':s>=0}
            record[k]={mode:metrics(y,f) for mode,f in flags.items()}
            record[k]['ap']=float(average_precision_score(y,s))
            if held:
                pooled[k].append(flags)
        if held:
            truth.extend(y)
        report[name]=record
    pooled_result={key:sum(report[e][key] for e in HELD) for key in ('coverage','local')}
    for k,folds in pooled.items():
        pooled_result[k]={mode:metrics(truth,np.concatenate([fold[mode] for fold in folds]))
                          for mode in ('matched','fixed','threshold')}
    report['unseen']=pooled_result
    (DIR/'results.json').write_text(json.dumps(report,allow_nan=False))
    for e,r in report.items():
        print(e,r['coverage'],r['local'],[(k,r[k]['matched']['tp'],r[k]['threshold']['tp'],r[k]['threshold']['fp']) for k in NAMES])


if __name__=='__main__':
    import sys
    with threadpool_limits(limits=1):
        rows,*sizes=corpus()
        if '--report' not in sys.argv:
            attach(rows)
            z=vectors(rows)
            terms=matrix(rows)
            y=np.array([r['y'] for r in rows])
            for held in [*HELD,None]:
                fit_fold(rows,sizes,z,terms,held,y)
        aggregate(rows,sizes)
