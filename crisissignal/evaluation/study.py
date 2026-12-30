"""Development-selected precision with an explicit recall floor."""
import json
import hashlib
import numpy as np
from scipy.sparse import csr_matrix,hstack
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import average_precision_score,precision_recall_curve
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits
from crisissignal.models.build import ROOT,BASE,EVENTS,load,metrics,matrix
from crisissignal.evaluation.benchmark import interval
from crisissignal.models.encoder import embeddings
from crisissignal.network.evidence import inspect,numeric,time_ms

# Above both historical recall baselines, with a buffer for sampling variability.
FLOOR=.45

def choose(y,scores):
    p,r,t=precision_recall_curve(y,scores)
    n=len(scores)-np.searchsorted(np.sort(scores),t)
    lower,_=interval(p[:-1],n)
    best=np.argmax(np.where(r[:-1]>=FLOOR,lower,-1))
    return float(lower[best]),float(t[best])


def evaluate(batches,features,indices,kind):
    train,dev,test=indices
    y=features['labels']
    z=features['vectors']
    social=features['social']
    tf=TfidfTransformer(sublinear_tf=True)
    x=tf.fit(features['terms'][train]).transform(features['terms'])
    best=None
    for lexical in ([0.] if kind=='transformer' else [.5,1.5]):
        parts=[csr_matrix(z)]
        if lexical:
            parts.append(x*lexical)
        if kind=='network':
            parts.append(csr_matrix(social*.12))
        a=hstack(parts,format='csr')
        for cost in (.1,1):
            clf=LinearSVC(C=cost,class_weight='balanced',random_state=42,dual=True,max_iter=2000)
            clf.fit(a[train],y[train])
            val=clf.decision_function(a[dev])
            lower,cut=choose(y[dev],val)
            if best is None or lower>best[0]:
                best=(lower,cut,clf,a,lexical,metrics(y[dev],val>=cut))
    _,cut,clf,a,lexical,devscore=best
    scores=clf.decision_function(a[test])-cut
    result=metrics(y[test],scores>=0)
    result.update(ap=float(average_precision_score(y[test],scores)) if y[test].any() else None,
                  development=devscore,cost=clf.C,lexical=lexical,threshold=cut)
    return result,scores


def ranking(labels,scores,limit):
    order=np.argsort(-scores,kind='stable')
    ranks=np.empty(len(labels),int)
    ranks[order]=np.arange(1,len(labels)+1)
    return metrics(labels,ranks<=limit),ranks


def run():
    batches=load()
    rows=sum(batches,[])
    z=embeddings(rows)
    indices=np.split(np.arange(len(rows)),np.cumsum(list(map(len,batches)))[:-1])
    observations=sum((inspect(batch,z[idx]) for batch,idx in zip(batches,indices)),[])
    features=dict(labels=np.array([r['y'] for r in rows]),terms=matrix(rows),vectors=z,
                  social=np.array(list(map(numeric,observations))))
    old=np.load(BASE/'reference.npy')
    labels=features['labels'][indices[-1]]
    limit=int((old>=0).sum())
    report=dict(limit=limit,baseline=metrics(labels,old>=0))
    for kind in ('transformer','hybrid','network'):
        stats,scores=evaluate(batches,features,indices,kind)
        stats['fixed'],ranks=ranking(labels,scores,limit)
        report[kind]=stats
        if kind=='hybrid':
            word_ranks=ranks.copy()
            word_scores=scores.copy()
        stats['previous_hits_lost']=int(((old>=0)&(ranks>limit)&(labels==1)).sum())
        print(kind,stats,flush=True)
        if kind=='network':
            np.save(BASE/'study_scores.npy',scores)
    report['transfer']=[]
    holdout=np.empty(len(labels))
    for event in EVENTS:
        idx=[np.array([i for i in subset if (rows[i]['event']==event)==(k==2)])
             for k,subset in enumerate(indices)]
        stats,held=evaluate(batches,features,idx,'network')
        holdout[idx[2]-indices[2][0]]=held
        report['transfer'].append(stats)
        print(event,stats['tp'],stats['fp'],stats['fn'],flush=True)
    report['held_fixed'],_=ranking(labels,holdout,limit)
    report['held']=metrics(labels,holdout>=0)
    # Map only unmodified official test files to the precomputed results.
    report['files']={}
    for event in EVENTS:
        raw=(BASE/event/'test.json').read_bytes()
        key=hashlib.sha256(raw).hexdigest()
        report['files'][key]=[dict(observations[i],margin=float(scores[k]),rank=int(ranks[k]),wordRank=int(word_ranks[k]),wordMargin=float(word_scores[k]),
                                   time=time_ms(rows[i])) for k,i in enumerate(indices[-1])
                              if rows[i]['event']==event]
        assert len(report['files'][key])==len(json.loads(raw))
    print('Fixed budget:',[(name, report[name]['fixed']['tp']) for name in ('transformer','hybrid','network')],report['held_fixed'])
    (BASE/'study.json').write_text(json.dumps(report,allow_nan=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
