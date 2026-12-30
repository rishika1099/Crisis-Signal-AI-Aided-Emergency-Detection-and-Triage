"""Out-of-event comparison on identical budgets and development-only cutoffs."""
from collections import Counter
import json
import re
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold,cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler,normalize
from threadpoolctl import threadpool_limits
from crisissignal.models.hard_cache import WORK
from crisissignal.models.mine import fold,FOLDS
from crisissignal.models.context_vectors import attach,vectors,DIR
from crisissignal.models.build import matrix,metrics
from crisissignal.models.tune import corpus,HELD,OUT
from crisissignal.evaluation.compare import ranked
from crisissignal.evaluation.context_study import choose

METHODS=('blend','randomFT','hardBGE','hardE5','hardFT','randomStack','hardStack')
CUES=[
    r'\b(pray|praying|prayers|thoughts|hearts|sending love|stay safe|god bless|solidarity|hope)\b',
    r'\b(donate|donor|donating|donation|donations|fund|fundraiser|fundraising|raised|volunteer|volunteers|proceeds|contribute|relief efforts)\b',
    r'\b(how to|here is how|here s how|ways to|you can help|offering|available|providing|delivering|delivered|collecting|sent)\b',
    r'\b(need|needs|needed|desperate|urgently|urgent|seeking|sos|asap|please|plz|pls|anyone)\b',
    r'\b(trapped|stranded|stuck|running out|without|no water|no food|shortage|missing)\b',
    r'\b(my|we|i|our|me|us)\b',
    r'\b(supplies|food|water|insulin|medicine|shelter|boats?|diapers|fuel|medical|power|help)\b',
]
PATTERNS=[re.compile(p) for p in CUES]


def cues(words):
    text=' '.join(words)
    return [float(bool(pattern.search(text))) for pattern in PATTERNS]


def previous(name,rows,z,ids):
    params=dict(np.load(DIR/(name+'_rerank.npz')))
    x=matrix([rows[i] for i in ids])
    x.data=(1+np.log(x.data))*params['idf'][x.indices]
    x=normalize(x)
    parts=[]
    for k in ('bge','e5'):
        saved=np.load(DIR/(name+'_'+k+'.npz'))
        c=saved['coef']
        d=z[k].shape[1]
        parts.append(normalize(z[k][ids]-saved['center'])@c[:d]+x@c[d:]+saved['bias'])
    return np.mean(parts,axis=0)-params['blend']


def calibrate(name,suffix,x,y,pair_cut):
    n=len(y)
    clf=make_pipeline(StandardScaler(),LogisticRegression(C=.12,max_iter=1000))
    cv=StratifiedKFold(5,shuffle=True,random_state=42)
    dev=cross_val_predict(clf,x[:n],y,cv=cv,method='decision_function')
    cut=choose(y,dev)
    clf.fit(x[:n],y)
    np.savez(WORK/(name+'_'+suffix+'_stack.npz'),pair_cut=pair_cut,mean=clf[0].mean_,scale=clf[0].scale_,
             coef=clf[1].coef_[0],bias=clf[1].intercept_[0]-cut)
    return clf.decision_function(x[n:])-cut


def scores(name,rows,z,dev,test,y):
    ids=np.r_[dev,test]
    old=previous(name,rows,z,ids)
    n=len(dev)
    saved=np.load(DIR/(name+'_scores.npz'))['blend']
    np.testing.assert_allclose(old[n:],saved,atol=1e-5)
    out={'blend':saved}
    features=np.array([cues(rows[i]['words']) for i in ids])
    for kind in ('hard','random'):
        parts=[]
        for key in ('bge','e5'):
            raw=np.load(WORK/(name+'_'+key+'_'+kind+'.npz'))
            all_scores=np.r_[raw['dev'],raw['test']]
            parts.append(all_scores)
            if kind=='hard':
                out['hard'+key.upper()]=raw['test']-choose(y[dev],raw['dev'])
        avg=np.mean(parts,axis=0)
        pair_cut=choose(y[dev],avg[:n])
        out[kind+'FT']=avg[n:]-pair_cut
        x=np.column_stack((old,*parts,features))
        out[kind+'Stack']=calibrate(name,kind,x,y[dev],pair_cut)
    np.savez(WORK/(name+'_scores.npz'),**out)
    return out


def evaluate(rows,ids,y,pred):
    actual=y[ids]
    result={}
    for k,policies in pred.items():
        result[k]={}
        for mode,flags in policies.items():
            stats=metrics(actual,flags)
            baseline=pred['blend'][mode]
            stats['lost']=int((baseline&~flags&(actual==1)).sum())
            stats['added']=int((~baseline&flags&(actual==1)).sum())
            stats['errors']=dict(Counter(rows[i]['label'] for i in ids[flags&(actual==0)]))
            result[k][mode]=stats
    return result


def reviews_at_recall(y,scores,hits):
    """Retrospective ranking diagnostic only. Do not export a cutoff."""
    if hits==0:
        return 0
    ordered=np.argsort(-scores,kind='stable')
    cumulative=np.cumsum(y[ordered])
    boundary=scores[ordered[np.searchsorted(cumulative,hits)]]
    return int((scores>=boundary).sum())


def run():
    rows,*sizes=corpus()
    attach(rows)
    z=vectors(rows)
    y=np.array([r['y'] for r in rows])
    old=json.loads((OUT/'report.json').read_text())
    report={}
    diagnostic={}
    combined=[]
    for held in FOLDS:
        name=held or 'expanded'
        _,dev,test=fold(rows,sizes,held)
        raw=scores(name,rows,z,dev,test,y)
        pred={}
        for k,v in raw.items():
            flags=dict(threshold=v>=0)
            for mode,limit in [('matched','workload'),('fixed','budget')]:
                if held=='joint':
                    keep=np.zeros(len(test),bool)
                    for event in HELD:
                        mask=np.array([rows[i]['event']==event for i in test])
                        keep[mask]=ranked(v[mask])<=old[event][limit]
                else:
                    keep=ranked(v)<=old[name][limit]
                flags[mode]=keep
            pred[k]=flags
        report[name]=evaluate(rows,test,y,pred)
        if held in HELD:
            target=report[name]['blend']['threshold']['tp']
            diagnostic[name]=dict(hits=target,counts={m:reviews_at_recall(y[test],v,target)
                                                    for m,v in raw.items()})
        if held in HELD:
            combined.append((test,pred))
    pooled={k:{mode:np.concatenate([p[k][mode] for _,p in combined])
               for mode in ('matched','fixed','threshold')} for k in METHODS}
    report['unseen']=evaluate(rows,np.concatenate([ids for ids,_ in combined]),y,pooled)
    (WORK/'equal_recall.json').write_text(json.dumps(diagnostic))
    (WORK/'benchmark.json').write_text(json.dumps(report,allow_nan=False))
    for e,r in report.items():
        print(e,[(k,r[k]['matched']['tp'],r[k]['threshold']['tp'],r[k]['threshold']['fp']) for k in METHODS])


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
