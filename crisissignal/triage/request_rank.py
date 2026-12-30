"""Fit request ranking on archived event folds without using evaluation tags as inputs."""
import json
import re
from collections import Counter
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from crisissignal.archives.audit_data import FRESH,CONFIRM,TEST,LINK,ROOT
from crisissignal.archives.trec_data import role
from crisissignal.evaluation.compare import ranked

# These are text features, never exclusions or automatic alerts.
PATTERNS=[
    r'request|requests|requested|requesting|send|dispatch|respond',
    r'medic|medics|ambulances?|ems|police|firefighters?|engines?|strike team|rescuers?|paramedics?|units?',
    r'trapped|stranded|stuck|missing|blocked in|cannot leave|can t get out|pinned|unconscious',
    r'evacuat\w*|rescue|shelter|transport|lift|rides?|trains?|bus|pickup|pick up',
    r'without|running out|shortage|no power|no water|outage|restore|no electricity',
    r'power|electricity|medicine|water|food|supplies|fuel|oxygen|insulin|housing',
    r'i|me|my|we|us|our',
    r'need|needs|needed|help|please|plz',
    r'anyone|can someone|where can|how can|can you|does anyone|when will|what time',
    r'available|offering|i can|we can|if you need|if anyone needs|willing to|free',
    r'volunteers?|volunteering|fundrais\w*|donate|donations?|proceeds',
    r'prayers?|sorry|thoughts|hope|wishing|thanks?|thank you',
    r'policy|vote|law|legislation|politics|control|congress|president|government|ban|reform',
    r'urgent|urgently|emergency|immediately|asap|sos|now',
    r'road|rd|street|st|ave|avenue|blvd|intersection|highway|hwy|block|near|station|mile',
    r'explosion|shooting|shot|gunshots?|fire|flood\w*|tornado|storm|injured|wounded|crash',
]
RX=[re.compile(r'\b(?:'+p+r')\b') for p in PATTERNS]


def cues(rows):
    signals=[]
    for r in rows:
        s=' '.join(r['words'])
        v=[int(bool(rx.search(s))) for rx in RX]
        signals.append(v+[v[0]*v[1],v[6]*v[7],v[7]*max(v[1:6]),v[8]*v[3],
                          int('?' in r['text']),int('#' in r['text']),
                          int(bool(re.search(r'\d',r['text']))),min(1,len(r['words'])/30)])
    return np.asarray(signals,float)


def read(name):
    rows=json.loads((ROOT/(name+'.json')).read_text())
    with np.load(ROOT/(name+'.npz')) as p:
        return rows,p['base'],p['z'],p['scores']


def inputs(rows,base,z,scores):
    return np.column_stack((base,scores,cues(rows),z))


def model(x,y,scale):
    # Normalize pretrained vectors as a block, avoid fitting a vocabulary on held-out text.
    weights=np.ones(x.shape[1])
    weights[-768:]=scale
    reg=LogisticRegression(C=.6,max_iter=500).fit(x*weights,y)
    return reg.coef_[0]*weights,float(reg.intercept_[0])


def select(x,y,groups):
    base=x[:,0]
    target=int(y[base>=0].sum())
    if target==0:raise ValueError('Calibration needs at least one baseline hit')
    choices=[]
    for scale in (0,2,5):
        oof=np.empty(len(x))
        for a,b in LeaveOneGroupOut().split(x,y,groups):
            w,bias=model(x[a],y[a],scale)
            oof[b]=x[b]@w+bias
        for alpha in (.0,.25,.5,.75,1.):
            v=(1-alpha)*base+alpha*oof
            cut=np.sort(v[y])[-target]
            choices.append((-int((v>=cut).sum()),float(average_precision_score(y,v)),
                            -alpha,-scale,float(cut)))
    n,ap,a,s,cut=max(choices)
    w,bias=model(x,y,-s)
    w*=-a
    w[0]+=1+a
    return dict(weight=w,bias=-a*bias-cut,scale=-s,alpha=-a,target=target,devReviews=-n)


def counts(y,flag):
    return dict(tp=int((y&flag).sum()),fp=int((~y&flag).sum()),
                fn=int((y&~flag).sum()),tn=int((~y&~flag).sum()))


def rank_batch(base,new):
    """Keep the previous workload for this batch. Break exact ties by input order."""
    if len(base)!=len(new) or not np.isfinite(base).all() or not np.isfinite(new).all():
        raise ValueError('Expected matching finite scores')
    return ranked(new)<=int((base>=0).sum())


def summarize(rows,y,base,new):
    pair=[base>=0,new>=0]
    matched=rank_batch(base,new)
    result={'previous':counts(y,pair[0]),'candidate':counts(y,pair[1]),'matched':counts(y,matched)}
    for name,flag in zip(('previous','candidate','matched'),[*pair,matched]):
        for suffix,mask in [('false',flag&~y),('missed',~flag&y)]:
            result[name+'_'+suffix]=dict(Counter(t for i in np.flatnonzero(mask) for t in rows[i]['tags']))
    result['matched_gained']=int((y&~pair[0]&matched).sum())
    result['matched_lost']=int((y&pair[0]&~matched).sum())
    result['gained']=int((y&~pair[0]&pair[1]).sum())
    result['lost']=int((y&pair[0]&~pair[1]).sum())
    return result


def run():
    rows,base,z,scores=read('archive')
    event=np.array([r['event'] for r in rows])
    y=np.array([r['role']==0 for r in rows])
    x=inputs(rows,base,z,scores)
    dev=np.isin(event,list(TEST))
    p=select(x[dev],y[dev],event[dev])
    np.savez(ROOT/'rerank.npz',**p)
    print({k:v for k,v in p.items() if k!='weight'},flush=True)
    # Nested out-of-event evaluation for the eight diagnostic collections.
    new=x@p['weight']+p['bias']
    for e in sorted(TEST):
        i=dev&(event!=e)
        q=select(x[i],y[i],event[i])
        new[event==e]=x[event==e]@q['weight']+q['bias']
    more,b,z,scores=read('fresh')
    assert set(event).isdisjoint(FRESH)
    assert {r['tweet_id'] for r in more}.isdisjoint(r['tweet_id'] for r in rows)
    new=np.r_[new,inputs(more,b,z,scores)@p['weight']+p['bias']]
    base=np.r_[base,b]
    rows+=more
    for r in rows:
        if r['event'] in LINK and r['tags']:
            r['role']=role(r['tags'])
    event=np.array([r['event'] for r in rows])
    y=np.array([r['role']==0 for r in rows])
    report={}
    public={e for e in TEST|CONFIRM if 'shooting' in e.lower() or 'explosion' in e.lower()}
    groups=dict(diagnostic=TEST,previous_check=CONFIRM,fresh=FRESH,public=public,linked=set(LINK))
    for name,events in list(groups.items())+[(e,{e}) for e in sorted(TEST|CONFIRM|FRESH|set(LINK))]:
        idx=np.flatnonzero(np.isin(event,list(events))&np.array([r['role']>=0 for r in rows]))
        result=summarize([rows[i] for i in idx],y[idx],base[idx],new[idx])
        report[name]=result
        print(name,[(result[k]['tp'],result[k]['fp'],result[k]['fn']) for k in ('previous','candidate','matched')])
    (ROOT/'errors.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
