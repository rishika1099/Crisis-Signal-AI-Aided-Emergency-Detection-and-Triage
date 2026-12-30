"""Select an evidence policy on development data, then replay on unseen events."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
from crisissignal.triage.request_rank import read,rank_batch,counts,ROOT,CONFIRM,inputs
from crisissignal.triage.context_rank import score,priority,NEW,REPEAT
from crisissignal.archives.fetch_calls import DATA
from crisissignal.network.incident_groups import graph,signals
from crisissignal.archives.colorado import EVENTS
from crisissignal.archives.unseen_requests import APRIL


def features(rows,b,z,s):
    with np.load(ROOT/'rerank.npz') as p:
        old=inputs(rows,b,z,s)@p['weight']+p['bias']
    with np.load(ROOT/'context_rank.npz') as p:
        context=priority(rows,old,score(rows,b,z,s,p))
    groups=graph(rows,z)
    X=signals(groups,json.loads((DATA/'forms.json').read_text()))
    return old,context,groups,X


def train(b,context,X,y):
    # Rank bonuses never require a second report. Tune on the prior three events.
    choices=[]
    for form in (0,.5,1,2):
        for support in (0,.25,.5,1):
            w=np.array([form,support,support,support,-support])
            v=context+X@w
            keep=rank_batch(b,v)
            choices.append((int(y[keep].sum()),-form,-support))
    hits,f,c=max(choices)
    return np.array([-f,-c,-c,-c,c])


def policy(context,x,w):
    return context+x@w


def risks(z):
    # Columns 0 through 2 correspond to Irrelevant, ServiceAvailable and Volunteer.
    with np.load(ROOT/'context_rank.npz') as p:
        aux=p['aux'][:3]
    return z@aux[:,1:].T+aux[:,0]


def summarize(rows,b,z,s,w=None,prepared=None):
    old,context,groups,X=features(rows,b,z,s) if prepared is None else prepared
    y=np.array([r['role']==0 for r in rows])
    if w is None:
        w=train(b,context,X,y)
        chosen=rank_batch(b,policy(context,X,w))
        limits=risks(z)[chosen&y].max(axis=0)
        np.savez(ROOT/'incident_policy.npz',weights=w,limits=limits)
    v=policy(context,X,w)
    out=dict(rows=len(y),linked=sum(bool(g['prior']) for g in groups),
             known_sources=sum(g['known'] for g in groups),
             groups=len({g['root'] for g in groups}))
    for k,values in [('previous',old),('context',context),('forms',context+X[:,0]*w[0]),
                     ('combined',v)]:
        keep=rank_batch(b,values)
        out[k]=counts(y,keep)
    with np.load(ROOT/'incident_policy.npz') as p:
        screen=(risks(z)<=p['limits']+1e-6).all(axis=1)
    out['screened']=counts(y,rank_batch(b,v)&screen)
    out['support_trial']=counts(y,rank_batch(b,v+X@np.array([0,.5,.5,.5,-.5])))
    out['support_changes']=int((rank_batch(b,v)!=rank_batch(b,context+X[:,0]*w[0])).sum())
    # Retain matched candidates in the queue, collapse their alert cards only.
    keep=rank_batch(b,v)
    roots={groups[i]['root'] for i in np.flatnonzero(keep)}
    out['cards']=len(roots)
    out['positive_cards']=len({groups[i]['root'] for i in np.flatnonzero(keep&y)})
    return out,w


def batch(name,events):
    r,b,z,s=read(name)
    mask=np.array([a['event'] in events for a in r])
    rows=[a for a,use in zip(r,mask) if use]
    assert {a['event'] for a in rows}==events
    return rows,b[mask],z[mask],s[mask]


def safety_check(w):
    from crisissignal.evaluation.rank_benchmark import PUBLIC
    from crisissignal.triage.request_rank import select,TEST,FRESH
    from crisissignal.triage.context_rank import train as fit_ranker,design
    r,b,z,s=read('archive')
    more,m,v,t=read('fresh')
    r+=more
    b,z,s=np.r_[b,m],np.vstack((z,v)),np.vstack((s,t))
    events=np.array([i['event'] for i in r])
    y=np.array([i['role']==0 for i in r])
    with np.load(ROOT/'context_rank.npz') as p:
        x=design(r,b,z,s,p['aux'])
    core=inputs(r,b,z,s)
    i=np.isin(events,list(TEST-PUBLIC))
    q=select(core[i],y[i],events[i])
    j=np.isin(events,list((TEST|FRESH)-PUBLIC))
    u=fit_ranker(x[j],y[j],events[j])
    mask=np.isin(events,list(PUBLIC))
    rows=[a for a,keep in zip(r,mask) if keep]
    old=core[mask]@q['weight']+q['bias']
    context=priority(rows,old,x[mask]@u['weight']+u['bias'])
    groups=graph(rows,z[mask])
    X=signals(groups,json.loads((DATA/'forms.json').read_text()))
    return summarize(rows,b[mask],z[mask],s[mask],w,(old,context,groups,X))[0]


def run():
    report={}
    report['development'],w=summarize(*batch('archive',CONFIRM))
    print('weights',w,flush=True)
    report['weights']=w.tolist()
    report['previous_holdout'],_=summarize(*batch('holdout',NEW),w)
    report['additional_public'],_=summarize(*batch('holdout',REPEAT),w)
    a=read('april')
    c=read('colorado')
    combined=(a[0]+c[0],np.r_[a[1],c[1]],np.vstack((a[2],c[2])),np.vstack((a[3],c[3])))
    report['unseen'],_=summarize(*combined,w)
    report[APRIL],_=summarize(*a,w)
    for e in sorted(EVENTS.values()):
        report[e],_=summarize(*batch('colorado',{e}),w)
    report['public_diagnostic']=safety_check(w)
    (ROOT/'evidence_eval.json').write_text(json.dumps(report,indent=2)+'\n')
    for k,r in report.items():
        if k!='weights':print(k,r)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
