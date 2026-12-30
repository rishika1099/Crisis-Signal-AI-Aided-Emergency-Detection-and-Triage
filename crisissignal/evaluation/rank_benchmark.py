"""Compare queue membership using unchanged, label-independent budgets."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
from crisissignal.triage.context_rank import (ROOT, TEST, FRESH, CONFIRM, NEW, REPEAT, read, inputs,
                          design, train, evaluate, priority, relevance)
from crisissignal.triage.request_rank import select, rank_batch, counts
from crisissignal.archives.trec_data import key

PUBLIC={e for e in TEST|CONFIRM if 'shooting' in e.lower() or 'explosion' in e.lower()}


def run():
    p=dict(np.load(ROOT/'context_rank.npz'))
    prior=dict(np.load(ROOT/'rerank.npz'))
    rows,b,z,s=read('archive')
    for name in ('fresh','holdout'):
        more,m,v,t=read(name)
        rows+=more
        b,z,s=np.r_[b,m],np.vstack((z,v)),np.vstack((s,t))
    assert len(set(r['tweet_id'] for r in rows))==len(rows)
    assert len(set(key(r['words']) for r in rows))==len(rows)
    e=np.array([r['event'] for r in rows])
    y=np.array([r['role']==0 for r in rows])
    x=design(rows,b,z,s,p['aux'])
    prev=x[:,:len(prior['weight'])]
    old=prev@prior['weight']+prior['bias']
    new=priority(rows,old,x@p['weight']+p['bias'])
    # The minimum score preserving all development queue hits, locked for other batches.
    dev=np.isin(e,list(CONFIRM))
    keep=rank_batch(b[dev],new[dev])
    cutoff=float(np.min(new[dev][keep & y[dev]]))
    rel=relevance(z,p['aux'])
    floor=float(np.min(rel[dev][keep & y[dev]]))
    np.savez(ROOT/'queue_policy.npz',cutoff=cutoff,floor=floor)
    report={}
    def batch(label,events):
        i=np.isin(e,list(events))
        assert set(e[i])==events
        r=evaluate(y[i],b[i],old[i],new[i])
        mask=rank_batch(b[i],new[i]) & (new[i]>=cutoff)
        r['screened']=counts(y[i],mask)
        r['relevant']=counts(y[i],rank_batch(b[i],new[i]) & (rel[i]>=floor))
        report[label]=r
        print(label,r,flush=True)
    batch('previous',CONFIRM)
    batch('new',NEW)
    batch('extra_messages',REPEAT)
    for name in sorted(CONFIRM|NEW|REPEAT):
        batch(name,{name})
    # The original eight include shootings. Refit both rankers without
    # any of the six diagnostic shooting or explosion collections.
    i=np.isin(e,list(TEST-PUBLIC))
    q=select(prev[i],y[i],e[i])
    old=prev@q['weight']+q['bias']
    j=np.isin(e,list((TEST|FRESH)-PUBLIC))
    u=train(x[j],y[j],e[j])
    new=priority(rows,old,x@u['weight']+u['bias'])
    batch('public',PUBLIC)
    for name in sorted(PUBLIC):
        batch(name,{name})
    (ROOT/'context_eval.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
