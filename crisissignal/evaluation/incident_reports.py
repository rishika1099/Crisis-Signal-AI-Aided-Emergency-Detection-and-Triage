"""Separate emerging threat and new development reports from requests for help."""
import json
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from crisissignal.models.build import matrix,metrics,threshold
from crisissignal.models.context_vectors import vectors
from crisissignal.models.incident_train import fit,apply
from crisissignal.archives.trec_data import load,TRAIN,TEST,ROOT
from crisissignal.archives.urban import batches


def train():
    labels={}
    for file,events in [('labels.gz',TRAIN|TEST),('test.gz',TEST)]:
        for event in load(file):
            if event['eventid'] not in events:continue
            for row in event['tweets']:
                labels[event['eventid'],str(row['postID'])]=bool(
                    {'EmergingThreats','NewSubEvent'} & set(row['postCategories']))
    blocks=batches()[:3]
    rows=sum(blocks,[])
    z=np.vstack([np.hstack(list(vectors(b).values())) for b in blocks])
    x=matrix(rows)
    d=np.zeros((len(rows),1))
    y=np.array([labels[r['event'],r['tweet_id']] for r in rows])
    event=np.array([r['event'] for r in rows])
    train=np.flatnonzero(np.isin(event,list(TRAIN)))
    scores=np.zeros(len(train))
    for a,b in GroupKFold(5).split(train,groups=event[train]):
        i,j=train[a],train[b]
        model=fit(z[i],x[i],d[i],y[i])
        scores[b]=apply(z[j],x[j],d[j],model).ravel()
    cutoff=float(threshold(y[train],scores))
    p=fit(z[train],x[train],d[train],y[train])
    np.savez_compressed(ROOT/'reports.npz',cutoff=cutoff,**p)
    v=apply(z,x,d,p).ravel()-cutoff
    groups={e:event==e for e in sorted(TEST)}
    groups['total']=np.isin(event,list(TEST))
    groups['shootings_and_explosions']=groups['total']&np.array([
        'shooting' in e.lower() or 'explosion' in e.lower() for e in event])
    summary={e:metrics(y[m],v[m]>=0) for e,m in groups.items()}
    summary['average_precision']=float(average_precision_score(y[groups['total']],v[groups['total']]))
    (ROOT/'reports.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        train()
