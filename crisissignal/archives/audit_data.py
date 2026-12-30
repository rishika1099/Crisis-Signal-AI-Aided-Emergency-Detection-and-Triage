"""Reconstruct historical predictions and freeze additional event splits locally."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
from crisissignal.evaluation.incident_confirm import extract,CONFIRM,corpus,batches,ROOT,vectors,MODELS,signature,finetuned
from crisissignal.archives.trec_data import load,TRAIN,TEST,key
from crisissignal.models.incident_train import features,apply

FRESH={'trecisSB20191010saddleridgewildfire2019','trecisCB20200210mideasttornadoesday2al2020',
       'tropicalStormCristobal2020'}
LINK={'2013_la_airport-shootings':'laAirportShooting2013','2013_boston_bombings':'bostonBombings2013',
      '2013_west-texas_explosion':'westTexasExplosion2013'}


def cache(blocks,name):
    rows=sum(blocks,[])
    assert len(set(key(r['words']) for r in rows))==len(rows)
    labels={}
    for archive in ('labels.gz','test.gz'):
        for e in load(archive):
            for t in e['tweets']:
                labels.setdefault((e['eventid'],str(t['postID'])),t['postCategories'])
    for r in rows:
        r['tags']=labels.get((LINK.get(r['event'],r['event']),r['tweet_id']),[])
    vec=[]
    parts=[]
    for b in blocks:
        vec.append(vectors(b))
        pair=[]
        for k in MODELS:
            path=ROOT/(signature(b)+k+'.npy')
            if not path.exists():
                np.save(path,finetuned([r['text'] for r in b],k,'expanded'))
            pair.append(np.load(path))
        parts.append(pair)
    enc={k:np.vstack([v[k] for v in vec]) for k in MODELS}
    z,x,d,_,old=features(rows,enc,np.hstack(parts))
    with np.load(ROOT/'incident.npz') as p:
        scores=apply(z,x,d,p)
        baseline=np.column_stack((old,scores))@p['weight']-p['cutoff']
    np.savez(ROOT/(name+'.npz'),z=z,old=old,base=baseline,scores=scores)
    (ROOT/(name+'.json')).write_text(json.dumps(rows))
    print(name,len(rows),flush=True)


def prepare():
    assert FRESH.isdisjoint(TRAIN|TEST|CONFIRM)
    blocks=batches()
    existing=sum(blocks,[])+corpus()[0]
    earlier=extract(existing,CONFIRM)
    cache(blocks+[earlier],'archive')
    existing+=earlier
    new=extract(existing,FRESH)+extract(existing,FRESH,'labels.gz')
    assert {r['event'] for r in new}==FRESH
    cache([new],'fresh')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        prepare()
