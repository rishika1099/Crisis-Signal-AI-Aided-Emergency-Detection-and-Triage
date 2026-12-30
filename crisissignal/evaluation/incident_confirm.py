"""Run the frozen ranker on additional events never used during development."""
import json
import re
import numpy as np
from threadpoolctl import threadpool_limits
from crisissignal.models.build import tokens
from crisissignal.archives.trec_data import ROOT,load,role,key,TRAIN,TEST
from crisissignal.archives.urban import batches
from crisissignal.models.tune import corpus
from crisissignal.models.incident_train import features,apply,evaluate
from crisissignal.models.context_vectors import vectors,MODELS,signature
from crisissignal.triage.predict_hard import finetuned

CONFIRM={'trecisSB2018pittsburghsynagogueshooting','trecisSB20171207lilacwildfire2017',
         'trecisCB20200506tnderecho2020'}


def extract(existing,events,archive='test.gz'):
    ids={str(r['tweet_id']) for r in existing}
    seen={key(r['words']) for r in existing}
    rows=[]
    for event in load(archive):
        if event['eventid'] not in events:continue
        for r in event['tweets']:
            text=r.get('postText') or ''
            words=tokens(text)
            uid=str(r['postID'])
            if not key(words) or key(words) in seen or uid in ids:continue
            ids.add(uid)
            seen.add(key(words))
            rows.append(dict(words=words,text=re.sub(r'https?://\S+|@[a-zA-Z0-9_]+',' ',text).strip(),
                             tweet_id=uid,event=event['eventid'],role=role(r['postCategories'])))
    return rows


def confirm():
    assert CONFIRM.isdisjoint(TRAIN|TEST)
    rows=extract(sum(batches(),[])+corpus()[0],CONFIRM)
    enc=vectors(rows)
    parts=[]
    for k in MODELS:
        path=ROOT/(signature(rows)+k+'.npy')
        if not path.exists():
            np.save(path,finetuned([r['text'] for r in rows],k,'expanded'))
        parts.append(np.load(path))
    z,x,d,_,old=features(rows,enc,parts)
    with np.load(ROOT/'incident.npz') as p:
        new=np.column_stack((old,apply(z,x,d,p)))@p['weight']-p['cutoff']
    y=np.array([r['role']==0 for r in rows])
    result={}
    for e in sorted(CONFIRM):
        mask=np.array([r['event']==e for r in rows])
        assert mask.any()
        result[e]=evaluate(y[mask],old[mask],new[mask])
        print(e,result[e]['threshold'])
    (ROOT/'confirmation.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        confirm()
