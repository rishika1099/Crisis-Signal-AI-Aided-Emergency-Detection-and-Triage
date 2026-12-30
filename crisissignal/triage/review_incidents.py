"""Group a JSON batch of archived posts and return only local row references and scores."""
import json
import re
import sys
from contextlib import redirect_stdout
import numpy as np
from crisissignal.models.build import tokens
from crisissignal.evaluation.compare import ranked
from crisissignal.models.context_vectors import MODELS,encode
from crisissignal.triage.predict_hard import finetuned
from crisissignal.models.incident_train import features as encode_features,apply
from crisissignal.evaluation.evidence_benchmark import features,policy,risks,ROOT
from crisissignal.triage.request_rank import rank_batch


def parse(items):
    if not isinstance(items,list):
        raise ValueError('Expected an array of archived posts')
    seen=set()
    rows=[]
    for item in items:
        if not isinstance(item,dict) or not isinstance(item.get('text'),str):
            raise ValueError('Each item needs text')
        uid=str(item.get('tweet_id',''))
        event=item.get('event')
        if not uid.isdecimal() or not 0<int(uid)<2**63 or uid!=str(int(uid)) or uid in seen:
            raise ValueError('Expected unique decimal tweet IDs')
        if not isinstance(event,str) or not event.strip():
            raise ValueError('Missing event')
        seen.add(uid)
        raw=item['text']
        words=tokens(raw)
        if not words:raise ValueError('Missing usable words')
        author=item.get('author_id')
        rows.append(dict(event=event,tweet_id=uid,words=words,
                         author_id=str(author) if author else None,
                         text=re.sub(r'https?://\S+|@[a-zA-Z0-9_]+',' ',raw).strip()))
    return rows


def review(items):
    rows=parse(items)
    if not rows:return []
    texts=[r['text'] for r in rows]
    vec={k:encode(texts,k) for k in MODELS}
    parts=[finetuned(texts,k,'expanded') for k in MODELS]
    z,x,d,_,old=encode_features(rows,vec,parts)
    with np.load(ROOT/'incident.npz') as p:
        scores=apply(z,x,d,p)
        base=np.column_stack((old,scores))@p['weight']-p['cutoff']
    _,context,groups,X=features(rows,base,z,scores)
    with np.load(ROOT/'incident_policy.npz') as p:
        v=policy(context,X,p['weights'])
        eligible=(risks(z)<=p['limits']+1e-6).all(axis=1)
    keep=rank_batch(base,v)
    return [dict(row=i,group=g['root'],earlierRows=g['prior'],
                 knownOtherAuthors=g['known'],rank=int(rank),review=bool(keep[i]),
                 screenedReview=bool(keep[i] and eligible[i]))
            for i,(g,rank) in enumerate(zip(groups,ranked(v)))]


if __name__=='__main__':
    with redirect_stdout(sys.stderr):
        items=json.load(sys.stdin)
        output=review(items)
        if "--intent-screen" in sys.argv or "--advice-screen" in sys.argv:
            from crisissignal.models.intent_retrain import predict
            margins=predict([item["text"] for item in items])
            for row,margin in zip(output,margins):
                row["intentReview"]=row["screenedReview"] and (margin is None or margin>=0)
        if "--advice-screen" in sys.argv:
            from crisissignal.triage.context_rank import advice_only
            for item,row in zip(items,output):
                row["adviceReview"]=row["intentReview"] and not advice_only(tokens(item["text"]))
    print(json.dumps(output,allow_nan=False))
