"""Apply the research model to an offline JSON array of text strings."""
import sys
import json
import re
from contextlib import redirect_stdout
import numpy as np
from build import tokens
from context_vectors import MODELS,encode
from predict_hard import finetuned
from incident_train import features,apply
from trec_data import ROOT,NAMES


def predict(items):
    if not isinstance(items,list) or not all(isinstance(t,str) for t in items):
        raise ValueError('Expected a JSON array of strings')
    if not items:return []
    rows=[dict(words=tokens(t)) for t in items]
    texts=[re.sub(r'https?://\S+|@[a-zA-Z0-9_]+',' ',t).strip() for t in items]
    enc={k:encode(texts,k) for k in MODELS}
    parts=[finetuned(texts,k,'expanded') for k in MODELS]
    z,x,d,_,old=features(rows,enc,parts)
    with np.load(ROOT/'incident.npz') as model:
        scores=apply(z,x,d,model)
        margin=np.column_stack((old,scores))@model['weight']-model['cutoff']
    with np.load(ROOT/'reports.npz') as model:
        reports=apply(z,x,np.zeros((len(rows),1)),model).ravel()-model['cutoff']
    return [dict(intent=NAMES[int(i)],requestReview=bool(m>=0),requestMargin=float(m),
                 incidentReview=bool(v>=0),incidentMargin=float(v)) if r['words'] else None
            for r,i,m,v in zip(rows,scores.argmax(1),margin,reports)]


if __name__=='__main__':
    with redirect_stdout(sys.stderr):
        out=predict(json.load(sys.stdin))
    print(json.dumps(out,allow_nan=False))
