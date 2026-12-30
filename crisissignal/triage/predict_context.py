"""Score a local archive. Each item requires event, tweet_id and tweet_text."""
import json
import sys
import numpy as np
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from crisissignal.models.build import handles,matrix,tokens
from crisissignal.models.context_vectors import encode,DIR,MODELS
from crisissignal.evaluation.context_study import prior_features
from crisissignal.network.corroborate import retrieve
import re


def infer(rows,z,name='expanded'):
    params=dict(np.load(DIR/(name+'_rerank.npz')))
    x=matrix(rows)
    x.data=(1+np.log(x.data))*params['idf'][x.indices]
    x=normalize(x)
    scores=[]
    for key in MODELS:
        m=dict(np.load(DIR/(name+'_'+key+'.npz')))
        co=m['coef']
        d=z[key].shape[1]
        scores.append(normalize(z[key]-m['center'])@co[:d]+x@co[d:]+m['bias'])
    blend=np.mean(scores,axis=0)
    idx=np.arange(len(rows))
    joint=np.hstack([z[k] for k in MODELS])/np.sqrt(2.)
    obs=retrieve(rows,joint,idx)
    context=prior_features(idx,obs,blend)
    margins=context@params['coef']+params['bias']-params['evidence']
    return [dict(index=int(i),margin=float(margins[i]),review=bool(margins[i]>=0),
                 textMargin=float(blend[i]-params['blend']),**obs[i]) for i in idx]


def predict(items):
    rows=[]
    seen=set()
    for item in items:
        raw=item['tweet_text']
        key=str(item['tweet_id'])
        if not key.isdigit() or key in seen or not tokens(raw) or not item['event']:
            raise ValueError('Provide unique numeric tweet IDs, English text and an event per record')
        seen.add(key)
        rows.append(dict(tweet_id=key,event=item['event'],words=tokens(raw),mentions=handles(raw),
                         links=set(re.findall(r'https?://\S+',raw)),
                         text=re.sub(r'https?://\S+|@[a-zA-Z0-9_]+',' ',raw).strip()))
    if not rows:
        return []
    z={name:encode([r['text'] for r in rows],name) for name in MODELS}
    return infer(rows,z)


if __name__=='__main__':
    from contextlib import redirect_stdout
    with redirect_stdout(sys.stderr),threadpool_limits(limits=1):
        result=predict(json.load(sys.stdin))
    print(json.dumps(result,allow_nan=False))
