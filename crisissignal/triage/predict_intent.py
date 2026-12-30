"""Score offline English texts for intent and for human review."""
import sys
import json
from contextlib import redirect_stdout
import numpy as np
from crisissignal.evaluation.hard_eval import cues,previous
from crisissignal.models.context_vectors import encode,MODELS
from crisissignal.triage.predict_hard import finetuned
from crisissignal.models.direction import direction,similarities
from crisissignal.models.intent_train import infer,SAVE,LABELS
from crisissignal.models.build import tokens
import re


def predict(items,name='expanded'):
    if not isinstance(items,list) or not all(isinstance(t,str) for t in items):
        raise ValueError('Expected a JSON array of strings')
    if not items:
        return []
    texts=[re.sub(r'https?://\S+|@[a-zA-Z0-9_]+',' ',s).strip() for s in items]
    rows=[dict(words=tokens(t)) for t in items]
    z={k:encode(texts,k) for k in MODELS}
    parts=[finetuned(texts,k,name) for k in MODELS]
    intent,margins,blended=score_features(rows,z,parts,name)
    return [dict(intent=LABELS[int(i)],margin=float(m),review=bool(m>=0),
                 blendMargin=float(b),blendReview=bool(b>=0)) if r['words'] else None
            for r,i,m,b in zip(rows,intent.argmax(1),margins,blended)]


def score_features(rows,z,parts,name='expanded'):
    joined=np.hstack(list(z.values()))
    old=previous(name,rows,z,np.arange(len(rows)))
    p=np.load(SAVE/(name+'.npz'))
    intent=infer(rows,joined,p)
    x=np.column_stack((old,*parts,np.array([cues(r['words']) for r in rows]),intent,
                       direction(rows),similarities(joined)))
    margins=((x-p['mu'])/p['scale'])@p['weight']+p['intercept']
    from crisissignal.models.hard_cache import WORK
    prev=np.load(WORK/(name+'_hard_stack.npz'))
    base=(x[:,:len(prev['mean'])]-prev['mean'])/prev['scale']@prev['coef']+prev['bias']
    combo=np.load(SAVE/(name+'_blend.npz'))
    blended=base*(1-combo['weight'])+margins*combo['weight']+combo['bias']
    return intent,margins,blended


if __name__=='__main__':
    with redirect_stdout(sys.stderr):
        out=predict(json.load(sys.stdin))
    print(json.dumps(out,allow_nan=False))
