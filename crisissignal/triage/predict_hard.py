"""Offline inference for a saved, mined ensemble. No sensors, network or dispatch."""
import json
import sys
from contextlib import redirect_stdout
import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer
from crisissignal.models.hard_train import Intent
from crisissignal.models.hard_cache import backbone,WORK,MAX_LEN
from crisissignal.evaluation.hard_eval import previous,cues
from crisissignal.models.context_vectors import DIR,MODELS,encode
from crisissignal.models.build import tokens
import re


@torch.no_grad()
def finetuned(texts,key,name):
    base=backbone(key)
    head=Intent(base.encoder.layer[-1],key)
    base.encoder.layer=base.encoder.layer[:-1]
    head.load_state_dict(load_file(WORK/(name+'_'+key+'_hard.safetensors')))
    head.eval()
    tok=AutoTokenizer.from_pretrained(DIR/key,local_files_only=True)
    out=[]
    for start in range(0,len(texts),64):
        docs=[('query: ' if key=='e5' else '')+s for s in texts[start:start+64]]
        batch=tok(docs,return_tensors='pt',truncation=True,max_length=MAX_LEN,padding=True)
        h=base(**batch).last_hidden_state
        pred=head(h,batch.attention_mask.bool())
        out.extend((.5*pred[:,0]+.5*(pred[:,1]-pred[:,2:].logsumexp(1))).tolist())
    return np.array(out)


def predict(items,name='expanded'):
    if not isinstance(items,list) or not all(isinstance(t,str) for t in items):
        raise ValueError('Expected a JSON array of strings')
    if not items:
        return []
    texts=[re.sub(r'https?://\S+|@[a-zA-Z0-9_]+',' ',s).strip() for s in items]
    rows=[dict(words=tokens(t)) for t in items]
    z={key:encode(texts,key) for key in MODELS}
    old=previous(name,rows,z,np.arange(len(rows)))
    parts=[finetuned(texts,key,name) for key in MODELS]
    features=np.column_stack((old,*parts,np.array([cues(r['words']) for r in rows])))
    p=np.load(WORK/(name+'_hard_stack.npz'))
    margins=((features-p['mean'])/p['scale'])@p['coef']+p['bias']
    # The deployment cutoff is exported alongside the trained combiner.
    pair=np.mean(parts,axis=0)-float(p['pair_cut'])
    return [dict(margin=float(v),review=bool(v>=0),pairMargin=float(m),pairReview=bool(m>=0))
            if r['words'] else None for r,v,m in zip(rows,margins,pair)]


if __name__=='__main__':
    with redirect_stdout(sys.stderr):
        results=predict(json.load(sys.stdin))
    print(json.dumps(results,allow_nan=False))
