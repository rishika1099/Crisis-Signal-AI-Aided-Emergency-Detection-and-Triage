"""Local-only contextual embeddings with IDs and URLs stripped from model text."""
import os
os.environ['HF_HUB_OFFLINE']='1'
import hashlib
import json
import re
import numpy as np
from crisissignal.models.build import BASE,handles
from crisissignal.archives.fetch_context import DIR,MODELS


def attach(rows):
    source={}
    for event in {r['event'] for r in rows}:
        for part in ('train','dev','test'):
            for item in json.loads((BASE/event/(part+'.json')).read_text()):
                source[str(item['tweet_id'])]=item['tweet_text']
    for row in rows:
        raw=source[row['tweet_id']]
        row['mentions']=handles(raw)
        row['links']=set(re.findall(r'https?://\S+',raw))
        row['text']=re.sub(r'https?://\S+|@[a-zA-Z0-9_]+',' ',raw).strip()


def signature(rows):
    return hashlib.sha256((str(MODELS)+'\n'+'\n'.join(r['tweet_id']+r['text'] for r in rows)).encode()).hexdigest()


def encode(texts,name):
    import torch
    from transformers import AutoTokenizer,AutoModel
    torch.set_num_threads(4)
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    tok=AutoTokenizer.from_pretrained(DIR/name,local_files_only=True)
    model=AutoModel.from_pretrained(DIR/name,local_files_only=True,use_safetensors=True).eval().to(device)
    texts=[('query: ' if name=='e5' else '')+s for s in texts]
    idx=sorted(range(len(texts)),key=lambda i:len(texts[i]))
    out=np.empty((len(texts),384),np.float32)
    with torch.no_grad():
        for j in range(0,len(idx),96):
            ids=idx[j:j+96]
            batch=tok([texts[i] for i in ids],return_tensors='pt',padding=True,pad_to_multiple_of=8,
                      truncation=True,max_length=128).to(device)
            h=model(**batch).last_hidden_state
            v=h[:,0] if name=='bge' else (h*batch.attention_mask.unsqueeze(-1)).sum(1)
            out[ids]=torch.nn.functional.normalize(v).cpu().numpy()
            if j%4800==0:
                print(name,device,j,flush=True)
    if not np.isfinite(out).all():
        raise ValueError('Invalid model output')
    return out


def vectors(rows):
    key=signature(rows)
    result={}
    for name in MODELS:
        path=DIR/(key+name+'.npy')
        if not path.exists():
            np.save(path,encode([r['text'] for r in rows],name))
        result[name]=np.load(path)
    return result


if __name__=='__main__':
    from crisissignal.models.tune import corpus
    rows,*_=corpus()
    attach(rows)
    vectors(rows)
