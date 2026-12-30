"""Create normalized frozen transformer representations using the local model."""
from hashlib import sha256
import os
import numpy as np
from crisissignal.models.build import BASE, load

MODEL='sentence-transformers/all-MiniLM-L6-v2'
REV='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'

def embeddings(rows):
    texts=[' '.join(r['words']) for r in rows]
    key=sha256((REV+'\n'+'\n'.join(texts)).encode()).hexdigest()
    cache=BASE/(key+'.npy')
    if cache.exists():
        return np.load(cache)
    os.environ['HF_HUB_OFFLINE']='1'
    import torch
    from transformers import AutoTokenizer, AutoModel
    torch.set_num_threads(5)
    kwargs=dict(revision=REV,local_files_only=True)
    tokenizer=AutoTokenizer.from_pretrained(MODEL,**kwargs)
    model=AutoModel.from_pretrained(MODEL,**kwargs).eval()
    order=sorted(range(len(texts)),key=lambda i:len(texts[i]))
    out=np.empty((len(texts),model.config.hidden_size),dtype=np.float32)
    with torch.inference_mode():
        for start in range(0,len(order),64):
            idx=order[start:start+64]
            inputs=tokenizer([texts[i] for i in idx],return_tensors='pt',padding=True,truncation=True,max_length=128)
            vectors=model(**inputs).last_hidden_state
            summed=(vectors*inputs.attention_mask.unsqueeze(-1)).sum(1)
            out[idx]=torch.nn.functional.normalize(summed).numpy()
            if start%3200==0:
                print(start,len(order),flush=True)
    np.save(cache,out)
    return out

if __name__=='__main__':
    embeddings(sum(load(),[]))
