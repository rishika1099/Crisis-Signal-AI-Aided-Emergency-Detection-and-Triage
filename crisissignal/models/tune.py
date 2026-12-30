"""Fine-tune the last MiniLM encoder block and classifier on US disaster requests."""
import os
os.environ['HF_HUB_OFFLINE']='1'
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from transformers import AutoModel,AutoTokenizer
from crisissignal.models.encoder import MODEL,REV
from crisissignal.archives.expand import expanded,MORE
from crisissignal.models.build import BASE,ROOT,metrics

OUT=BASE/'tuning'
OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(4)
SEED=42
LENGTH=64
HELD=MORE[1:]

def corpus():
    (train,dev,test),extra=expanded()
    rows=train+dev+test+sum(extra.values(),[])
    return rows, len(train),len(dev),len(test)

def model():
    return AutoModel.from_pretrained(MODEL,revision=REV,local_files_only=True,attn_implementation='sdpa').eval()

def cache(rows):
    texts=[' '.join(r['words']) for r in rows]
    fingerprint=hashlib.sha256((REV+str(LENGTH)+'\n'+'\n'.join(texts)).encode()).hexdigest()
    folder=OUT/fingerprint
    folder.mkdir(exist_ok=True)
    path=folder/'hidden.npy'
    if not (folder/'ok').exists():
        tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,local_files_only=True)
        encoder=model()
        lengths=np.empty(len(rows),np.int32)
        hidden=np.lib.format.open_memmap(path,mode='w+',shape=(len(rows),LENGTH,384),dtype=np.float16)
        order=sorted(range(len(rows)),key=lambda i:len(texts[i]))
        with torch.no_grad():
            for j in range(0,len(order),64):
                idx=order[j:j+64]
                inputs=tok([texts[i] for i in idx],return_tensors='pt',padding=True,truncation=True,max_length=LENGTH)
                h=encoder(**inputs,output_hidden_states=True).hidden_states[-2]
                lengths[idx]=inputs.attention_mask.sum(1).numpy()
                hidden[idx,:h.shape[1],:]=h.numpy()
                if j%6400==0:print('Encoded',j,flush=True)
        hidden.flush()
        np.save(folder/'lengths.npy',lengths)
        (folder/'ok').touch()
    return np.load(path,mmap_mode='r'),np.load(folder/'lengths.npy')

from crisissignal.evaluation.study import choose
from safetensors.torch import save_file,load_file
from sklearn.metrics import average_precision_score


class RequestModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.block=model().encoder.layer[-1]
        self.head=nn.Sequential(nn.LayerNorm(384),nn.Dropout(.15),nn.Linear(384,1))

    def forward(self,h,lengths):
        valid=torch.arange(h.shape[1])[None,:]<lengths[:,None]
        mask=torch.zeros_like(valid,dtype=h.dtype).masked_fill(~valid,torch.finfo(h.dtype).min)
        z=self.block(h,attention_mask=mask[:,None,None,:])
        return self.head((z*valid[:,:,None]).sum(1)/lengths[:,None]).flatten()


def batches(idx,stored):
    hidden,lengths=stored
    for i in range(0,len(idx),64):
        ids=idx[i:i+64]
        lens=lengths[ids]
        yield ids,torch.from_numpy(hidden[ids,:lens.max()]).float(),torch.from_numpy(lens)


@torch.no_grad()
def score(net,idx,stored):
    net.eval()
    values=np.empty(len(stored[1]))
    order=idx[np.argsort(stored[1][idx])]
    for ids,x,lens in batches(order,stored):
        values[ids]=net(x,lens).numpy()
    return values[idx]


def split(rows,sizes,held):
    a,b,c=sizes
    extra=range(a+b+c,len(rows))
    train=list(range(a))+[i for i in extra if rows[i]['event']!=held and rows[i]['split']!='dev']
    dev=list(range(a,a+b))+[i for i in extra if rows[i]['event']!=held and rows[i]['split']=='dev']
    test=[i for i in extra if rows[i]['event']==held] if held else list(range(a+b,a+b+c))
    return tuple(np.array(part) for part in (train,dev,test))


def fit(rows,sizes,held,stored):
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    train,dev,test=split(rows,sizes,held)
    name=held or 'expanded'
    y=np.array([r['y'] for r in rows])
    pos=train[y[train]==1]
    neg=train[y[train]==0]
    net=RequestModel()
    optimizer=torch.optim.AdamW([dict(params=net.block.parameters(),lr=5e-5),
                                 dict(params=net.head.parameters(),lr=8e-4)],weight_decay=.01)
    best=-1
    initial=net.block.attention.self.query.weight.detach().clone()
    for epoch in range(3):
        net.train()
        sample=rng.permutation(np.concatenate([pos,rng.choice(neg,len(pos)*5,replace=False)]))
        for ids,x,lens in batches(sample,stored):
            optimizer.zero_grad(set_to_none=True)
            logits=net(x,lens)
            loss=nn.functional.binary_cross_entropy_with_logits(logits,torch.tensor(y[ids],dtype=torch.float32))
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            optimizer.step()
        values=score(net,dev,stored)
        objective,cut=choose(y[dev],values)
        print(name,epoch+1,'development',round(objective,3),flush=True)
        if objective>best:
            best=objective
            state={k:v.detach().clone() for k,v in net.state_dict().items()}
            meta=dict(held=held,epoch=epoch+1,threshold=cut,train=len(train),positives=len(pos),
                      dev=metrics(y[dev],values>=cut),revision=REV)
    net.load_state_dict(state)
    assert not torch.equal(initial,net.block.attention.self.query.weight.detach())
    save_file(state,OUT/(name+'.safetensors'))
    (OUT/(name+'.json')).write_text(json.dumps(meta))
    margins=score(net,test,stored)-meta['threshold']
    np.save(OUT/(name+'.npy'),margins)
    print(name,'completed',flush=True)


if __name__=='__main__':
    rows,*sizes=corpus()
    stored=cache(rows)
    for held in [None,*HELD]:
        fit(rows,sizes,held,stored)
