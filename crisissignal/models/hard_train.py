"""Train the final attention/FFN block plus request and auxiliary intent heads."""
import copy
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file
from crisissignal.models.hard_cache import WORK,DEVICE,cache,backbone
from crisissignal.models.context_vectors import attach,MODELS
from crisissignal.models.mine import fold,FOLDS
from crisissignal.models.tune import corpus

AUX={'requests_or_urgent_needs':0,'rescue_volunteering_or_donation_effort':1,'sympathy_and_support':2}
EPOCHS=4


class Intent(nn.Module):
    def __init__(self,block,key):
        super().__init__()
        self.block=block
        self.key=key
        self.head=nn.Sequential(nn.LayerNorm(384),nn.Dropout(.15),nn.Linear(384,5))

    def forward(self,x,mask):
        bias=torch.zeros_like(mask,dtype=x.dtype).masked_fill(~mask,torch.finfo(x.dtype).min)
        h=self.block(x,attention_mask=bias[:,None,None,:])
        pooled=h[:,0] if self.key=='bge' else (h*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True)
        return self.head(pooled)


def samples(train,y,pool,rng,mined):
    pos=train[y[train]==1]
    neg=train[y[train]==0]
    if mined:
        # Keep two random background negatives per positive alongside one difficult example.
        difficult=rng.choice(pool,len(pos),replace=False)
        background=rng.choice(np.setdiff1d(neg,pool),len(pos)*2,replace=False)
        negatives=np.r_[difficult,background]
    else:
        negatives=rng.choice(neg,3*len(pos),replace=False)
    return rng.permutation(np.r_[pos,negatives])


def batches(ids,store,training):
    hidden,lens=store
    for start in range(0,len(ids),96):
        idx=ids[start:start+96]
        length=64 if training else ((int(lens[idx].max())+15)//16)*16
        mask=np.arange(length)[None,:]<lens[idx,None]
        yield idx,torch.from_numpy(hidden[idx,:length]).to(DEVICE,dtype=torch.float32),torch.from_numpy(mask).to(DEVICE)


def logits(model,ids,store):
    pred=np.empty(len(store[1]),dtype=float)
    model.eval()
    with torch.no_grad():
        for idx,x,mask in batches(ids[np.argsort(store[1][ids])],store,False):
            h=model(x,mask)
            # Combine the request score with the one-versus-rest auxiliary margin.
            pred[idx]=(.5*h[:,0]+.5*(h[:,1]-h[:,2:].logsumexp(1))).cpu().numpy()
    if not np.isfinite(pred[ids]).all():
        raise ValueError('Invalid classifier outputs')
    return pred[ids]


def fit(rows,sizes,held,key,block,stored,mined):
    start=time.time()
    name=held or 'expanded'
    tag=name+'_'+key+('_hard' if mined else '_random')
    train,dev,test=fold(rows,sizes,held)
    pool=np.load(WORK/(name+'_pool.npy'))
    y=np.array([r['y'] for r in rows])
    assert np.isin(pool,train).all() and not y[pool].any()
    aux=np.array([AUX.get(r['label'],3) for r in rows])
    torch.manual_seed(42)
    rng=np.random.default_rng(42)
    net=Intent(copy.deepcopy(block),key).to(DEVICE)
    opt=torch.optim.AdamW([dict(params=net.block.parameters(),lr=6e-5),
                           dict(params=net.head.parameters(),lr=1e-3)],weight_decay=.01,foreach=False)
    net.train()
    for epoch in range(EPOCHS):
        sample=samples(train,y,pool,rng,mined)
        for idx,x,mask in batches(sample,stored,True):
            opt.zero_grad(set_to_none=True)
            h=net(x,mask)
            loss=F.binary_cross_entropy_with_logits(h[:,0],torch.tensor(y[idx],dtype=torch.float32,device=DEVICE))
            loss=loss+.6*F.cross_entropy(h[:,1:],torch.tensor(aux[idx],device=DEVICE))
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        print(tag,epoch+1,round(time.time()-start,1),flush=True)
    dev_scores=logits(net,dev,stored)
    test_scores=logits(net,test,stored)
    state=net.cpu().state_dict()
    assert not torch.equal(state['block.attention.self.query.weight'],block.attention.self.query.weight)
    save_file(state,WORK/(tag+'.safetensors'))
    np.savez(WORK/(tag+'.npz'),dev=dev_scores,test=test_scores)


def main():
    rows,*sizes=corpus()
    attach(rows)
    for key in MODELS:
        stored=cache(rows,key)
        block=backbone(key).encoder.layer[-1]
        for held in FOLDS:
            fit(rows,sizes,held,key,block,stored,'--random' not in sys.argv)


if __name__=='__main__':
    main()
