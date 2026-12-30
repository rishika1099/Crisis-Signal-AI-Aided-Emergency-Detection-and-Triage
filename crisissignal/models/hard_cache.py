"""Cache the inputs to the final BERT block, offline."""
from crisissignal.models.tune import corpus
from crisissignal.models.context_vectors import attach,signature,DIR,MODELS
from transformers import AutoTokenizer,AutoModel
import numpy as np
import torch

WORK=DIR/'hard'
WORK.mkdir(parents=True,exist_ok=True)
MAX_LEN=64
DEVICE='mps' if torch.backends.mps.is_available() else 'cpu'


def backbone(key):
    return AutoModel.from_pretrained(DIR/key,local_files_only=True,use_safetensors=True,
                                     attn_implementation='sdpa').eval()


def cache(rows,key):
    folder=WORK/(signature(rows)+key+str(MAX_LEN))
    folder.mkdir(exist_ok=True)
    path=folder/'h.npy'
    if not (folder/'done').exists():
        tok=AutoTokenizer.from_pretrained(DIR/key,local_files_only=True)
        enc=backbone(key)
        enc.encoder.layer=enc.encoder.layer[:-1]
        enc=enc.to(DEVICE)
        if DEVICE=='mps':
            enc=enc.half()
        inputs=[('query: ' if key=='e5' else '')+r['text'] for r in rows]
        order=sorted(range(len(rows)),key=lambda i:len(inputs[i]))
        h=np.lib.format.open_memmap(path,mode='w+',shape=(len(rows),MAX_LEN,384),dtype=np.float16)
        lens=np.empty(len(rows),np.int32)
        with torch.no_grad():
            for j in range(0,len(order),128):
                idx=order[j:j+128]
                tokens=tok([inputs[i] for i in idx],return_tensors='pt',padding=True,
                           truncation=True,pad_to_multiple_of=8,max_length=MAX_LEN)
                lens[idx]=tokens.attention_mask.sum(1).numpy()
                z=enc(**tokens.to(DEVICE)).last_hidden_state.cpu().numpy()
                if not np.isfinite(z).all():
                    raise ValueError('Nonfinite hidden states')
                h[idx,:z.shape[1]]=z
                if j%6400==0:
                    print(key,DEVICE,j,flush=True)
        h.flush()
        np.save(folder/'lens.npy',lens)
        (folder/'done').touch()
    return np.load(path,mmap_mode='r'),np.load(folder/'lens.npy')


if __name__=='__main__':
    rows,*_=corpus()
    attach(rows)
    for key in MODELS:
        cache(rows,key)
