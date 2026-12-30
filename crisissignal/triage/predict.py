"""Offline batch inference. Read a JSON string array, return margins without input text."""
import sys
import json
import torch
from transformers import AutoTokenizer
from safetensors.torch import load_file
from crisissignal.models.tune import MODEL,REV,OUT,LENGTH,RequestModel,model
from crisissignal.models.build import tokens,matrix
from crisissignal.models.fusion import features
import numpy as np


class Detector:
    def __init__(self):
        meta=json.loads((OUT/'expanded.json').read_text())
        if meta['revision']!=REV:
            raise ValueError('Wrong encoder revision')
        self.cut=meta['threshold']
        self.base=model()
        self.tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,local_files_only=True)
        self.net=RequestModel()
        self.net.load_state_dict(load_file(OUT/'expanded.safetensors'))
        self.net.eval()
        self.params=dict(np.load(OUT/'expanded_fusion.npz'))

    @torch.inference_mode()
    def __call__(self,texts):
        if not isinstance(texts,list) or not all(isinstance(t,str) for t in texts):
            raise ValueError('Expected a JSON array of strings')
        output=[]
        for start in range(0,len(texts),32):
            words=[' '.join(tokens(t)) for t in texts[start:start+32]]
            inputs=self.tok(words,return_tensors='pt',padding=True,truncation=True,max_length=LENGTH)
            h=self.base(**inputs,output_hidden_states=True).hidden_states[-2].half().float()
            margins=self.net(h,inputs.attention_mask.sum(1))-self.cut
            rows=[{'words':w.split()} for w in words]
            x=matrix(rows)
            p=self.params
            x.data=(1+np.log(x.data))*p['idf'][x.indices]
            norm=np.sqrt(x.multiply(x).sum(axis=1).A1)
            lexical=(x@p['word'])/np.maximum(norm,1e-10)+p['intercept']
            z=features(rows,np.arange(len(rows)),margins.numpy().astype(float)+self.cut,lexical)
            combined=((z-p['mean'])/p['scale'])@p['coef']+p['bias']
            output.extend(dict(margin=value,review=value>=0,combined=blend,combinedReview=blend>=0)
                          if text else None for text,value,blend in zip(words,margins.tolist(),combined.tolist()))
        return output


if __name__=='__main__':
    print(json.dumps(Detector()(json.load(sys.stdin))))
