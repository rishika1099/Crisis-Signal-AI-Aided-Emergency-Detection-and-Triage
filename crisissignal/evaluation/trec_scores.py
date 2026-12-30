"""Cache the previous fine-tuned scores on the fixed TREC split."""
import numpy as np
from crisissignal.archives.trec_data import ROOT,collect
from crisissignal.models.context_vectors import signature,MODELS
from crisissignal.triage.predict_hard import finetuned

if __name__=='__main__':
    import sys
    rows=collect('--background' in sys.argv)
    order=sorted(range(len(rows)),key=lambda i:len(rows[i]['text']))
    for k in MODELS:
        out=ROOT/(signature(rows)+k+'.npy')
        if out.exists():continue
        scores=np.zeros(len(rows))
        for start in range(0,len(rows),4096):
            idx=order[start:start+4096]
            scores[idx]=finetuned([rows[i]['text'] for i in idx],k,'expanded')
            print(k,start,flush=True)
        np.save(out,scores)
