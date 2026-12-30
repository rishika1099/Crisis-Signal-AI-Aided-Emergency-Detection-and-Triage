"""Apply the research model to an offline JSON array of text strings."""
import sys
import json
import re
from contextlib import redirect_stdout
import numpy as np
from crisissignal.models.build import tokens
from crisissignal.models.context_vectors import MODELS,encode
from crisissignal.triage.predict_hard import finetuned
from crisissignal.models.incident_train import features,apply
from crisissignal.archives.trec_data import ROOT,NAMES


def predict(items,rank_batch=False,context_rank=False,screen_irrelevant=False,transfer=False):
    if not isinstance(items,list) or not all(isinstance(t,str) for t in items):
        raise ValueError('Expected a JSON array of strings')
    if not items:return []
    rows=[dict(words=tokens(t)) for t in items]
    texts=[re.sub(r'https?://\S+|@[a-zA-Z0-9_]+',' ',t).strip() for t in items]
    enc={k:encode(texts,k) for k in MODELS}
    if transfer:
        from crisissignal.triage.context_rank import direction_features
        for row,text in zip(rows,texts):
            row['text']=text
        with np.load(ROOT.parent/'intent_us/transfer.npz') as model:
            margins=direction_features(rows,np.hstack(list(enc.values())))@model['weight']+model['bias']
        return [dict(requestMargin=float(m),requestReview=bool(m>=0)) if r['words'] else None
                for r,m in zip(rows,margins)]
    parts=[finetuned(texts,k,'expanded') for k in MODELS]
    z,x,d,_,old=features(rows,enc,parts)
    with np.load(ROOT/'incident.npz') as model:
        scores=apply(z,x,d,model)
        margin=np.column_stack((old,scores))@model['weight']-model['cutoff']
    with np.load(ROOT/'reports.npz') as model:
        reports=apply(z,x,np.zeros((len(rows),1)),model).ravel()-model['cutoff']
    out=[dict(intent=NAMES[int(i)],requestReview=bool(m>=0),requestMargin=float(m),
                 incidentReview=bool(v>=0),incidentMargin=float(v)) if r['words'] else None
            for r,i,m,v in zip(rows,scores.argmax(1),margin,reports)]

    if rank_batch or context_rank or screen_irrelevant:
        from crisissignal.triage.request_rank import inputs,rank_batch as select_batch,ranked
        for row,text in zip(rows,texts):
            row['text']=text
        with np.load(ROOT/'rerank.npz') as p:
            v=inputs(rows,margin,z,scores)@p['weight']+p['bias']
        if context_rank or screen_irrelevant:
            from crisissignal.triage.context_rank import score,priority,relevance
            with np.load(ROOT/'context_rank.npz') as p:
                v=priority(rows,v,score(rows,margin,z,scores,p))
                if screen_irrelevant:
                    with np.load(ROOT/'queue_policy.npz') as policy:
                        eligible=relevance(z,p['aux'])>=policy['floor']
        valid=np.array([i for i,a in enumerate(out) if a is not None],dtype=int)
        selected=select_batch(margin[valid],v[valid])
        if screen_irrelevant:
            selected &= eligible[valid]
        for i,rank,flag in zip(valid,ranked(v[valid]),selected):
            out[i].update(batchRank=int(rank),batchReview=bool(flag))
    return out


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rank-batch',action='store_true',
                        help='Add ranks for a fixed offline review batch')
    parser.add_argument('--context-rank',action='store_true',
                        help='Rank an offline batch with experimental service and responder cues')
    parser.add_argument('--screen-irrelevant',action='store_true',
                        help='Use context ranking and drop low relevance entries without backfill')
    parser.add_argument('--transfer',action='store_true',help='Use the event transfer request model only')
    args=parser.parse_args()
    with redirect_stdout(sys.stderr):
        out=predict(json.load(sys.stdin),args.rank_batch,args.context_rank,args.screen_irrelevant,args.transfer)
    print(json.dumps(out,allow_nan=False))
