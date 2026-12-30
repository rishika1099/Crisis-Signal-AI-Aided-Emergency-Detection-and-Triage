"""Publish aggregate false-positive diagnostics and archived review ranks."""
import json
import numpy as np
from crisissignal.archives.fetch_context import DIR

WORK=DIR/'hard'


def add_scores(cases,name):
    scores=np.load(WORK/(name+'_scores.npz'))
    for method in ('hardStack','randomStack','hardFT'):
        raw=scores[method]
        order=np.argsort(-raw,kind='stable')
        ranks=np.empty(len(order),int)
        ranks[order]=np.arange(1,len(order)+1)
        assert len(cases)==len(order)
        for case,score,rank in zip(cases,raw,ranks):
            case[method]=float(score)
            case[method+'Rank']=int(rank)


def integrate_hard(data,original_cases):
    data['hard']=json.loads((WORK/'benchmark.json').read_text())
    add_scores(original_cases,'expanded')
    for packet in data['packets'].values():
        add_scores(packet['cases'],packet['event'])
