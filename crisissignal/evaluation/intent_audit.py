"""Sample archived posts for a small, model-blind, nonrepresentative check."""
import re
import numpy as np
from crisissignal.models.tune import HELD


def sample(rows):
    rng=np.random.default_rng(203)
    selected=[]
    for e in HELD:
        buckets=[[],[],[]]
        for i,r in enumerate(rows):
            if r['event']!=e:continue
            words=' '.join(r['words'])
            if re.search(r'\b(can provide|we can|we are|i can|i have|we have|available|offering|free|open to|giving out|providing|if you need|if anyone needs)\b',words):
                buckets[0].append(i)
            elif r['y']: buckets[1].append(i)
            elif re.search(r'\b(help|support|rescue|donations?|shelter|aid)\b',words):
                buckets[2].append(i)
        for b in buckets:
            selected.extend(rng.choice(b,8,replace=False).tolist())
    rng.shuffle(selected)
    return selected

# Assistant judgments from normalized archive wording before model scoring.
# R: present appeal or specific unmet need. O: concrete current provision or access.
# D: other discussion. X: too ambiguous to score.
REVIEW=''.join([
    'DDORDDDDDR', # 0-9
    'DRDDDDDDDR', # 10-19
    'RDODRDDDDR', # 20-29
    'DORRRDODDD', # 30-39
    'DDORDDRRRD', # 40-49
    'DODRDO DOOX'.replace(' ',''), # 50-59
    'DXDDDDR DOD'.replace(' ',''), # 60-69
    'RD'
])
assert len(REVIEW)==72
