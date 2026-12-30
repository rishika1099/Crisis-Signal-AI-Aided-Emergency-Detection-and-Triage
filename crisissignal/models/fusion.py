"""A separate development-trained reranker for the frozen and fine-tuned signals."""
import json
import re
import sys
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold,cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfTransformer
from threadpoolctl import threadpool_limits
from safetensors.torch import load_file
from crisissignal.models.build import matrix,metrics
from crisissignal.models.tune import corpus,split,OUT,cache,RequestModel,score,HELD
from crisissignal.evaluation.study import choose

# Fixed wording cues cover requests, offers, and reporting. No location or event IDs.
CUES=[
    r'\b(need|needs|needed|needing|desperate|desperately|shortage|urgent|urgently|seeking)\b',
    r'\b(please|pls|plz|anyone|anybody|sos|asap|can someone|can you|looking for)\b',
    r'\b(i|we|our|my|us|me)\b',
    r'\b(stranded|stuck|trapped|roof|rescue|rescued|evacuate|missing)\b',
    r'\b(water|supplies|food|shelter|medicine|medication|oxygen|diapers|fuel|blood|boat|boats|baby)\b',
    r'\b(donate|donations|fundraiser|money|giving|fund|relief fund|contribute|raised)\b',
    r'\b(how to|ways to|thanks|thank|offering|available|free|providing|sending|sent|delivered)\b',
    r'\b(help|assistance|aid|support)\b',
    r'\b(without|no|running out|out of|lack|lacking|not enough)\b',
]
PATTERNS=[re.compile(p) for p in CUES]


def features(rows,idx,deep,lexical):
    text=[' '.join(rows[i]['words']) for i in idx]
    cues=np.array([[int(bool(p.search(t))) for p in PATTERNS] for t in text])
    return np.column_stack((deep,lexical,cues))


def fit(held):
    rows,*sizes=corpus()
    name=held or 'expanded'
    train,dev,test=split(rows,sizes,held)
    net=RequestModel()
    net.load_state_dict(load_file(OUT/(name+'.safetensors')))
    devscores=score(net,dev,cache(rows))
    meta=json.loads((OUT/(name+'.json')).read_text())
    testscores=np.load(OUT/(name+'.npy'))+meta['threshold']
    raw=matrix(rows)
    y=np.array([r['y'] for r in rows])
    tf=TfidfTransformer(sublinear_tf=True)
    x=tf.fit(raw[train]).transform(raw)
    clf=LinearSVC(C=1,class_weight='balanced',dual=True,random_state=42).fit(x[train],y[train])
    xd=features(rows,dev,devscores,clf.decision_function(x[dev]))
    xt=features(rows,test,testscores,clf.decision_function(x[test]))
    stack=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000))
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    oof=cross_val_predict(stack,xd,y[dev],cv=cv,method='decision_function')
    _,cut=choose(y[dev],oof)
    stack.fit(xd,y[dev])
    np.save(OUT/(name+'_fusion.npy'),stack.decision_function(xt)-cut)
    np.savez(OUT/(name+'_fusion.npz'),idf=tf.idf_,word=clf.coef_[0],intercept=clf.intercept_[0],
             mean=stack[0].mean_,scale=stack[0].scale_,coef=stack[1].coef_[0],bias=stack[1].intercept_[0]-cut)
    print(name,'fusion ready',flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        for held in [None,*HELD]:
            fit(held)
