"""Three-way speech-act model trained independently of the test event."""
from crisissignal.models.direction import direction,similarities
import json
import re
import numpy as np
from scipy.sparse import csr_matrix,hstack
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold,cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from crisissignal.evaluation.hard_eval import WORK,previous,cues,evaluate
from crisissignal.models.mine import FOLDS,fold
from crisissignal.models.tune import corpus,HELD,OUT
from crisissignal.models.context_vectors import attach,vectors,DIR
from crisissignal.models.build import matrix,tokens
from crisissignal.models.intent_examples import LABELS
from crisissignal.models.intent_vectors import get_examples
from crisissignal.evaluation.intent_audit import sample,REVIEW
from crisissignal.evaluation.context_study import choose
from crisissignal.evaluation.compare import ranked

SAVE=DIR/'intent_direction'
SAVE.mkdir(parents=True,exist_ok=True)
# The HumAID rescue category includes both offers and news. Abstain on uncertain examples.
OFFER=re.compile(r'\b(?:i can|we can|i will|we will|happy to|willing to|ready to) (?:help|bring|offer|give|drive|take|pick|provide|deliver|assist|supply|volunteer|house|host)|\b(?:we|i) (?:have|ve got) (?:extra|spare|room|space|beds|water|food)|\b(?:offering|giving out|handing out|providing|distributing|giving away|free|available to|open to|ready for pickup|no charge)\b')
RESOURCE=re.compile(r'\b(?:aid|help|supplies|water|food|housing|rooms?|assistance|meals?|shelter|shelters|evacuees|stays?|services|transportation|rides?|fuel|residents|victims|charging|ice|bottles|space|sandbags|sand bags|lodging|medical|relief|evacuate|beds|rescue|deliver|assist|volunteer|host)\b')
DISCUSS=re.compile(r'\b(?:donate|fundraiser|fundraising|donations|raised|collected|delivered|rescued|thank|thanks|prayers|thoughts|hoping|praying|wish|yesterday|last night|how to help|ways to help|retweet if)\b')
REQUEST=re.compile(r'\b(?:i need|we need|needs? help|need of|urgent|urgently|please send|can anyone|does anyone|where can|looking for|please help|trapped|stranded|without|no food|no water|running out|desperate|seeking|shortage|help needed)\b')


def weak(r):
    s=' '.join(r['words'])
    if r['y']:return 0
    if REQUEST.search(s):return None
    if OFFER.search(s) and RESOURCE.search(s) and not DISCUSS.search(s):return 1
    if DISCUSS.search(s) or r['label'] in ('sympathy_and_support','caution_and_advice','not_humanitarian',
                                           'other_relevant_information','infrastructure_and_utility_damage'):
        return 2
    return None


def cue_matrix(rows):
    return np.array([[bool(p.search(' '.join(r['words']))) for p in (REQUEST,OFFER,RESOURCE,DISCUSS)]
                     for r in rows],dtype=float)


def training(rows,z,train):
    texts,v,labels=get_examples()
    by_class=[[i for i in train if weak(rows[i])==k] for k in range(3)]
    selected=sum(by_class,[])
    y=np.r_[np.repeat(np.arange(3),list(map(len,by_class))),labels]
    train_rows=[rows[i] for i in selected]+[dict(words=tokens(t)) for t in texts]
    features=np.vstack((z[selected],v))
    tf=TfidfTransformer(sublinear_tf=True)
    words=tf.fit_transform(matrix(train_rows))
    center=features.mean(0)
    x=hstack((csr_matrix(normalize(features-center)),words,csr_matrix(.25*direction(train_rows)),csr_matrix(similarities(features)*2)),format='csr')
    weights=np.where(np.arange(len(y))>=len(selected),2.,1.)
    weights*=len(y)/(3*np.bincount(y)[y])
    model=LinearSVC(C=.5,dual=True,random_state=42,max_iter=3000).fit(x,y,sample_weight=weights)
    return dict(center=center,coef=model.coef_,bias=model.intercept_,idf=tf.idf_,counts=np.array(list(map(len,by_class))))


def infer(rows,z,p):
    x=matrix(rows)
    x.data=(1+np.log(x.data))*p['idf'][x.indices]
    features=hstack((csr_matrix(normalize(z-p['center'])),normalize(x),csr_matrix(.25*direction(rows)),csr_matrix(similarities(z)*2)),format='csr')
    return features@p['coef'].T+p['bias']


def baseline_features(rows,z,name,dev,test):
    ids=np.r_[dev,test]
    parts=[]
    for key in ('bge','e5'):
        u=np.load(WORK/(name+'_'+key+'_hard.npz'))
        parts.append(np.r_[u['dev'],u['test']])
    old=previous(name,rows,z,ids)
    return np.column_stack((old,*parts,np.array([cues(rows[i]['words']) for i in ids])))


def fit(rows,z,joined,y,sizes,held):
    name=held or 'expanded'
    train,dev,test=fold(rows,sizes,held)
    ids=np.r_[dev,test]
    n=len(dev)
    p=training(rows,joined,train)
    intent=infer([rows[i] for i in ids],joined[ids],p)
    role=direction([rows[i] for i in ids])
    sim=similarities(joined[ids])
    x=np.column_stack((baseline_features(rows,z,name,dev,test),intent,role,sim))
    clf=make_pipeline(StandardScaler(),LogisticRegression(C=.025,max_iter=1000))
    cv=StratifiedKFold(5,shuffle=True,random_state=42)
    oof=cross_val_predict(clf,x[:n],y[dev],cv=cv,method='decision_function')
    cut=choose(y[dev],oof)
    clf.fit(x[:n],y[dev])
    margin=clf.decision_function(x[n:])-cut
    np.savez_compressed(SAVE/(name+'.npz'),**p,mu=clf[0].mean_,scale=clf[0].scale_,
                        weight=clf[1].coef_[0],intercept=clf[1].intercept_[0]-cut)
    np.savez(SAVE/(name+'_scores.npz'),intent=intent[n:],margin=margin)
    print(name,'weak labels',p['counts'],flush=True)
    return test,margin,intent[n:].argmax(1)


def measure(y,p):
    return dict(confusion=confusion_matrix(y,p,labels=[0,1,2]).tolist(),
                macro=float(f1_score(y,p,labels=[0,1,2],average='macro',zero_division=0)),
                correct=int(np.sum(y==p)),size=len(y))


def run():
    rows,*sizes=corpus()
    attach(rows)
    z=vectors(rows)
    joined=np.hstack(list(z.values()))
    y=np.array([r['y'] for r in rows])
    old=json.loads((OUT/'report.json').read_text())
    pred=np.full(len(y),-1)
    results={}
    combined=[]
    for held in FOLDS:
        name=held or 'expanded'
        ids,margin,labels=fit(rows,z,joined,y,sizes,held)
        original=np.load(WORK/(name+'_scores.npz'))
        scores=dict(blend=original['hardStack'],intentModel=margin)
        policies={}
        for k,v in scores.items():
            policies[k]={'threshold':v>=0}
            for mode,limit in [('matched','workload'),('fixed','budget')]:
                if held=='joint':
                    keep=np.zeros(len(ids),bool)
                    for event in HELD:
                        mask=np.array([rows[i]['event']==event for i in ids])
                        keep[mask]=ranked(v[mask])<=old[event][limit]
                else:keep=ranked(v)<=old[name][limit]
                policies[k][mode]=keep
        results[name]=evaluate(rows,ids,y,policies)['intentModel']
        if held in HELD:
            pred[ids]=labels
            combined.append((ids,policies))
    pooled={k:{mode:np.concatenate([p[k][mode] for _,p in combined]) for mode in ('matched','fixed','threshold')} for k in scores}
    results['unseen']=evaluate(rows,np.concatenate([i for i,p in combined]),y,pooled)['intentModel']
    audit=[(i,'ROD'.index(l)) for i,l in zip(sample(rows),REVIEW) if l!='X']
    assert all(pred[i]>=0 for i,_ in audit)
    audit=measure(np.array([k for i,k in audit]),pred[[i for i,k in audit]])
    check,v,truth=get_examples(True)
    p=np.load(SAVE/'expanded.npz')
    contrast=measure(truth,infer([dict(words=tokens(t)) for t in check],v,p).argmax(1))
    (SAVE/'report.json').write_text(json.dumps(dict(results=results,audit=audit,contrast=contrast)))
    for name,stats in results.items():print(name,[(k,m['tp'],m['fp']) for k,m in stats.items()])
    print(audit,contrast)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
