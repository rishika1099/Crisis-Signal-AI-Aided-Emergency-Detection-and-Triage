"""Pick a human-review threshold on development data only."""
import numpy as np
from sklearn.metrics import precision_recall_curve
from sklearn.svm import LinearSVC


def interval(p, n):
    z=1.96
    center=p+z*z/(2*n)
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))
    scale=1+z*z/n
    return (center-half)/scale,(center+half)/scale


def select(x,y,xd,yd):
    choices=[]
    for balanced in (None,'balanced'):
        for cost in (.1,1,5):
            model=LinearSVC(C=cost,class_weight=balanced,dual=True,max_iter=10000,random_state=42).fit(x,y)
            val=model.decision_function(xd)
            p,r,t=precision_recall_curve(yd,val)
            n=len(val)-np.searchsorted(np.sort(val),t)
            low,_=interval(p[:-1],n)
            eligible=(n>=10)&(r[:-1]>=.2)
            i=np.argmax(np.where(eligible,low,-1))
            if eligible[i]:
                choices.append((float(low[i]),model,float(t[i]),dict(precision=p[i],recall=r[i],reviews=int(n[i]))))
    if not choices:
        raise ValueError('No candidate satisfies development support and recall constraints')
    return max(choices,key=lambda item:item[0])


def transfer(batches, events):
    """Never train, tune or fit vocabulary on the evaluated event."""
    from sklearn.feature_extraction.text import TfidfTransformer
    from crisissignal.models.build import matrix, metrics
    rows=[]
    for event in events:
        train,dev=[[r for r in split if r['event']!=event] for split in batches[:2]]
        test=[r for r in batches[2] if r['event']==event]
        y,yd,yt=[np.array([r['y'] for r in records]) for records in (train,dev,test)]
        tf=TfidfTransformer(sublinear_tf=True)
        x=tf.fit_transform(matrix(train))
        _,model,cut,_=select(x,y,tf.transform(matrix(dev)),yd)
        pred=model.decision_function(tf.transform(matrix(test)))>=cut
        rows.append(metrics(yt,pred))
    return rows
