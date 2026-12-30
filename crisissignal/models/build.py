"""US event benchmark and portable offline classifier."""
from collections import Counter
from itertools import combinations
import json
import re
import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix,hstack
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import precision_recall_curve,precision_recall_fscore_support,confusion_matrix
from sklearn.svm import LinearSVC
from crisissignal.evaluation.benchmark import select, interval, transfer
from crisissignal.archives.fetch_us import BASE,EVENTS

ROOT=BASE.parent.parent
TARGET='requests_or_urgent_needs'
DIM=2**18
HANDLE=re.compile(r'(?<![a-z0-9_])@([a-z0-9_]{1,15})\b',re.ASCII)

def handles(text):
    return sorted(set(HANDLE.findall(re.sub(r'https?://\S+',' ',text.lower()))))

def tokens(text):
    s=re.sub(r'https?://\S+|@[a-z0-9_]+',' ',text.lower())
    return re.findall('[a-z]+',s)

def features(words):
    ids=Counter()
    for term in words+[a+' '+b for a,b in zip(words,words[1:])]:
        h=2166136261
        for c in term:
            h=((h^ord(c))*16777619)&0xffffffff
        ids[h%DIM]+=1
    return ids

def matrix(rows):
    indices,values,ptr=[],[],[0]
    for r in rows:
        counts=features(r['words'])
        indices.extend(counts)
        values.extend(counts.values())
        ptr.append(len(indices))
    return csr_matrix((values,indices,ptr),shape=(len(rows),DIM),dtype=float)

def load():
    seen=set()
    batches=[]
    for split in ('train','dev','test'):
        batch=[]
        for event in EVENTS:
            for row in json.loads((BASE/event/(split+'.json')).read_text()):
                text=row['tweet_text']
                words=tokens(text)
                key=' '.join(words)
                if not key or key in seen:
                    continue
                seen.add(key)
                batch.append(dict(tweet_id=str(row['tweet_id']),words=words,mentions=handles(text),event=event,
                                  label=row['class_label'],y=int(row['class_label']==TARGET)))
        batches.append(batch)
    return batches

def graph(rows):
    g=nx.Graph()
    for r in rows:
        for a,b in combinations(r['mentions'],2):
            g.add_edge(a,b,weight=g.get_edge_data(a,b,{}).get('weight',0)+1)
    return g

def network_summary(rows):
    g=graph(rows)
    top=sorted(g,key=lambda a:-g.degree(a,weight='weight'))[:45]
    sub=g.subgraph(top).copy()
    groups=nx.community.louvain_communities(sub,seed=42)
    group={a:i for i,c in enumerate(sorted(groups,key=len,reverse=True)) for a in c}
    pr=nx.pagerank(g)
    bc=nx.betweenness_centrality(sub)
    pos=nx.spring_layout(sub,seed=17,iterations=120,weight=None)
    xy=np.array([pos[a] for a in top])
    xy=(xy-xy.min(0))/np.maximum(np.ptp(xy,axis=0),1e-9)
    for _ in range(70):
        d=xy[:,None]-xy[None,:]
        norm=np.maximum(np.linalg.norm(d,axis=2),1e-8)
        xy=np.clip(xy+.35*(np.maximum(.087-norm,0)[:,:,None]*d/norm[:,:,None]).sum(1),0,1)
    return dict(accounts=len(g),ties=g.number_of_edges(),posts=sum(len(r['mentions'])>1 for r in rows),
                nodes=[dict(x=x,y=y,g=group[a],degree=g.degree(a),weight=g.degree(a,weight='weight'),
                            pr=pr[a],bc=bc[a]) for a,(x,y) in zip(top,xy)],
                edges=[[top.index(a),top.index(b),w] for a,b,w in sub.edges(data='weight')])

def metrics(y,pred):
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    p,r,f,_=precision_recall_fscore_support(y,pred,average='binary',zero_division=0)
    return dict(tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),precision=p,recall=r,f1=f)

def threshold(y,scores):
    p,r,t=precision_recall_curve(y,scores)
    return float(t[np.argmax(2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-12))])

def train():
    batches=load()
    train,dev,test=batches
    y,yd,yt=[np.array([r['y'] for r in batch]) for batch in batches]
    tf=TfidfTransformer(sublinear_tf=True)
    x=tf.fit_transform(matrix(train))
    xd,xt=[tf.transform(matrix(batch)) for batch in (dev,test)]
    g=graph(train)
    ranks=nx.pagerank(g)
    def social(batch):
        return csr_matrix([[np.log1p(len(r['mentions'])),np.log1p(max([g.degree[a] for a in r['mentions'] if a in g] or [0])),
                            np.log1p(10000*sum(ranks.get(a,0) for a in r['mentions']))] for r in batch])
    s,sd,st=[social(batch)*.05 for batch in batches]
    results=[]
    for a,b,c in [(x,xd,xt),(s,sd,st),(hstack([x,s]),hstack([xd,sd]),hstack([xt,st]))]:
        candidates=[]
        for regularization in (.1,1,5):
            clf=LinearSVC(C=regularization,class_weight='balanced',random_state=42,
                          dual=a.shape[1]>a.shape[0],max_iter=10000).fit(a,y)
            val=clf.decision_function(b)
            cut=threshold(yd,val)
            candidates.append((metrics(yd,val>=cut)['f1'],clf,cut))
        _,clf,cut=max(candidates,key=lambda item:item[0])
        print('C',clf.C,'iterations',clf.n_iter_)
        scores=clf.decision_function(c)
        results.append(dict(metrics(yt,scores>=cut),C=clf.C,cut=cut))
    low,main,cutoff,development=select(x,y,xd,yd)
    margins=main.decision_function(xt)-cutoff
    predictions=margins>=0
    np.save(BASE/'reference.npy',margins)
    review=metrics(yt,predictions)
    if predictions.sum():
        review['interval']=interval(review['precision'],int(predictions.sum()))
    results.append(dict(review,C=main.C,cut=cutoff,development=development,weight=main.class_weight))
    allrows=train+dev+test
    events=[]
    for event,name in EVENTS.items():
        subset=[r for r in allrows if r['event']==event]
        mask=np.array([r['event']==event for r in test])
        events.append(dict(name=name,year=event[-4:],size=len(subset),positive=sum(r['y'] for r in subset),
                           graph=network_summary(subset),metrics=metrics(yt[mask],predictions[mask])))
    # The browser uses the same hashed vocabulary, including zero-weight bins.
    weights={int(i):[float(tf.idf_[i]),float(main.coef_[0,i])] for i in np.flatnonzero(tf.idf_<max(tf.idf_))}
    return dict(transfer=transfer(batches,EVENTS),events=events,results=results,splits=list(map(len,batches)),labels=Counter(r['label'] for r in allrows),
                model=dict(weights=weights,unknown=float(max(tf.idf_)),bias=float(main.intercept_[0]),cutoff=cutoff,dim=DIM))

if __name__=='__main__':
    data=train()
    data['study']=json.loads((BASE/'study.json').read_text())
    from crisissignal.dashboard.publish import integrate
    integrate(data)
    data['signals']=json.loads((ROOT/'data/signals/models.json').read_text())
    print(data['splits'],data['labels'],data['results'])
    print([(e['name'],e['graph']['accounts'],e['graph']['ties']) for e in data['events']])
    payload=json.dumps(data,separators=(',',':'),allow_nan=False)
    (ROOT/'index.html').write_text((ROOT/'crisissignal/dashboard/dashboard.html').read_text().replace('/*DATA*/',payload))
