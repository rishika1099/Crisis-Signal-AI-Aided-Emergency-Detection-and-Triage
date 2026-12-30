"""Offline comparison of new fine-tuning and old frozen hybrids."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.metrics import average_precision_score
from crisissignal.evaluation.study import evaluate
from crisissignal.models.build import BASE,ROOT,metrics,matrix
from crisissignal.models.encoder import embeddings
from crisissignal.models.tune import OUT,HELD,split,corpus


def ranked(s):
    result=np.empty(len(s),int)
    result[np.argsort(-s,kind='stable')]=np.arange(1,len(s)+1)
    return result


def summarize(y,s,flags):
    return dict(fixed=metrics(y,flags),threshold=metrics(y,s>=0),
                ap=float(average_precision_score(y,s)))


def run():
    rows,*sizes=corpus()
    a,b,c=sizes
    n=sum(sizes)
    y=np.array([r['y'] for r in rows])
    z=np.vstack((embeddings(rows[:n]),embeddings(rows[n:])))
    features=dict(labels=y,terms=matrix(rows),vectors=z,social=None)
    old_idx=(np.arange(a),np.arange(a,a+b),np.arange(a+b,len(rows)))
    _,old=evaluate(None,features,old_idx,'hybrid')
    np.save(OUT/'previous.npy',old)
    for held in [None,*HELD]:
        idx=split(rows,sizes,held)
        _,control=evaluate(None,features,idx,'hybrid')
        np.save(OUT/((held or 'expanded')+'_control.npy'),control)
        print('Frozen comparison ready',held,flush=True)


def report():
    rows,*sizes=corpus()
    a,b,c=sizes
    y=np.array([r['y'] for r in rows])
    old=np.load(OUT/'previous.npy')
    results={}
    models=('previous','control','tuned','fusion')
    pooled={m:[] for m in models}
    truth=[]
    for held in [None,*HELD]:
        name=held or 'expanded'
        idx=split(rows,sizes,held)[-1]
        limit=round(74*len(idx)/5028)
        meta=json.loads((OUT/(name+'.json')).read_text())
        scores=dict(previous=old[idx-a-b],control=np.load(OUT/(name+'_control.npy')),
                    tuned=np.load(OUT/(name+'.npy')),fusion=np.load(OUT/(name+'_fusion.npy')))
        workload=int((scores['previous']>=0).sum())
        record=dict(workload=workload,size=len(idx),positive=int(y[idx].sum()),budget=limit,meta=meta)
        for m,s in scores.items():
            flags=ranked(s)<=limit
            record[m]=summarize(y[idx],s,flags)
            matched=ranked(s)<=workload
            record[m]['matched']=metrics(y[idx],matched)
            if held:
                pooled[m].append((s,flags,matched))
        if held:
            truth.extend(y[idx])
        else:
            record['margins']=scores['tuned'].tolist()
            record['fusionScores']=scores['fusion'].tolist()
            record['fusionRanks']=ranked(scores['fusion']).tolist()
            record['ranks']=ranked(scores['tuned']).tolist()
            assert record['previous']['fixed']['tp']==36
        results[name]=record
    truth=np.array(truth)
    combined=dict(workload=sum(results[e]['workload'] for e in HELD),size=len(truth),positive=int(truth.sum()),budget=sum(results[e]['budget'] for e in HELD))
    for m,pairs in pooled.items():
        s,flags,matched=map(np.concatenate,zip(*pairs))
        combined[m]=summarize(truth,s,flags)
        combined[m]['matched']=metrics(truth,matched)
        del combined[m]['ap']  # folds have different score scales
    results['unseen']=combined
    (OUT/'report.json').write_text(json.dumps(results,allow_nan=False))
    for name,r in results.items():
        print(name,'TP/FP @ budget and threshold',[(m,[(r[m][mode]['tp'],r[m][mode]['fp']) for mode in ['fixed','threshold']]) for m in models])


if __name__=='__main__':
    import sys
    with threadpool_limits(limits=1):
        (report if '--report' in sys.argv else run)()
