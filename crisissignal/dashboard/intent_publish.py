import json
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfTransformer
from crisissignal.models.build import tokens,matrix
from crisissignal.archives.fetch_context import DIR
from crisissignal.models.intent_examples import examples,LABELS

SAVE=DIR/'intent_direction'


def portable():
    from crisissignal.models.intent_train import weak
    from crisissignal.models.tune import corpus,split
    rows,*sizes=corpus()
    ids=split(rows,sizes,None)[0]
    pairs=[(rows[i],weak(rows[i])) for i in ids]
    pairs=[p for p in pairs if p[1] is not None]
    pairs.extend((dict(words=tokens(t)),k) for t,k in examples())
    x=matrix([r for r,_ in pairs])
    bins=np.flatnonzero(x.getnnz(axis=0)>=3)
    tf=TfidfTransformer(sublinear_tf=True)
    x=tf.fit_transform(x[:,bins])
    model=LinearSVC(class_weight='balanced',dual=True,random_state=42).fit(x,[k for _,k in pairs])
    weights=np.column_stack((tf.idf_,model.coef_.T)).round(8)
    bundle=dict(labels=LABELS,bias=model.intercept_.tolist(),weights=dict(zip(map(int,bins),weights.tolist())))
    (DIR/'intent').mkdir(exist_ok=True)
    (DIR/'intent/portable.json').write_text(json.dumps(bundle))


def integrate_intent(data,original_cases):
    report=json.loads((SAVE/'report.json').read_text())
    report['combined']=json.loads((SAVE/'blend.json').read_text())
    data['intent']=report
    data['portableIntent']=json.loads((DIR/'intent/portable.json').read_text())
    for name,obs in [('expanded',original_cases)]+[(p['event'],p['cases']) for p in data['packets'].values()]:
        archive=np.load(SAVE/(name+'_scores.npz'))
        combo=np.load(SAVE/(name+'_blend.npz'))['scores']
        combo_rank=np.argsort(np.argsort(-combo,kind='stable'))+1
        scores=archive['margin']
        order=np.argsort(-scores,kind='stable')
        ranks=np.empty(len(scores),int)
        ranks[order]=np.arange(1,len(scores)+1)
        assert len(obs)==len(scores)
        for i,c in enumerate(obs):
            c.update(intentMix=float(combo[i]),intentMixRank=int(combo_rank[i]),intent=LABELS[archive['intent'][i].argmax()],intentModel=float(scores[i]),
                     intentModelRank=int(ranks[i]))


if __name__=='__main__':
    portable()
