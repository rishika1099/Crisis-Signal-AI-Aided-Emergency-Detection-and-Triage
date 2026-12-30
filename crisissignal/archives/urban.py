"""Additional incident coverage. CrisisBench has topic labels only."""
import csv
import subprocess
import numpy as np
import re
from crisissignal.archives.trec_data import ROOT,collect,key
from crisissignal.models.build import tokens
from crisissignal.models.context_vectors import vectors,signature,MODELS
from crisissignal.triage.predict_hard import finetuned

REV='ed3310d6090c3128e0fc0231b1f867015d6a8232'
TOPICS={'2013_ny_train-crash','2013_la_airport-shootings','2013_boston_bombings',
        '2013_west-texas_explosion'}


def topic_path(part):
    ROOT.mkdir(parents=True,exist_ok=True)
    path=ROOT/(part+'.tsv')
    if not path.exists():
        url=f'https://huggingface.co/datasets/timhigins/crisisbench/resolve/{REV}/data/all_data_en/crisis_consolidated_humanitarian_filtered_lang_en_{part}.tsv'
        subprocess.run(['curl','-fsSL','--retry','2',url,'-o',str(path)],check=True)
    return path


def topics(existing):
    from crisissignal.models.tune import corpus
    used=existing+corpus()[0]
    seen={key(r['words']) for r in used}
    ids={str(r['tweet_id']) for r in used}
    rows=[]
    for part in ('train','dev','test'):
        path=topic_path(part)
        with path.open() as f:
            for r in csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE):
                if r['event'] not in TOPICS:continue
                words=tokens(r['text'])
                if r['id'] in ids or not key(words) or key(words) in seen:continue
                seen.add(key(words))
                ids.add(r['id'])
                rows.append(dict(event=r['event'],words=words,tweet_id=r['id'],role=-1,
                                 text=re.sub(r'https?://\S+|@[a-zA-Z0-9_]+',' ',r['text']).strip()))
    return rows


def batches():
    batches=[collect(),collect(background=True),collect(urban=True)]
    batches.append(topics(sum(batches,[])))
    return batches


if __name__=='__main__':
    for batch in batches()[2:]:
        print(len(batch),flush=True)
        vectors(batch)
        for k in MODELS:
            path=ROOT/(signature(batch)+k+'.npy')
            if not path.exists():
                np.save(path,finetuned([r['text'] for r in batch],k,'expanded'))
