"""Join the two Colorado collections by exact historic post ID, without rehydration."""
import csv
import json
import re
from threadpoolctl import threadpool_limits
from crisissignal.archives.trec_data import load,role,key,ROOT
from crisissignal.models.build import tokens
from crisissignal.archives.audit_data import corpus,cache

EVENTS={'2012_colorado_wildfires':'fireColorado2012','2013_colorado_floods':'floodColorado2013'}


def prepare():
    prior=corpus()[0]
    for name in ('archive','fresh','holdout','april'):
        prior+=json.loads((ROOT/(name+'.json')).read_text())
    used={str(r['tweet_id']) for r in prior}
    seen={key(r['words']) for r in prior}
    labels={}
    for event in load('labels.gz'):
        if event['eventid'] in EVENTS.values():
            for r in event['tweets']:
                labels.setdefault((event['eventid'],str(r['postID'])),r['postCategories'])
    rows=[]
    for part in ('train','dev','test'):
        with (ROOT/(part+'.tsv')).open() as f:
            for r in csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE):
                event=EVENTS.get(r['event'])
                uid=r['id']
                if (event,uid) not in labels or uid in used:continue
                w=tokens(r['text'])
                if not key(w) or key(w) in seen:continue
                used.add(uid)
                seen.add(key(w))
                rows.append(dict(words=w,event=event,tweet_id=uid,role=role(labels[event,uid]),
                                 text=re.sub(r'https?://\S+|@[a-zA-Z0-9_]+',' ',r['text']).strip()))
    assert {r['event'] for r in rows}==set(EVENTS.values())
    cache([rows],'colorado')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        prepare()
