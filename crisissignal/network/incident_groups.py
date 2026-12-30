"""Causal evidence graph. Labels and future observations never enter features."""
from collections import defaultdict,deque
import re
import json
from functools import lru_cache
from crisissignal.archives.fetch_calls import DATA
import numpy as np
from sklearn.preprocessing import normalize
from crisissignal.archives.rescue_forms import categories
from crisissignal.network.corroborate import PATTERNS,APPEAL,UPDATE
from crisissignal.triage.context_rank import RESPONSE,RESOLVED,UTILITY,UNRESOLVED
from crisissignal.network.evidence import time_ms

WINDOW=90*60*1000
PLACE=re.compile(r'\b(?:[a-z0-9]+ (?:rd|st|ave|blvd|street|avenue|road|boulevard|county|station|high school|hospital|shelter|park)|(?:i|route|highway) \d+|\d{5})\b')
STOP={'the','at','near','in','on','a','an','to','our','this','my','your','and','all','local','for'}
REGION=re.compile(r'\b(?:brooklyn|saugus|pittsburgh|el paso|houston|durham|nashville|ventura|san diego|fallbrook|santa rosa|santa paula|knoxville|atlanta|chattanooga)\b')
HAZARDS={
    'shots':r'gunfire|gunshots?|shooting|shooter|shot|shots fired',
    'blast':r'explosion|exploded|blast|gas leak',
    'fire':r'fire|wildfire|burning|flames',
    'weather':r'tornado|flood|flooding|storm',
    'collision':r'crash|collision|derailment|accident',
    'medical':r'ems|medics?|injured|ambulances?|bleeding|unconscious|overdose',
    'transport':r'bus|subway|train|transit',
}
HAZARDS={k:re.compile(r'\b(?:'+v+r')\b') for k,v in HAZARDS.items()}


@lru_cache(maxsize=1)
def cities():
    return set(json.loads((DATA/'cities.json').read_text()))


def facts(r):
    raw=r['text'].lower()
    text=' '.join(r['words'])
    specific={p for p in PLACE.findall(raw) if p.split()[0] not in STOP}
    broad=set(REGION.findall(text))
    tokens=raw.split()
    for i,word in enumerate(tokens):
        for size in (1,2,3):
            if i+size>len(tokens):break
            name=' '.join(tokens[i:i+size]).strip('#.,:;!?()')
            if name in cities():broad.add(name)
    topics={k for k,p in {**PATTERNS,**HAZARDS}.items() if p.search(text)}
    if UTILITY.search(text) and UNRESOLVED.search(text):topics.add('outage')
    form=categories(text)
    if 'entrapment' in form:topics.add('rescue')
    active=bool(APPEAL.search(text) or RESPONSE.search(text) or 'entrapment' in form
                or 'outage' in topics or re.search(r'\b(requesting|requested)\b',text))
    closed=bool(RESOLVED.search(text) or UPDATE.search(text))
    return dict(time=time_ms(r),local=specific,area=broad,topics=topics,
                words=set(r['words']),active=active and not closed,closed=closed,
                author=r.get('author_id'),form=form,rt=raw.lstrip().startswith('rt '))


def duplicate(a,b,sim):
    return bool((a['author'] and a['author']==b['author']) or sim>=.965 or
                len(a['words']&b['words'])>=.68*len(a['words']|b['words']))


def graph(rows,z):
    """Assign to a fixed first post, bounding elapsed time and preventing chain drift."""
    v=normalize(z)
    f=list(map(facts,rows))
    timeline=defaultdict(deque)
    members=defaultdict(list)
    out=[None]*len(rows)
    for i in sorted(range(len(rows)),key=lambda k:(f[k]['time'],str(rows[k]['tweet_id']))):
        a=f[i]
        keys=[(rows[i]['event'],place,topic) for place in a['local']|a['area'] for topic in a['topics']]
        candidates=set()
        for k in keys:
            q=timeline[k]
            while q and a['time']-f[q[0]]['time']>WINDOW:q.popleft()
            candidates.update(q)
        anchors=[]
        for j in sorted(candidates):
            b=f[j]
            if b['time']>=a['time']:continue
            if a['local'] and b['local'] and not a['local']&b['local']:continue
            if a['area'] and b['area'] and not a['area']&b['area']:continue
            sim=float(v[i]@v[j])
            local=bool(a['local']&b['local'])
            if sim>=(.73 if local else .83) and (local or a['time']-b['time']<=1800000):
                anchors.append((int(local),sim,-j))
        root=-max(anchors)[2] if anchors else i
        if not anchors:
            for k in keys:timeline[k].append(i)
        prior=[]
        for j in members[root]:
            b=f[j]
            if b['time']>=a['time'] or b['rt'] or b['closed'] or a['rt']:continue
            if not a['topics']&b['topics']:continue
            if a['local'] and b['local'] and not a['local']&b['local']:continue
            if a['area'] and b['area'] and not a['area']&b['area']:continue
            if any(duplicate(b,f[k],float(v[j]@v[k])) for k in [i]+prior):continue
            prior.append(j)
            if len(prior)==3:break
        members[root].append(i)
        out[i]=dict(root=root,prior=prior,active=a['active'],closed=a['closed'],
                    strong=bool(a['local']&f[root]['local']),
                    known=sum(bool(a['author'] and f[j]['author']) for j in prior),
                    need=sum(f[j]['active'] for j in prior),form=a['form'])
    return out


def signals(evidence,stats):
    # Aggregate form frequencies only. No names, addresses or request quotes.
    features=[]
    for e in evidence:
        weight=sum(np.sqrt(stats[k]/stats['comments']) for k in e['form'])
        n=len(e['prior'])
        features.append([weight*e['active'],n*e['active'],e['need']*e['active'],
                         n*e['active']*e['strong'],n*e['closed']])
    return np.asarray(features,float)
