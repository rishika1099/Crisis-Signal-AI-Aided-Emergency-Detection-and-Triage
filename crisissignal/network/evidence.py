"""Event-local observations from earlier posts, without using labels."""
from collections import Counter, defaultdict, deque
from itertools import combinations
import numpy as np

PLACES={
    'california_wildfires_2018':['paradise','chico','malibu','butte county','thousand oaks','california'],
    'maryland_floods_2018':['ellicott city','baltimore','maryland'],
    'midwestern_us_floods_2019':['omaha','nebraska','iowa','missouri','south dakota','kansas'],
    'hurricane_harvey_2017':['houston','beaumont','rockport','galveston','katy','corpus christi','port arthur','texas'],
    'hurricane_florence_2018':['wilmington','new bern','fayetteville','myrtle beach','north carolina','south carolina'],
}
REGIONS={'texas','north carolina','south carolina','california','maryland','nebraska','iowa','missouri','south dakota','kansas'}
ALL={p for places in PLACES.values() for p in places}


def time_ms(row):
    return (int(row['tweet_id'])>>22)+1288834974657


def places(words):
    phrase=' '+' '.join(words)+' '
    return {p for p in ALL if ' '+p+' ' in phrase}


def inspect(rows,vectors):
    """Use only strictly earlier posts within each event and data split."""
    observed=[None]*len(rows)
    for event in sorted({r['event'] for r in rows}):
        order=sorted((i for i,r in enumerate(rows) if r['event']==event),key=lambda i:time_ms(rows[i]))
        history=deque()
        neighbors=defaultdict(set)
        freq=Counter()
        pending=[]
        last=None
        for i in order:
            r=rows[i]
            now=time_ms(r)
            if last!=now:
                for j in pending:
                    history.append(j)
                    prior=rows[j]['mentions']
                    freq.update(prior)
                    for a,b in combinations(prior,2):
                        neighbors[a].add(b)
                        neighbors[b].add(a)
                pending=[]
            pending.append(i)
            last=now
            while history and now-time_ms(rows[history[0]])>3600000:
                history.popleft()
            mentions=set(r['mentions'])
            loc=places(r['words'])
            local=loc.intersection(PLACES[event])
            cities=local-REGIONS
            pairs=list(combinations(mentions,2))
            ties=sum(b in neighbors[a] for a,b in pairs)
            degree=max((len(neighbors[a]) for a in mentions),default=0)
            repeat=sum(freq[a] for a in mentions)
            near=burst=support=0
            independent=set()
            top=0.
            if history:
                prior=list(history)
                sim=vectors[prior]@vectors[i]
                top=float(max(sim))
                for k in np.flatnonzero(sim>=.72):
                    j=prior[k]
                    other=rows[j]
                    if sim[k]>=.9:
                        near+=1
                        if now-time_ms(other)<=600000 and mentions.intersection(other['mentions']):
                            burst+=1
                    elif cities.intersection(observed[j]['places']):
                        support+=1
                        if r.get('author_id') and other.get('author_id') and other['author_id']!=r['author_id']:
                            independent.add(other['author_id'])
            observed[i]=dict(places=sorted(loc),local=bool(local),outside=bool(loc-local),
                             duplicates=near,burst=burst,support=support,
                             authors=len(independent) if r.get('author_id') else None,
                             degree=degree,ties=ties,repeat=repeat,similarity=round(top,4),
                             mentions=len(mentions))
    return observed


def numeric(e):
    return [np.log1p(e[k]) for k in ('mentions','degree','repeat','ties','duplicates','burst','support')]+[
        float(e['local']),float(e['outside']),e['similarity']]
