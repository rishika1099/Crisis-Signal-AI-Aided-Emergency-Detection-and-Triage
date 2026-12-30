"""Retrieve candidate evidence without reading class labels or future posts."""
from collections import defaultdict,deque
import re
import numpy as np
from crisissignal.network.evidence import time_ms,ALL,REGIONS
from crisissignal.archives.expand import US

NEEDS={
    'water':'water|hydration|thirsty',
    'food':'food|meals?|hungry|starving|groceries',
    'medical':'medicines?|medications?|medical|insulin|oxygen|dialysis|meds|hospital|ambulance',
    'shelter':'shelters?|housing|hotel|refuge|homeless|housing',
    'rescue':'rescues?|trapped|stranded|boats?|rooftop|stuck',
    'power':'electricity|power|generators?|blackout',
    'fuel':'fuel|gasoline|diesel|propane',
    'missing':'missing|locate|whereabouts',
    'supplies':'supplies|diapers|formula|blankets|tarps',
    'transport':'rides?|transportation|transport|evacuation|evacuate',
}
PATTERNS={k:re.compile(r'\b(?:'+v+r')\b') for k,v in NEEDS.items()}
LOCAL=ALL|{'palm beach','orlando','tampa','fort lauderdale','san juan','jacksonville','miami',
           'key west','charleston','new bern','ponce','mayaguez','aguadilla','caguas','arecibo',
           'humacao','wilmington','naples','san juan','daytona beach','vieques','carolina beach',
           'outer banks','ocracoke','savannah','st croix','fort myers','broward','dade county'}
BROAD=REGIONS|{'puerto rico','georgia','virginia','florida','us virgin islands','carolinas'}
PLACE=re.compile(r'\b(?:'+'|'.join(sorted(LOCAL|BROAD,key=lambda s:(-len(s),s)))+r')\b')
APPEAL=re.compile(r'\b(need|needs|needed|please|pls|urgent|urgently|sos|without|desperate|shortage|seeking|no|lack|lacking|out of)\b')
UPDATE=re.compile(r'\b(no longer|resolved|already rescued|has been rescued|found safe|restored|delivered|available|distributing|donate|donations|false report|debunked)\b')


def facts(r):
    s=' '.join(r['words']).replace('puertorico','puerto rico').replace('sanjuan','san juan')
    places=set(PLACE.findall(s))
    return dict(places=places,needs={k for k,p in PATTERNS.items() if p.search(s)},
                words=set(r['words']),handles=set(r.get('mentions',[])),links=set(r.get('links',[])),
                appeal=bool(APPEAL.search(s)),update=bool(UPDATE.search(s)),time=time_ms(r))


def retrieve(rows,z,indices):
    """Within a partition, retain at most three distinct candidate sources per tweet."""
    by_event=defaultdict(list)
    tags={i:facts(rows[i]) for i in indices}
    for i in indices:
        by_event[rows[i]['event']].append(i)
    results={}
    for ids in by_event.values():
        timeline=defaultdict(deque)
        for i in sorted(ids,key=lambda k:tags[k]['time']):
            a=tags[i]
            prior=set()
            for place in a['places']:
                for need in a['needs']:
                    history=timeline[place,need]
                    while history and a['time']-tags[history[0]]['time']>6*3600000:
                        history.popleft()
                    prior.update(j for j in history if tags[j]['time']<a['time'])
                    history.append(i)
            candidates=[]
            excluded=0
            if prior:
                js=sorted(prior)
                sims=z[js]@z[i]
                for k in np.argsort(-sims,kind='stable'):
                    similarity=float(sims[k])
                    if similarity<.76:
                        break
                    j=js[k]
                    b=tags[j]
                    shared=a['places']&b['places']
                    specific=shared-BROAD
                    if not specific and (a['places']-BROAD) and (b['places']-BROAD):
                        continue
                    if not specific and similarity<.82:
                        continue
                    if similarity>=.96 or any(
                        len(b['words']&p['words'])>=.7*len(b['words']|p['words']) or
                        b['handles']&p['handles'] or b['links']&p['links']
                        for p in [a]+[tags[c['row']] for c in candidates]):
                        excluded+=1
                        continue
                    candidates.append(dict(row=int(j),place=sorted(specific or shared)[0],
                        need=sorted(a['needs']&b['needs'])[0],local=bool(specific),
                        minutes=round((a['time']-b['time'])/60000,2),similarity=round(similarity,4),
                        kind='update or offer' if b['update'] else 'need wording' if b['appeal'] else 'related'))
                    if len(candidates)==3:
                        break
            results[i]=dict(matches=candidates,excluded=excluded)
    return results


def signals(item):
    matches=item['matches']
    return [len(matches),min(item['excluded'],3),sum(c['local'] for c in matches),
            sum(c['kind']=='need wording' for c in matches),
            sum(c['kind']=='update or offer' for c in matches),
            max((np.exp(-c['minutes']/120) for c in matches),default=0)]
