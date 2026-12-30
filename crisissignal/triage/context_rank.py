"""Supervised intent and relevance signals for fixed-budget offline ranking."""
import re
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from crisissignal.triage.request_rank import cues,ROOT,read,inputs,rank_batch,counts,TEST,FRESH,CONFIRM
from crisissignal.archives.trec_data import TRAIN
from crisissignal.evaluation.rank_holdout import NEW,REPEAT

# Text features only. A report of a need can also contain an offer.
RULES=[
    r'(?:i|we) (?:can|could|will|have|am available|are available) (?:take|house|offer|pick|provide|foster|shelter|transport|bring|help|room|space)',
    r'if (?:you|anyone|somebody|someone|anybody|any of you) (?:are |is )?(?:need|needs|looking|stuck|stranded)|let me know if|dm me|contact me',
    r'(?:shelter|center|centre|barn|home|facility|doors|school|hotel) (?:is |are |now )?(?:open|available|accepting|taking)|free (?:rides|food|water|meals|shelter)|offering|available for',
    r'ways to help|how (?:you|we|can i|to) (?:can |could )?help|looking to help|want to help|help out|volunteering|can volunteer|where can i donate',
    r'fundraiser|fundraising|go fund me|gofundme|pledge|proceeds|raising money|donate to',
    r'has been rescued|have been rescued|rescued|found safe|got out|already safe|no longer need|thanks for|thank you for',
    r'(?:we|i|they|families|residents|people|kids|victims|animals) (?:still |urgently |desperately )?(?:need|require|have no|are trapped|are stranded)|in desperate need|is in need|help me|help us',
    r'can (?:someone|somebody|anyone|anybody|you)|could (?:anyone|someone|you)|does (?:anyone|anybody)|looking for|please (?:send|bring|call|come|help|rescue|provide)',
    r'no (?:power|electricity|food|water|way out)|without (?:power|electricity|food|water)|power (?:is |still )?(?:out|off)|get (?:power|electricity) back',
    r'when (?:is|can|will|are)|what time|how long|where (?:can|is|are)|any (?:eta|update)|eta on',
    r'(?:requesting|requested|request|send|dispatch|need) (?:\w+ ){0,5}(?:engine|engines|units?|ems|ambulances?|medics?|police|backup|air support|helicopters?|crews?|paramedics?|rescue|strike team)',
    r'(?:people|persons?|family|residents?|children|animals?|horses?|vehicles?|victims?) (?:are |still |reportedly )?(?:trapped|stranded|stuck|missing)|unable to evacuate|can t get out|sheltering in place',
    r'requesting|requested|requests for|calling for|immediate assistance',
    r'train|bus|subway|station|platform|arrival|route|transit|transportation|arrive|depart|cancelled|canceled',
    r'shooting|shots fired|gunman|gunfire|gunshots|shooter|people shot|explosion|evacuate|avoid the area|stay clear',
    r'gun control|gun laws|gun reform|second amendment|thoughts and prayers|vote|politicians|congress|should have',
]
PAT=[re.compile(r'\b(?:'+s+r')\b') for s in RULES]


ADVICE = re.compile(
    r"\b(?:seek shelter|take shelter|shelter in place|move to higher ground|stay indoors|stay away|in case they are needed|in case of emergency|en route|already rescued|have been rescued|responding with|needed help|crews (?:look|search) for)\b"
)
ACTIVE = re.compile(
    r"\b(?:help (?:me|us)|we need|i need|please (?:send|call|help|rescue)|requesting|trapped (?:in|at)|unable to|can t get out|send help|ambulance needed|need(?:s)? (?:an? )?(?:ambulance|rescue|medic|police)|sos)\b"
)


def advice_only(words):
    text = " ".join(words)
    return bool(ADVICE.search(text) and not ACTIVE.search(text))


def language(rows):
    result=[]
    for row in rows:
        t=' '.join(row['words'])
        v=[int(bool(p.search(t))) for p in PAT]
        result.append(v+[v[13]*v[9],v[14]*v[10],v[7]*max(v[8],v[11]),v[9]*v[8]])
    return np.asarray(result,float)


def direction_features(rows, z):
    return np.column_stack(
        (
            z * 4,
            cues(rows),
            language(rows),
            [advice_only(r["words"]) for r in rows],
            [bool(ACTIVE.search(" ".join(r["words"]))) for r in rows],
        )
    )


def auxiliary(rows,z):
    # Learn auxiliary labels exclusively on the original TREC training events.
    use=np.array([r['event'] in TRAIN for r in rows])
    coef=[]
    for label in ('Irrelevant','ServiceAvailable','Volunteer','Donations','InformationWanted',
                  'Location','FirstPartyObservation','EmergingThreats','News','Advice'):
        target=np.array([label in r['tags'] for r in rows])
        m=LogisticRegression(C=2,max_iter=400,class_weight='balanced').fit(z[use],target[use])
        coef.append(np.r_[m.intercept_,m.coef_[0]])
    return np.array(coef)


def design(rows,base,z,scores,aux):
    tag=z@aux[:,1:].T+aux[:,0]
    return np.column_stack((inputs(rows,base,z,scores),language(rows),tag))


def fit(x,y,kind):
    scale=np.ones(x.shape[1])
    scale[29:29+768]=2
    scale[-29:-10]=2
    scale[-10:]=.45
    if kind=='language':scale[-10:]=0
    model=LogisticRegression(C=.6,max_iter=500).fit(x*scale,y)
    return model.coef_[0]*scale,float(model.intercept_[0])


def train(x,y,events):
    # Select on held-out development events with a common review budget.
    candidates=[]
    for kind in ('language','auxiliary'):
        oof=np.empty(len(y))
        for a,b in LeaveOneGroupOut().split(x,y,events):
            w,bias=fit(x[a],y[a],kind)
            oof[b]=x[b]@w+bias
        for alpha in (.5,.75,1.):
            v=alpha*oof+(1-alpha)*x[:,0]
            hits=int(y[rank_batch(x[:,0],v)].sum())
            candidates.append((hits,average_precision_score(y,v),kind,alpha))
    hits,_,kind,alpha=max(candidates)
    w,bias=fit(x,y,kind)
    w*=alpha
    w[0]+=1-alpha
    return dict(weight=w,bias=bias*alpha,kind=kind,alpha=alpha,hits=hits)


def score(rows,base,z,scores,p):
    return design(rows,base,z,scores,p['aux'])@p['weight']+p['bias']


def evaluate(y,base,old,new):
    before=rank_batch(base,old)
    after=rank_batch(base,new)
    return dict(before=counts(y,before),after=counts(y,after),
                gained=int((y&after&~before).sum()),lost=int((y&~after&before).sum()))


def develop():
    rows,b,z,s=read('archive')
    aux=auxiliary(rows,z)
    more,b2,z2,s2=read('fresh')
    rows+=more
    b,z,s=np.r_[b,b2],np.vstack((z,z2)),np.vstack((s,s2))
    x=design(rows,b,z,s,aux)
    event=np.array([r['event'] for r in rows])
    dev=np.isin(event,list(TEST|FRESH))
    y=np.array([r['role']==0 for r in rows])
    p=train(x[dev],y[dev],event[dev])
    p['aux']=aux
    np.savez(ROOT/'context_rank.npz',**p)
    print(p['kind'],p['alpha'],p['hits'],flush=True)
    return rows,b,z,s,event,y,x,p


UTILITY=re.compile(r'\b(?:power|electricity|electric|utilities|water service|cell service|phone service|gas service|internet|outage|outages)\b')
UNRESOLVED=re.compile(r'\b(?:still|without|no|out|lost|down|off|since|hours|days|restore|restored|restoration|back on|come back|turned on|outage|outages)\b')
PERSONAL=re.compile(r'\b(?:i|my|we|our|us|me|here|home|house|neighborhood|apartment|building|street|block)\b')
TIMING=re.compile(r'\b(?:when|how long|estimate|eta|any update|any word|any idea|any news|what time|please|pls|can you|could you|will it|will we)\b')
RESOLVED=re.compile(r'\b(?:finally back|is back on|has been restored|got (?:our |my )?power back|thank you|thanks|fully restored)\b')
PUBLIC_SAFETY=re.compile(r'\b(?:gunfire|shot|gunshots?|shooter|shooting|explosion|injured|wounded|bleeding|unconscious|overdose|stabbing|crash)\b')
RESPONSE=re.compile(r'\b(?:send|need|requesting|requested|dispatch|call)\b(?: \w+){0,5} (?:ambulances?|medics?|ems|police|backup|paramedics?|rescue|medical help)\b')


def adjustment(row):
    """Bounded review priorities for explicit service needs and responder calls."""
    s=' '.join(row['words'])
    urgent=bool(PUBLIC_SAFETY.search(s) and RESPONSE.search(s))
    utility=bool(UTILITY.search(s) and UNRESOLVED.search(s) and not RESOLVED.search(s))
    personal=bool(PERSONAL.search(s))
    timing=bool(TIMING.search(s) or '?' in row['text'])
    if urgent:
        return 4.
    if utility and (personal or timing):
        return 4. if timing else 2.
    return 0.


def priority(rows,previous,candidate):
    return .75*previous+.25*candidate+.5*np.array([adjustment(r) for r in rows])


def relevance(z,aux):
    # Negative log odds of the Irrelevant annotation. The first auxiliary model
    # is fit on the original training events, independent of the rankers.
    return -(z@aux[0,1:]+aux[0,0])


if __name__=='__main__':
    with threadpool_limits(limits=1):
        develop()
