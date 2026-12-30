"""Separate a recipient's need, a provider's commitment and retrospective reporting."""
import re
import numpy as np
from sklearn.preprocessing import normalize
from crisissignal.models.intent_vectors import get_examples

RULES=[
    r'\b(?:i|we|someone|families|residents|they|victims|survivors|children|people) (?:still |desperately |really |urgently )?(?:need|needs|are in need of|require|are without|have no|ran out)',
    r'\b(?:send|give|bring|get|provide|deliver) (?:us|them|me|my|our|him|her|the people)\b',
    r'\b(?:please|pls|can anyone|could someone|where can|who can|need a|calling all|in desperate need|urgently need|urgent need|need of|help needed|in need of|can somebody|seeking)\b',
    r'\b(?:can|will|could|happy to|able to|ready to|willing to) (?:offer|provide|give|assist|bring|host|volunteer|pick up|take|lend|send|deliver|help)\b',
    r'\b(?:i|we|our|my|us)\b.*\b(?:available|free|room for|extra|spare|offering|giving|pick up|donating|contact|dm|open|providing|assisting)\b',
    r'\b(?:free|offering|available|giving away|giving out|open to|handing out|distributing|can stay|welcome to|contact us|dm me)\b',
    r'\b(?:provided|sent|delivered|served|raised|pledged|donated|rescued|arrived|found safe|received|yesterday|last week|already|has been)\b',
    r'\b(?:donate|donation|donations|fundraiser|raising money|donating|relief fund|proceeds|red cross|link|dollars|million|charity|campaign)\b',
    r'\b(?:how to help|ways to help|how you can|you can help|here s how|here is how|want to help|help us help|join us|volunteer to)\b',
    r'\b(?:hope|stay safe|thoughts|prayer|prayers|praying|pray|heart|solidarity|bless|wish|sending love|stand with|thank|thanks|proud|strength)\b',
    r'\b(?:food|water|supplies|power|electricity|oxygen|gas|fuel|medicine|medication|food|diapers|rooftop|trapped|boats?|rescue|shelters?|evacuation|nurses|insulin|housing|missing|hospital|transport|beds)\b',
    r'\b(?:still|desperate|critical|emergency|asap|immediately|dying|starving|stranded|out of|survival|without|lack of|no|nothing|urgent)\b',
    r'\b(?:help|aid|relief|assistance|support)\b',
]
PAT=[re.compile(r) for r in RULES]


def direction(rows):
    text=[' '.join(r['words']) for r in rows]
    x=np.array([[float(bool(p.search(s))) for p in PAT] for s in text])
    # An action coupled with a concrete need is more specific than a bare keyword.
    return np.column_stack((x,x[:,:10]*x[:,10:11],x[:,:10]*x[:,12:13]))


def similarities(z):
    _,anchors,labels=get_examples()
    # Subtract shared subject matter from each matched triple.
    diff=anchors-np.repeat(anchors.reshape(-1,3,anchors.shape[1]).mean(1),3,axis=0)
    proj=z@normalize(diff).T
    return np.column_stack([f(proj[:,labels==k],axis=1) for f in (np.mean,np.max) for k in range(3)])
