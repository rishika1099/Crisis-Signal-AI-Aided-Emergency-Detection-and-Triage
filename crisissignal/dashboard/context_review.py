"""Build local review packets for the held-out storms and annotate the old archive."""
import hashlib
import json
from crisissignal.models.build import BASE,EVENTS
from crisissignal.archives.fetch_context import DIR
from crisissignal.archives.fetch_more import MORE
from crisissignal.archives.expand import expanded


def enrich(data):
    data['joint']=json.loads((DIR/'joint.json').read_text())
    report=json.loads((DIR/'results.json').read_text())
    for e,stats in report.items():
        data['fine'][e].update(stats)
    # Original archives have one file per event, so convert global test offsets.
    cases=json.loads((DIR/'expanded_cases.json').read_text())
    offset=0
    for event in EVENTS:
        key=hashlib.sha256((BASE/event/'test.json').read_bytes()).hexdigest()
        original=data['study']['files'][key]
        for idx,item in enumerate(original):
            obs=cases[offset+idx]
            for m in obs['matches']:
                m['row']-=offset
                assert 0<=m['row']<len(original)
            item['contextual']=obs
        offset+=len(original)
    assert offset==len(cases)
    _,extra=expanded()
    data['packets']={}
    folder=DIR/'review'
    folder.mkdir(exist_ok=True)
    for event in MORE[1:]:
        raw={str(row['tweet_id']):row for split in ['train','dev','test']
             for row in json.loads((BASE/event/(split+'.json')).read_text())}
        batch=[{k:raw[r['tweet_id']][k] for k in ('tweet_text','class_label')} for r in extra[event]]
        path=folder/(event+'.json')
        path.write_text(json.dumps(batch,ensure_ascii=False))
        key=hashlib.sha256(path.read_bytes()).hexdigest()
        observations=json.loads((DIR/(event+'_cases.json')).read_text())
        assert len(batch)==len(observations)
        data['packets'][key]=dict(event=event,limit=data['fine'][event]['workload'],cases=observations)

    from crisissignal.dashboard.hard_review import integrate_hard
    integrate_hard(data,cases)

    from crisissignal.dashboard.intent_publish import integrate_intent
    integrate_intent(data,cases)
