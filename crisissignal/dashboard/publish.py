"""Join local experiment metrics and exact-file predictions to the offline report."""
import json
import hashlib
from crisissignal.models.build import BASE,ROOT,EVENTS


def integrate(data):
    report=json.loads((BASE/'tuning/report.json').read_text())
    original=report['expanded']
    offset=0
    for e in EVENTS:
        key=hashlib.sha256((BASE/e/'test.json').read_bytes()).hexdigest()
        for case in data['study']['files'][key]:
            case.update(tuned=original['margins'][offset],tunedRank=original['ranks'][offset],
                        fusion=original['fusionScores'][offset],fusionRank=original['fusionRanks'][offset])
            offset+=1
    assert offset==original['size']
    for key in ('margins','ranks','fusionScores','fusionRanks'):
        del original[key]
    data['fine']=report
    from crisissignal.dashboard.context_review import enrich
    enrich(data)


if __name__=='__main__':
    path=ROOT/'index.html'
    data=json.loads(path.read_text().split('const data=',1)[1].split(';\n',1)[0])
    integrate(data)
    path.write_text((ROOT/'crisissignal/dashboard/dashboard.html').read_text().replace('/*DATA*/',json.dumps(data,separators=(',',':'),allow_nan=False)))
