"""Cache new events separately from extra messages from previously seen incidents."""
from crisissignal.archives.audit_data import (ROOT, extract, cache, corpus, CONFIRM, TRAIN, TEST, FRESH)
from threadpoolctl import threadpool_limits
import json

NEW={'trecisSBtornadooutbreakofnovember30december2018',
     'trecisSB20180805holywildfire2018','trecisSB20180723klamathonwildfire2018',
     'earthquakeCalifornia2014'}
REPEAT={'trecisCBbrooklynblockpartyshooting2019','trecisCB20200127houstonexplosion2020'}


def prepare():
    assert NEW.isdisjoint(TRAIN|TEST|CONFIRM|FRESH|REPEAT)
    previous=corpus()[0]
    for name in ['archive','fresh']:
        previous+=json.loads((ROOT/(name+'.json')).read_text())
    rows=extract(previous,NEW)
    rows+=extract(previous+rows,NEW,'labels.gz')
    rows+=extract(previous+rows,REPEAT)
    assert {r['event'] for r in rows}==NEW|REPEAT
    cache([rows],'holdout')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        prepare()
