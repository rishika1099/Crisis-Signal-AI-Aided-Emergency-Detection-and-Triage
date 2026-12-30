"""Set aside April 20-25, 2020. The earlier Easter outbreak ends on April 14."""
import json
from threadpoolctl import threadpool_limits
from crisissignal.archives.audit_data import ROOT, corpus, extract, cache

APRIL='trecisSB2020tornadooutbreakofapril'

if __name__=='__main__':
    with threadpool_limits(limits=1):
        existing=corpus()[0]
        for name in ('archive','fresh','holdout'):
            existing+=json.loads((ROOT/(name+'.json')).read_text())
        assert not any(r['event']==APRIL for r in existing)
        cache([extract(existing,{APRIL})],'april')
