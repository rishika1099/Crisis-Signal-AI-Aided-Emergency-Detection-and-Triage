"""Fetch historical public records for offline linkage. Never download victim attributes."""
import json
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode

DATA=Path(__file__).resolve().parents[2]/'data'/'requests'
CODES=[a+b for a in ('10S','24S','34S') for b in ('1','2','9')]+['10S4']


def fetch(year,kind):
    DATA.mkdir(parents=True,exist_ok=True)
    path=DATA/f'{kind}{year}.json'
    if path.exists():return
    if kind=='calls':
        source='d6zx-ckhd'
        fields='cad_evnt_id,add_ts,radio_code,latitude,longitude'
        where=f"create_date >= '{year}-01-01' AND create_date < '{year+1}-01-01' AND radio_code IN {tuple(CODES)}"
    else:
        source='833y-fsy8'
        fields='incident_key,occur_date,occur_time,latitude,longitude'
        where=f"occur_date >= '{year}-01-01' AND occur_date < '{year+1}-01-01'"
    params={'$select':fields,'$where':where,'$limit':100000}
    url=f'https://data.cityofnewyork.us/resource/{source}.json?'+urlencode(params)
    buf=subprocess.check_output(['curl','-fsSL','--max-time','160',url])
    rows=json.loads(buf)
    assert 0<len(rows)<100000
    path.write_bytes(buf)
    print(year,kind,len(rows),flush=True)


if __name__=='__main__':
    with ThreadPoolExecutor(4) as pool:
        jobs=[pool.submit(fetch,y,k) for y in (2023,2024) for k in ('calls','shootings')]
        for job in jobs:job.result()
