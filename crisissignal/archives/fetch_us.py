from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess,json

BASE=Path(__file__).resolve().parents[2]/'data'/'us'
EVENTS={'california_wildfires_2018':'California wildfires','maryland_floods_2018':'Maryland floods','midwestern_us_floods_2019':'Midwest floods','hurricane_harvey_2017':'Hurricane Harvey','hurricane_florence_2018':'Hurricane Florence'}
REV='2e7ea23332006f075068b90d401b178d847b447a'

def fetch(path):
    out=BASE/path
    out.parent.mkdir(parents=True,exist_ok=True)
    if not out.exists():
        tmp=out.with_suffix('.part')
        subprocess.run(['curl','-fsSL','--retry','3','--max-time','90',f'https://huggingface.co/datasets/QCRI/HumAID-events/resolve/{REV}/{path}','-o',str(tmp)],check=True)
        assert isinstance(json.loads(tmp.read_text()),list)
        tmp.replace(out)
    print(path,flush=True)

if __name__=='__main__':
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch,[f'{e}/{s}.json' for e in EVENTS for s in ['train','dev','test']]))
