from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import run

DIR=Path(__file__).resolve().parents[2]/'data/context'
MODELS={'bge':('BAAI/bge-small-en-v1.5','5c38ec7c405ec4b44b94cc5a9bb96e735b38267a'),
        'e5':('intfloat/e5-small-v2','ffb93f3bd4047442299a41ebb6fa998a38507c52')}
FILES=['model.safetensors','config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.txt']

def fetch(pair):
    key,name=pair
    repo,revision=MODELS[key]
    dest=DIR/key/name
    dest.parent.mkdir(exist_ok=True,parents=True)
    if not dest.exists():
        tmp=dest.with_suffix('.part')
        run(['curl','-fsSL','--retry','3',f'https://huggingface.co/{repo}/resolve/{revision}/{name}','-o',str(tmp)],check=True)
        tmp.replace(dest)

if __name__=='__main__':
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch,[(key,name) for key in MODELS for name in FILES]))
