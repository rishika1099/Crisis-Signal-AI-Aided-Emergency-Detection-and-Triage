from crisissignal.models.context_vectors import encode,DIR,MODELS
from crisissignal.models.intent_examples import examples
import numpy as np
from hashlib import sha256


def get_examples(check=False):
    texts,y=zip(*examples(check))
    key=sha256(repr(texts).encode()).hexdigest()
    path=DIR/('intent_'+key+'.npy')
    if not path.exists():
        np.save(path,np.hstack([encode(texts,k) for k in MODELS]))
    return texts,np.load(path),np.array(y)

if __name__=='__main__':
    get_examples()
    get_examples(True)
