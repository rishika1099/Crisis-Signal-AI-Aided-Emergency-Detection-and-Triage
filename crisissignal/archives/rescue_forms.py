"""Aggregate only bounded categories from the public Harvey SOS form archive."""
import hashlib
import json
import re
import subprocess
from collections import Counter
from datetime import datetime
from crisissignal.archives.fetch_calls import DATA

URL='https://raw.githubusercontent.com/jshang2/List-wise/master/data/Master%20Rescue%20Doc.xlsx'
SHA='c3f3d8560eb94acbf94f002f08907b06d5d06733932b724f019d6e0b4b99312f'
VOCAB={
    'entrapment':r'trapped|stranded|stuck|roof|attic|upstairs|second floor|can t leave',
    'rescue':r'boat|rescue|rescuing|evacuation|evacuate|pick up|pickup|lift',
    'medical':r'medical|insulin|diabetic|oxygen|hospital|dialysis|medication|wheelchair|disabled|injured|ambulance',
    'vulnerable':r'elderly|senior|baby|babies|infant|kids|children|pregnant|toddler',
    'flood':r'water rising|rising water|waist|chest deep|flooded|flooding|submerged',
    'isolated':r'no power|no food|out of food|no water|no electricity|no service|without power',
}
PATTERNS={k:re.compile(r'\b(?:'+v+r')\b') for k,v in VOCAB.items()}


def categories(text):
    s=' '.join(re.findall('[a-z]+',text.lower()))
    return {k for k,rx in PATTERNS.items() if rx.search(s)}


def summary():
    import openpyxl
    DATA.mkdir(exist_ok=True,parents=True)
    path=DATA/'rescue.xlsx'
    if not path.exists():
        subprocess.run(['curl','-fsSL','--retry','2',URL,'-o',str(path)],check=True)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:
        raise ValueError('Unexpected rescue workbook revision')
    book=openpyxl.load_workbook(path,read_only=True,data_only=True)
    home=set()
    counts=Counter()
    for r in book['Harvey SOS form data'].iter_rows(min_row=2,values_only=True):
        if not isinstance(r[1],datetime):continue
        counts['timestamped']+=1
        if r[3] and r[6]:
            key=tuple(re.findall('[a-z0-9]+',str(r[3]).lower()))+(str(r[6]),)
            counts['repeated_address_zip']+=int(key in home)
            home.add(key)
        text=' '.join(str(r[i]) for i in (12,14,16) if r[i])
        if text:
            counts['comments']+=1
            labels=categories(text)
            counts.update(labels)
            counts['matched']+=int(bool(labels))
    book.close()
    (DATA/'forms.json').write_text(json.dumps(counts,indent=2,sort_keys=True)+'\n')
    return counts


if __name__=='__main__':
    print(summary())
