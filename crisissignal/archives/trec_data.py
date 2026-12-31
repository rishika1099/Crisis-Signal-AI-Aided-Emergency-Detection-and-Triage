"""Rebuild the US event split from Glasgow's human TREC-IS assessments."""
from pathlib import Path
import gzip, hashlib, json, re, subprocess
from collections import Counter
from crisissignal.models.build import tokens

ROOT=Path(__file__).resolve().parents[2]/'data'/'extra'
SOURCES={
    'labels.gz':('2018-2020B','6f101d78d59dd2e57f1c25e1f374e1c04951443cb2c58e18093ad7de7ec88df9'),
    'test.gz':('2021A-2021B','0979b4dca87ae7ee68037a98a4f8dca02799ea1ba841323bbb48b601b45c2487')}
TRAIN=set("""hurricaneBarry2020 covidNYC2020 covidHouston2020 covidDC2020
daytonOhioShooting2020 covidSeattle2020 edenvilleDamFailure2020 gilroygarlicShooting2020
covidPhoenix2020 coloradoStemShooting2019 elPasoWalmartShooting2020
sandiegoSynagogueShooting2019 texasAMCommerceShooting2020 covidJacksonville2020
covidWashingtonState2020 covidAtlanta2020 sanFranciscoPierFire2020
tennesseeTornadoOutbreak2020 shootingDallas2017 brooklynBlockPartyShooting2020
baltimoreFlashFlood2020 houstonExplosion2020""".split())
TEST={'trecisSB20171204thomaswildfire2017','trecisSB20191025kincadewildfire2019',
      'trecisSB2019saugushighschoolshooting','trecisSB2019durhamgasexplosion',
      'trecisSB2020eastertornadooutbreak'}
URBAN={'elPasoWalmartShooting2020','brooklynBlockPartyShooting2020','houstonExplosion2020'}
TRAIN.difference_update(URBAN)
TEST.update(URBAN)
NAMES=['Request','Offer or available service','Discussion','Other']


def role(categories):
    c=set(categories)
    if c & {'SearchAndRescue','GoodsServices'}:return 0
    if 'ServiceAvailable' in c:return 1
    if 'Discussion' in c:return 2
    return 3


def key(words):
    return tuple(words[1:] if words[:1]==['rt'] else words)


def load(file):
    release,digest=SOURCES[file]
    path=ROOT/file
    if not path.exists():
        ROOT.mkdir(exist_ok=True,parents=True)
        url=f'https://www.dcs.gla.ac.uk/~richardm/TREC_IS/2021/TRECIS-{release}.json.gz'
        subprocess.run(['curl','-fsSL','--retry','2',url,'-o',str(path)],check=True)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError('Archive hash mismatch')
    with gzip.open(path) as f:return json.load(f)['events']


def collect(background=False,urban=False):
    from crisissignal.models.tune import corpus
    old=corpus()[0]
    ids={r['tweet_id'] for r in old}
    seen={key(r['words']) for r in old}
    rows=[]
    other=[]
    remainder=[]
    for file,events in [('labels.gz',TRAIN|URBAN),('test.gz',TEST-URBAN)]:
        archive=load(file)
        assert events <= {e['eventid'] for e in archive}
        for e in archive:
            event=e['eventid']
            if event not in events:continue
            for tweet in e['tweets']:
                text=tweet.get('postText') or ''
                words=tokens(text)
                uid=str(tweet['postID'])
                if uid in ids or not key(words) or key(words) in seen:continue
                ids.add(uid)
                seen.add(key(words))
                label=role(tweet['postCategories'])
                target=rows
                if file=='labels.gz' and label==3:
                    if int(hashlib.sha256(uid.encode()).hexdigest(),16)%6==0:
                        target=other
                    elif event in URBAN:
                        target=remainder
                    else:continue
                target.append(dict(text=re.sub(r'https?://\S+|@[a-zA-Z0-9_]+',' ',text).strip(),
                                 words=words,event=event,tweet_id=uid,role=label))
    if urban:return remainder
    return other if background else rows


if __name__=='__main__':
    from crisissignal.models.context_vectors import vectors
    import sys
    rows=collect('--background' in sys.argv)
    for group in [TRAIN,TEST]:
        print(len({r['event'] for r in rows if r['event'] in group}),Counter(r['role'] for r in rows if r['event'] in group),flush=True)
    vectors(rows)


def congress_rows(dates, fetch=False):
    """Historical daily files only, including same-weekday controls a week earlier."""
    from datetime import date, timedelta
    from crisissignal.archives.fetch_calls import DATA
    from crisissignal.network.evidence import time_ms

    revision = "f5c837de11a67f07a8a8565d2961202c28885155"
    days = {date.fromisoformat(day) - timedelta(days=offset)
            for day in dates for offset in (0, 7)}
    seen = set()
    rows = []
    for day in sorted(days):
        path = DATA / f"congress-{day}.json"
        if fetch and not path.exists():
            url = f"https://raw.githubusercontent.com/alexlitel/congresstweets/{revision}/data/{day}.json"
            raw = subprocess.check_output(["curl", "-fsSL", "--retry", "2", url])
            json.loads(raw)
            path.write_bytes(raw)
        for item in json.loads(path.read_bytes()):
            uid = str(item["id"])
            if uid in seen or not item["text"]:
                continue
            seen.add(uid)
            rows.append(dict(text=item["text"], idx=len(rows), author_id=item["screen_name"],
                             time=time_ms(dict(tweet_id=uid)) // 1000))
    return rows
