"""Train independent text models and export compact browser weights."""
import csv
import hashlib
import io
import re
import json
import subprocess
import zipfile

import numpy as np
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from sklearn.svm import LinearSVC

from crisissignal.models.build import ROOT, load, matrix, tokens

DIR = ROOT / 'data/signals'
SOURCES = {
    'claims.zip': ('https://www.cs.ucsb.edu/~william/data/liar_dataset.zip',
                   '611c1addad919743dde15822b87a60bfb760d8f85597f25289e34621800654c7'),
    'media.txt': ('https://raw.githubusercontent.com/MKLab-ITI/image-verification-corpus/5a3d0c6b2fb491dbcaea0e6ddba4dca0997e9ad5/mediaeval2015/devset/tweets.txt',
                  'd22f0c5b12becf4cc80c2b94ea706d8755fb513a579f119247113f33fcf15360'),
    'air.zip': ('https://www.kaggle.com/api/v1/datasets/download/crowdflower/twitter-airline-sentiment',
                'c0dbee48cac32110a607430dc5c1941a1728383adef20a893ded91adbbba2de2'),
}


def fetch():
    DIR.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in SOURCES.items():
        path = DIR / name
        if not path.exists():
            subprocess.run(['curl', '-fsSL', '--retry', '3', url, '-o', str(path)], check=True)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Unexpected data version for {name}')


def distinct(records):
    seen = set()
    for text, label, event in records:
        words = tokens(text)
        key = tuple(words)
        if not words or key in seen:
            continue
        seen.add(key)
        yield dict(words=words, label=label, event=event)


def datasets():
    with zipfile.ZipFile(DIR / 'air.zip') as z:
        rows = csv.DictReader(io.TextIOWrapper(z.open('Tweets.csv'), encoding='utf-8-sig'))
        air = list(distinct((r['text'], r['airline_sentiment'], 'air') for r in rows))
    yield 'sentiment', train_test_split(air, test_size=.2, random_state=42,
                                        stratify=[r['label'] for r in air])
    with (DIR / 'media.txt').open() as f:
        records = [line.rstrip('\r\n').split('\t') for line in f]
    # Event IDs and image filenames contain labels. Use them only to select events.
    media = list(distinct((r[1], r[6], event) for event in ('sandy', 'boston')
                          for r in records if r[3].startswith(event) and r[6] in ('fake', 'real')))
    yield 'media', [[r for r in media if r['event'] == event] for event in ('sandy', 'boston')]
    states = set(('Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|'
                  'Georgia|Hawaii|Idaho|Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|'
                  'Massachusetts|Michigan|Minnesota|Mississippi|Missouri|Montana|Nebraska|Nevada|New Hampshire|'
                  'New Jersey|New Mexico|New York|North Carolina|North Dakota|Ohio|Oklahoma|Oregon|'
                  'Pennsylvania|Rhode Island|South Carolina|South Dakota|Tennessee|Texas|Utah|Vermont|'
                  'Virginia|Washington|West Virginia|Wisconsin|Wyoming|Washington, D.C.').split('|'))
    truth = {'pants-fire':'false', 'false':'false', 'true':'true'}
    with zipfile.ZipFile(DIR / 'claims.zip') as z:
        rows = [line.split('\t') for split in ('train','valid','test')
                for line in z.read(split+'.tsv').decode().splitlines()]
    claims = list(distinct((r[2],truth[r[1]],r[4]) for r in rows if r[6] in states
                           and r[1] in truth and re.search('tweet|twitter', r[13], re.I)))
    folds = StratifiedGroupKFold(4, shuffle=True, random_state=42)
    idx = next(folds.split(claims,[r['label'] for r in claims],[r['event'] for r in claims]))
    yield 'claims', [[claims[i] for i in part] for part in idx]
    train, _, test = load()
    yield 'topic', [train, test]


def fit(name, train, test):
    raw = matrix(train)
    ids = np.flatnonzero(np.asarray(raw.getnnz(axis=0)) >= (1 if name=='claims' else 4))
    tf = TfidfTransformer(sublinear_tf=True)
    x = tf.fit_transform(raw[:, ids])
    xt = tf.transform(matrix(test)[:, ids])
    y = [r['label'] for r in train]
    yt = [r['label'] for r in test]
    svc = LinearSVC(class_weight='balanced', dual=True, random_state=42, max_iter=5000).fit(x, y)
    classes = svc.classes_.tolist()
    pred = svc.predict(xt)
    report = classification_report(yt, pred, output_dict=True, zero_division=0)
    majority = max(classes, key=y.count)
    stats = dict(train=len(y), test=len(yt), accuracy=report['accuracy'],
                 macro=report['macro avg']['f1-score'], baseline=yt.count(majority)/len(yt),
                 confusion=confusion_matrix(yt, pred, labels=classes).tolist())
    print(name, classes, {k: v for k,v in stats.items() if k != 'confusion'})
    np.save(DIR / (name+'.npy'), svc.decision_function(xt))
    weights = np.column_stack((tf.idf_, svc.coef_.T)).round(9)
    return dict(weights={int(i): w for i,w in zip(ids,weights.tolist())},
                bias=svc.intercept_.tolist(), labels=classes, stats=stats)


if __name__ == '__main__':
    fetch()
    result = {name: fit(name, *pair) for name, pair in datasets()}
    (DIR / 'models.json').write_text(json.dumps(result, separators=(',', ':'), allow_nan=False))
