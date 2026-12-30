"""Incident reference catalog is consumed only by evaluation."""

import csv, json, sys, hashlib
from contextlib import redirect_stdout
from pathlib import Path
from datetime import datetime
from collections import Counter
import numpy as np
from sklearn.linear_model import LogisticRegression
from crisissignal.archives.trec_data import ROOT, load
from crisissignal.archives.fetch_calls import DATA
from crisissignal.network.incidents import (
    detect,
    parse,
    consolidate,
    review_time,
    review_cards,
)
from crisissignal.network.evidence import time_ms
from crisissignal.models.context_vectors import vectors

from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from crisissignal.network.call_linkage import city_incidents
from crisissignal.archives.fetch_calls import city_holdout

DEV = {
    "trecisSB2018pittsburghsynagogueshooting",
    "sandiegoSynagogueShooting2019",
    "gilroygarlicShooting2020",
    "houstonExplosion2020",
    "trecisCB20200127houstonexplosion2020",
    "shootingDallas2017",
}
TEST = {
    "daytonOhioShooting2020",
    "elPasoWalmartShooting2020",
    "coloradoStemShooting2019",
    "texasAMCommerceShooting2020",
    "sanFranciscoPierFire2020",
    "trecisSB2019durhamgasexplosion",
    "trecisSB2019saugushighschoolshooting",
    "brooklynBlockPartyShooting2020",
    "trecisCBbrooklynblockpartyshooting2019",
}
ARCHIVES = {
    "2013_la_airport-shootings",
    "2013_ny_train-crash",
    "2013_west-texas_explosion",
}
# Approximate local first report or incident time, plus UTC offset.
REFERENCE = {
    "dayton": ("2019-08-04T01:04-04:00", "shooting", {"dayton"}),
    "el_paso": ("2019-08-03T10:39-06:00", "shooting", {"el paso"}),
    "stem": ("2019-05-07T13:52-06:00", "shooting", {"highlands ranch"}),
    "commerce": ("2020-02-03T10:30-06:00", "shooting", {"commerce"}),
    "pier": ("2020-05-23T04:17-07:00", "fire", {"san francisco"}),
    "durham": ("2019-04-10T10:06-04:00", "explosion", {"durham"}),
    "saugus": ("2019-11-14T07:38-08:00", "shooting", {"saugus", "santa clarita"}),
    "brooklyn": ("2019-07-27T23:00-04:00", "shooting", {"brownsville", "brooklyn"}),
    "lax": ("2013-11-01T09:20-07:00", "shooting", {"lax", "los angeles"}),
    "metro_north": (
        "2013-12-01T07:19-05:00",
        "crash",
        {"bronx", "new york", "nyc", "new york city"},
    ),
    "west": ("2013-04-17T19:51-05:00", "explosion", {"west texas"}),
}


def prepare():
    from crisissignal.archives import city_index, fetch_context, urban
    from crisissignal.archives.trec_data import SOURCES

    city_holdout()
    city_holdout(2021)
    if not (DATA / "cities.json").exists():
        city_index.build()
    for name in SOURCES:
        load(name)
    for split in ("train", "dev", "test"):
        urban.topic_path(split)
    for model in fetch_context.MODELS:
        for name in fetch_context.FILES:
            fetch_context.fetch((model, name))


def archive():
    train, test = [], []
    ids = set()

    def add(dest, t, uid, label=None):
        uid = str(uid)
        if not t or uid in ids or not uid.isdigit() or int(uid) < 10**15:
            return
        ids.add(uid)
        dest.append(
            dict(
                text=t,
                idx=len(dest),
                time=time_ms(dict(tweet_id=uid)) // 1000,
                label=label,
            )
        )

    for groups, dest in [(DEV, train), (TEST, test)]:
        for file in ("labels.gz", "test.gz"):
            for e in load(file):
                if e["eventid"] not in groups:
                    continue
                for t in e["tweets"]:
                    tags = set(t["postCategories"])
                    add(
                        dest,
                        t.get("postText"),
                        t["postID"],
                        (
                            bool(
                                tags
                                & {
                                    "News",
                                    "EmergingThreats",
                                    "FirstPartyObservation",
                                    "OriginalEvent",
                                    "SearchAndRescue",
                                    "ThirdPartyObservation",
                                }
                            )
                            and "Irrelevant" not in tags
                            if dest is train
                            else None
                        ),
                    )
    for split in ("train", "dev", "test"):
        with (ROOT / (split + ".tsv")).open() as f:
            for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                if r["event"] in ARCHIVES:
                    add(test, r["text"], r["id"])
    return train, test


def embeds(texts):
    ids = dict.fromkeys(texts)
    rows = [dict(text=t, tweet_id=hashlib.sha256(t.encode()).hexdigest()) for t in ids]
    enc = np.hstack(list(vectors(rows).values()))
    lookup = dict(zip(ids, enc))
    return np.array([lookup[t] for t in texts])


def train_model(rows):
    posts = [(p["text"], r["label"]) for r in rows if (p := parse(r, set()))]
    x = embeds([t for t, _ in posts])
    y = np.array([v for _, v in posts])
    clf = LogisticRegression(C=2, max_iter=400, class_weight="balanced").fit(x, y)
    np.savez(DATA / "social.npz", coef=clf.coef_[0], bias=clf.intercept_[0])


def classify(texts):
    x = embeds(texts)
    with np.load(DATA / "social.npz") as m:
        score = x @ m["coef"] + m["bias"]
    return 1 / (1 + np.exp(-score)), normalize(x)


def match(alerts, reference=REFERENCE):
    """First matching alert wins. Count repeats as extra reviews."""
    hits = {}
    repeats = 0
    for t, location, kind in sorted(alerts, key=lambda a: a[0]):
        for name, (start, k, places) in reference.items():
            dt = t - int(datetime.fromisoformat(start).timestamp())
            if k == kind and location in places and 0 <= dt <= 21600:
                if name in hits:
                    repeats += 1
                else:
                    hits[name] = dt
                break
    return dict(
        within30=sum(v <= 1800 for v in hits.values()),
        within60=sum(v <= 3600 for v in hits.values()),
        median_seconds=float(np.median(list(hits.values()))) if hits else -1,
        alerts=len(alerts),
        matched=len(hits),
        repeat=repeats,
        unmatched=len(alerts) - len(hits),
        shootings=sum(reference[n][1] == "shooting" for n in hits),
        seconds=hits,
        missed=len(reference) - len(hits),
    )


HOLDOUT = {
    "marathon": ("2013-04-15T14:49-04:00", "explosion", {"boston"}),
    "mit": ("2013-04-18T22:25-04:00", "shooting", {"cambridge"}),
    "watertown": ("2013-04-19T00:44-04:00", "shooting", {"watertown"}),
    "thomas": ("2017-12-04T18:28-08:00", "fire", {"santa paula", "ventura"}),
    "woolsey": ("2018-11-08T14:24-08:00", "fire", {"simi valley", "thousand oaks"}),
    "kincade": ("2019-10-23T21:27-07:00", "fire", {"geyserville", "healdsburg"}),
}


def holdout_rows():
    ids = set()
    r = []

    def put(t, uid):
        uid = str(uid)
        if not t or not uid.isdecimal() or int(uid) < 10**15 or uid in ids:
            return
        ids.add(uid)
        r.append(dict(text=t, idx=len(r), time=time_ms(dict(tweet_id=uid)) // 1000))

    for e in load("test.gz"):
        if e["eventid"] in {
            "trecisSB20171204thomaswildfire2017",
            "trecisSB20181107Woolseywildfire2018",
            "trecisSB20191025kincadewildfire2019",
        }:
            for t in e["tweets"]:
                put(t.get("postText"), t["postID"])
    for part in ("train", "dev", "test"):
        with (ROOT / (part + ".tsv")).open() as f:
            for x in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                if x["event"] in {
                    "2013_boston_bombings",
                    "2013_boston_bombings-ontopic",
                }:
                    put(x["text"], x["id"])
    return r


def compare(groups, reference):
    updates = consolidate(groups)
    raw = [
        (c.alerts["volume"], c.place, c.kind) for c in groups if "volume" in c.alerts
    ]
    queue = [
        (t, c.place, c.kind)
        for i, c in enumerate(groups)
        if (t := review_time(c, i in updates)) is not None
    ]
    before = match(raw, reference)
    after = match(queue, reference)

    def audit(alerts, scores):
        late = unknown = 0
        for t, place, kind in alerts:
            if not place:
                unknown += 1
                continue
            gaps = [
                t - int(datetime.fromisoformat(start).timestamp())
                for start, k, places in reference.values()
                if k == kind and place in places
            ]
            if any(gap > 21600 for gap in gaps) and not any(
                0 <= gap <= 21600 for gap in gaps
            ):
                late += 1
        return dict(
            repeats=scores["repeat"],
            late=late,
            unlocated=unknown,
            other=scores["unmatched"] - scores["repeat"] - late - unknown,
        )

    lost = before["seconds"].keys() - after["seconds"].keys()
    delayed = sum(
        t > before["seconds"][key]
        for key, t in after["seconds"].items()
        if key in before["seconds"]
    )
    return (
        dict(
            volume=before,
            merged=after,
            audit=audit(raw, before),
            remaining=audit(queue, after),
            lost=len(lost),
            delayed=delayed,
            reasons=dict(Counter(reason for _, reason in updates.values())),
            reopened=len(updates) + len(queue) - len(raw),
        ),
        updates,
    )


def run():
    train, test = archive()
    assert not DEV & TEST
    texts = [
        {p["text"] for r in rows if (p := parse(r, set()))} for rows in (train, test)
    ]
    if texts[0] & texts[1]:
        raise ValueError("Cross-split normalized duplicate")
    train_model(train)
    groups = detect(test, classify)
    out = dict(
        train=len(train),
        test=len(test),
        references=len(REFERENCE),
        clusters=len(groups),
    )
    out["individual"] = match(
        [
            (r["time"], c.place, c.kind)
            for c in groups
            for r in c.members
            if (r["role"] == "danger" and not r["rt"])
            or (r["role"] in ("report", "witness", "danger") and r["score"] >= 0.5)
        ]
    )
    for mode in ("text", "volume", "dedup", "network"):
        out[mode] = match(
            [(c.alerts[mode], c.place, c.kind) for c in groups if mode in c.alerts]
        )
    comparison, updates = compare(groups, REFERENCE)
    out.update(comparison)
    cards = review_cards(groups, updates)
    blocked = texts[0] | texts[1]
    fresh = holdout_rows()
    rows = [r for r in fresh if not (p := parse(r, set())) or p["text"] not in blocked]
    fresh_groups = detect(rows, classify)
    extra, _ = compare(fresh_groups, HOLDOUT)
    coverage = {}
    for name, (start, kind, places) in HOLDOUT.items():
        t = int(datetime.fromisoformat(start).timestamp())
        # Temporal coverage is an upper bound. Nearby events can share a window.
        posts = [r for r in rows if 0 <= r["time"] - t <= 21600]
        candidates = [
            r
            for c in fresh_groups
            if c.kind == kind and c.place in places
            for r in c.members
            if 0 <= r["time"] - t <= 21600
        ]
        coverage[name] = dict(posts=len(posts), same_place_kind=len(candidates))
    extra["coverage"] = coverage
    extra.update(
        test=len(rows), excluded=len(fresh) - len(rows), references=len(HOLDOUT)
    )
    out["holdout"] = extra
    out["tiers"] = dict(Counter(c["tier"] for c in cards))
    out["graph"] = dict(
        broadcasts=sum(c["broadcast"] for c in cards),
        rapid_pairs=sum(c["bursts"] for c in cards),
        posts=sum(c["posts"] for c in cards),
        linked=sum(bool(c["links"]) for c in cards),
        accounts=sum(c["network"]["mentions"] for c in cards),
        co_mentions=sum(c["network"]["coMentions"] for c in cards),
        directed=sum(c["network"]["directed"] for c in cards),
        edges=dict(sum((Counter(c["links"]) for c in cards), Counter())),
    )
    out["nyc_shootings"] = city_incidents()
    out["nyc_crashes"] = city_incidents(True)
    out["nyc_shootings_2021"] = city_incidents(year=2021)
    out["nyc_crashes_2021"] = city_incidents(True, year=2021)
    (DATA / "incidents.json").write_text(json.dumps(out, indent=2) + "\n")
    (DATA / "cards.json").write_text(json.dumps(cards))
    render(cards, out)
    for k in ("volume", "network", "nyc_shootings", "nyc_crashes"):
        print(k, out[k])


def render(cards, report):
    html = (
        Path(__file__).resolve().parents[1] / "dashboard" / "incidents.html"
    ).read_text()
    payload = json.dumps(dict(cards=cards, results=report), allow_nan=False).replace(
        "<", "\\u003c"
    )
    (DATA / "incidents.html").write_text(html.replace("/*ARCHIVE*/", payload))


def analyze(items):
    if not isinstance(items, list):
        raise ValueError("Expected a JSON array")
    rows = []
    seen = set()
    for i, r in enumerate(items):
        if not isinstance(r, dict) or not isinstance(r.get("text"), str):
            raise ValueError("Each post needs text")
        uid = str(r.get("tweet_id", ""))
        if (
            not uid.isdecimal()
            or not 10**15 <= int(uid) < 2**63
            or uid != str(int(uid))
            or uid in seen
        ):
            raise ValueError("Expected unique Twitter snowflake IDs")
        seen.add(uid)
        rows.append(dict(r, idx=i, time=time_ms(r) // 1000))
    groups = detect(rows, classify)
    return review_cards(groups, consolidate(groups))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        if "--fetch" in sys.argv:
            prepare()
        elif "--batch" in sys.argv:
            with redirect_stdout(sys.stderr):
                cards = analyze(json.load(sys.stdin))
            print(json.dumps(cards, allow_nan=False))
        else:
            run()
