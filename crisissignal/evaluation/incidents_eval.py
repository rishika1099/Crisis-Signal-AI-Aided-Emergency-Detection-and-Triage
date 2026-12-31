"""Incident reference catalog is consumed only by evaluation."""

import csv, json, sys, hashlib
from contextlib import redirect_stdout
from pathlib import Path
from datetime import datetime
from collections import Counter
import numpy as np
from zoneinfo import ZoneInfo
from crisissignal.network.early_review import decide, apply_decisions
from sklearn.linear_model import LogisticRegression
from crisissignal.archives.trec_data import ROOT, load, congress_rows
from crisissignal.archives.fetch_calls import DATA
from crisissignal.network.incidents import (
    detect,
    parse,
    consolidate,
    review_time,
    review_cards,
    sparse_reviews,
    append_sparse,
    locality_index,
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
    city_holdout(2020)
    city_holdout(2019)
    congress_rows(FRESH_DAYS, fetch=True)
    city_index.build_localities()
    traffic_sample(fetch=True)
    congress_rows(SHOOTING_DAYS, fetch=True)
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


# Frozen after development on the Massachusetts and California replay.
UNSEEN = {
    "parkland": ("2018-02-14T14:21-05:00", "shooting", {"parkland"}),
    "lilac": ("2017-12-07T11:15-08:00", "fire", {"bonsall", "fallbrook"}),
    "holy": (
        "2018-08-06T13:20-07:00",
        "fire",
        {"holy jim canyon", "lake elsinore", "trabuco canyon"},
    ),
    "klamathon": ("2018-07-05T12:31-07:00", "fire", {"hornbrook"}),
    "saddle_ridge": (
        "2019-10-10T21:02-07:00",
        "fire",
        {"sylmar", "los angeles", "porter ranch"},
    ),
}
SHOOTINGS = {
    "parkland": UNSEEN["parkland"],
    "santa_fe": ("2018-05-18T07:30-05:00", "shooting", {"santa fe"}),
    "annapolis": ("2018-06-28T14:34-04:00", "shooting", {"annapolis"}),
    "jacksonville": ("2018-08-26T13:34-04:00", "shooting", {"jacksonville"}),
    "cincinnati": ("2018-09-06T09:10-04:00", "shooting", {"cincinnati"}),
    "virginia_beach": ("2019-05-31T16:03-04:00", "shooting", {"virginia beach"}),
}
SHOOTING_DAYS = {start[:10] for start, _, _ in SHOOTINGS.values()}
NEW_EVENTS = {
    "flSchoolShooting2018",
    "trecisSB20191010saddleridgewildfire2019",
    "trecisSB20171207lilacwildfire2017",
    "trecisSB20180805holywildfire2018",
    "trecisSB20180723klamathonwildfire2018",
}


FRESH_US = {
    "southaven": ("2019-07-30T06:30-05:00", "shooting", {"southaven"}),
    "midland_odessa": ("2019-08-31T15:17-05:00", "shooting", {"midland", "odessa"}),
    "pensacola": ("2019-12-06T06:51-06:00", "shooting", {"pensacola"}),
    "boulder": ("2021-03-22T14:30-06:00", "shooting", {"boulder"}),
    "orange": ("2021-03-31T17:34-07:00", "shooting", {"orange"}),
    "buffalo": ("2022-05-14T14:32-04:00", "shooting", {"buffalo"}),
    "dupont": ("2017-12-18T07:34-08:00", "crash", {"dupont", "du pont"}),
    "crozet": ("2018-01-31T11:16-05:00", "crash", {"crozet"}),
    "cayce": ("2018-02-04T02:27-05:00", "crash", {"cayce"}),
    "miami": ("2018-03-15T13:46-04:00", "collapse", {"miami", "sweetwater"}),
    "merrimack": (
        "2018-09-13T16:00-04:00",
        "explosion",
        {"lawrence", "andover", "north andover"},
    ),
}
FRESH_DAYS = {start[:10] for start, _, _ in FRESH_US.values()} | {"2021-04-01"}


def holdout_rows(unseen=False):

    ids = set()
    r = []

    def put(t, uid):
        uid = str(uid)
        if not t or not uid.isdecimal() or int(uid) < 10**15 or uid in ids:
            return
        ids.add(uid)
        r.append(dict(text=t, idx=len(r), time=time_ms(dict(tweet_id=uid)) // 1000))

    events = (
        NEW_EVENTS
        if unseen
        else {
            "trecisSB20171204thomaswildfire2017",
            "trecisSB20181107Woolseywildfire2018",
            "trecisSB20191025kincadewildfire2019",
        }
    )
    for file in (("labels.gz", "test.gz") if unseen else ("test.gz",)):
        for e in load(file):
            if e["eventid"] in events:
                for t in e["tweets"]:
                    put(t.get("postText"), t["postID"])
    if unseen:
        return r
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


def evaluate_sparse(
    rows, groups, updates, reference, report, cards=None, event_days=None
):
    baseline = [
        (t, c.place, c.kind)
        for i, c in enumerate(groups)
        if (t := review_time(c, i in updates)) is not None
    ]
    provisional = list(sparse_reviews(rows, baseline))
    alerts = [(c.members[-1]["time"], c.place, c.kind) for c in provisional]
    report["sparse"] = match(baseline + alerts, reference)
    report["shooting_priority"] = match(
        baseline + [a for a in alerts if a[2] == "shooting"], reference
    )
    report["pairs"] = sum(len(c.members) == 2 for c in provisional)
    report["added_by_kind"] = dict(Counter(c.kind for c in provisional))
    report["window_posts"] = {
        name: sum(
            0 <= r["time"] - datetime.fromisoformat(start).timestamp() <= 21600
            for r in rows
        )
        for name, (start, _, _) in reference.items()
    }
    plan = decide(rows, groups, updates, provisional)
    final, decisions, reasons, leads, parents = plan
    before = report["sparse"]
    after = match(final, reference)
    report["early"] = after
    a, b = before["seconds"], after["seconds"]
    common = a.keys() & b.keys()
    audit = dict(
        unlocated_before=sum(not p for t, p, k in baseline + alerts),
        unlocated_after=sum(not p for t, p, k in final),
        filtered=dict(reasons),
        leads=len(leads),
        followups=len(parents),
        lost=len(a.keys() - b.keys()),
        gained=len(b.keys() - a.keys()),
        earlier=sum(b[k] < a[k] for k in common),
        delayed=sum(b[k] > a[k] for k in common),
        paired_saved_seconds=sum(a[k] - b[k] for k in common),
    )
    if event_days:

        def control(t):
            return (
                datetime.fromtimestamp(t, ZoneInfo("America/New_York"))
                .date()
                .isoformat()
                not in event_days
            )

        audit.update(
            control_posts=sum(control(r["time"]) for r in rows),
            control_before=sum(control(t) for t, p, k in baseline + alerts),
            control_after=sum(control(t) for t, p, k in final),
        )
    report["review_audit"] = audit
    if cards is not None:
        apply_decisions(append_sparse(cards, provisional), plan)
    return provisional


def traffic_sample(fetch=False):
    import re, subprocess

    path = DATA / "traffic.csv"
    if fetch and not path.exists():
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "https://gist.githubusercontent.com/davidedup/b2545e4d10112094730eaa73a6cfda92/raw/twitter_dados.csv",
                "-o",
                str(path),
            ],
            check=True,
        )
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "ff7e21d6e3d1e099d2883cd3193b132300de516ce5ad27d24f258dde55f5bc3e"
    ):
        raise ValueError("Traffic sample changed")
    # Independent location screen. Source labels denote traffic relevance only.
    us = re.compile(
        r"\b(?:Brooklyn|New York|Queens|Bronx|Manhattan|NYC|New Jersey|Philadelphia|Boston|Florida|Seattle|Chicago|California|Texas|Los Angeles|San Francisco|Miami|Dallas|Houston|Atlanta|Las Vegas|Orlando|Washington DC|San Diego|Denver|Baltimore|Detroit|Phoenix|Portland OR|San Jose|Pittsburgh|Minneapolis|Indianapolis|Cleveland|Nashville|Cincinnati|Jacksonville|Tampa|Sacramento|Memphis|Louisville|San Antonio)\b",
        re.I,
    )
    examples = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            if us.search(r["text"]):
                examples.setdefault(r["text"], int(r["category"]))
    return examples


def traffic_check(blocked):
    from crisissignal.models.build import tokens

    index = locality_index()
    counts = Counter(
        positive=0,
        negative=0,
        baseline_positive=0,
        baseline_negative=0,
        sparse_positive=0,
        sparse_negative=0,
    )
    seen = set(blocked)
    for text, label in traffic_sample().items():
        key = " ".join(tokens(text))
        if key in seen:
            continue
        seen.add(key)
        category = "positive" if label else "negative"
        counts[category] += 1
        row = dict(text=text, idx=0, time=0)
        # A singleton can enter the baseline only through a direct danger cue.
        candidate = parse(row, set())
        direct = candidate and candidate["role"] == "danger" and not candidate["rt"]
        if direct:
            counts["baseline_" + category] += 1
        if direct or any(sparse_reviews([row], [], index)):
            counts["sparse_" + category] += 1
    return dict(counts)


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
    evaluate_sparse(test, groups, updates, REFERENCE, out, cards=cards)
    blocked = texts[0] | texts[1]
    fresh = holdout_rows()
    rows = [r for r in fresh if not (p := parse(r, set())) or p["text"] not in blocked]
    fresh_groups = detect(rows, classify)
    extra, links = compare(fresh_groups, HOLDOUT)
    evaluate_sparse(rows, fresh_groups, links, HOLDOUT, extra)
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
    original = cards[: len(groups)]
    out["tiers"] = dict(Counter(c["tier"] for c in original))
    out["graph"] = dict(
        broadcasts=sum(c["broadcast"] for c in original),
        rapid_pairs=sum(c["bursts"] for c in original),
        posts=sum(c["posts"] for c in original),
        linked=sum(bool(c["links"]) for c in original),
        accounts=sum(c["network"]["mentions"] for c in original),
        co_mentions=sum(c["network"]["coMentions"] for c in original),
        directed=sum(c["network"]["directed"] for c in original),
        edges=dict(sum((Counter(c["links"]) for c in original), Counter())),
    )
    from crisissignal.models.build import tokens

    blocked = {" ".join(tokens(r["text"])) for r in train + test + fresh}
    assert NEW_EVENTS.isdisjoint(DEV | TEST)
    new = holdout_rows(unseen=True)
    sample = [r for r in new if " ".join(tokens(r["text"])) not in blocked]
    unseen_groups = detect(sample, classify)
    result, links = compare(unseen_groups, UNSEEN)
    evaluate_sparse(sample, unseen_groups, links, UNSEEN, result)
    result.update(
        test=len(sample), references=len(UNSEEN), excluded=len(new) - len(sample)
    )
    out["unseen"] = result
    out["traffic_singletons"] = traffic_check(
        blocked | {" ".join(tokens(r["text"])) for r in sample}
    )
    blocked.update(" ".join(tokens(r["text"])) for r in sample)
    days = congress_rows(SHOOTING_DAYS)
    stream = [r for r in days if " ".join(tokens(r["text"])) not in blocked]
    day_groups = detect(stream, classify)
    day_report, links = compare(day_groups, SHOOTINGS)
    extra_cards = evaluate_sparse(
        stream, day_groups, links, SHOOTINGS, day_report, event_days=SHOOTING_DAYS
    )

    def control(t):
        return (
            datetime.fromtimestamp(t, ZoneInfo("America/New_York")).date().isoformat()
            not in SHOOTING_DAYS
        )

    day_report["control_posts"] = sum(control(r["time"]) for r in stream)
    day_report["control_baseline"] = sum(
        control(t)
        for i, c in enumerate(day_groups)
        if (t := review_time(c, i in links)) is not None
    )
    day_report["control_added"] = sum(
        control(c.members[-1]["time"]) for c in extra_cards
    )
    day_report["window_mentions"] = {}
    for name, (start, _, places) in SHOOTINGS.items():
        t = datetime.fromisoformat(start).timestamp()
        day_report["window_mentions"][name] = sum(
            0 <= r["time"] - t <= 21600
            and any(place in r["text"].lower() for place in places)
            for r in stream
        )
    day_report.update(
        test=len(stream), references=len(SHOOTINGS), excluded=len(days) - len(stream)
    )
    out["congress"] = day_report
    blocked.update(" ".join(tokens(r["text"])) for r in days)
    raw = congress_rows(FRESH_DAYS)
    # Exclude the Cincinnati date that also falls one week before Merrimack.
    sample = [
        r
        for r in raw
        if " ".join(tokens(r["text"])) not in blocked
        and datetime.fromtimestamp(r["time"], ZoneInfo("America/New_York"))
        .date()
        .isoformat()
        not in SHOOTING_DAYS
    ]
    groups = detect(sample, classify)
    fresh_report, links = compare(groups, FRESH_US)
    evaluate_sparse(
        sample, groups, links, FRESH_US, fresh_report, event_days=FRESH_DAYS
    )
    fresh_report.update(
        test=len(sample), excluded=len(raw) - len(sample), references=len(FRESH_US)
    )
    out["fresh_us"] = fresh_report
    out["nyc_shootings_2019"] = city_incidents(year=2019)
    out["nyc_crashes_2019"] = city_incidents(True, year=2019)
    out["nyc_shootings_2020"] = city_incidents(year=2020)
    out["nyc_crashes_2020"] = city_incidents(True, year=2020)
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
    links = consolidate(groups)
    cards = review_cards(groups, links)
    baseline = [
        (c["reviewTime"], c["place"], c["kind"])
        for c in cards
        if c["reviewTime"] is not None
    ]
    sparse = list(sparse_reviews(rows, baseline))
    return apply_decisions(
        append_sparse(cards, sparse), decide(rows, groups, links, sparse)
    )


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
