"""Assemble blinded labeling packets locally. No tweet text is stored in Git."""

import csv
import hashlib
import re
import json
from pathlib import Path
from collections import Counter
from crisissignal.archives.trec_data import load, key
from crisissignal.models.build import tokens, BASE

ROOT = BASE.parent / "intent_us"
ROOT.mkdir(exist_ok=True, parents=True)
DFE = "https://raw.githubusercontent.com/shahp7575/disaster-tweets/master/socialmedia-disaster-tweets-DFE.csv"
DIGEST = "9c6e3d4312d0ae54b9197f2d06fcf44f09936bc78a14ff07902d1d59c9e857c5"
# Keep every source for a physical incident on the same side.
EVENTS = {
    "brooklynBlockPartyShooting2020": "brooklyn",
    "trecisCBbrooklynblockpartyshooting2019": "brooklyn",
    "elPasoWalmartShooting2020": "el_paso",
    "shootingDallas2017": "dallas",
    "daytonOhioShooting2020": "dayton",
    "coloradoStemShooting2019": "stem",
    "texasAMCommerceShooting2020": "commerce",
    "gilroygarlicShooting2020": "gilroy",
    "trecisSB2019saugushighschoolshooting": "saugus",
    "trecisSB2018pittsburghsynagogueshooting": "pittsburgh",
    "trecisSB2019durhamgasexplosion": "durham",
    "houstonExplosion2020": "houston",
    "trecisCB20200127houstonexplosion2020": "houston",
    "sanFranciscoPierFire2020": "pier",
    "edenvilleDamFailure2020": "dam",
    "baltimoreFlashFlood2020": "baltimore",
    "trecisSB20171204thomaswildfire2017": "thomas",
    "trecisSB20171207lilacwildfire2017": "lilac",
    "tennesseeTornadoOutbreak2020": "tennessee",
    "trecisCB20200506tnderecho2020": "derecho",
}
TOPICS = {
    "2013_ny_train-crash": "metro_north",
    "2013_la_airport-shootings": "lax",
    "2013_boston_bombings": "boston",
    "2013_oklahoma_tornado-ontopic": "oklahoma",
}
HUM = {
    "hurricane_harvey_2017": "harvey",
    "hurricane_florence_2018": "florence",
    "maryland_floods_2018": "maryland",
    "midwestern_us_floods_2019": "midwest",
}
NEW = {"theater", "denver", "dc_rail", "oklahoma", "joplin", "sandy"}
HOLD = {
    "pittsburgh",
    "stem",
    "saugus",
    "el_paso",
    "dayton",
    "houston",
    "metro_north",
    "baltimore",
    "lilac",
    "florence",
}
LIMIT = {"harvey": 55, "florence": 40, "thomas": 30, "lilac": 30, "oklahoma": 25}
STRONG = re.compile(
    r"\b(?:request(?:ing|ed)? (?:\w+ ){0,4}(?:ambulance\w*|ems|medic\w*|rescue|police|units?|backup|assistance|help)|please (?:send|rescue|save|help|call)|need(?:s|ed)? (?:\w+ ){0,3}(?:help|rescu\w*|ambulance|assistance|evacuat\w*|shelter|transport|ride|boat|oxygen|water|medic\w*)|people trapped|family trapped|we re trapped|send help|can anyone|can somebody|help us|help me|shots fired|sos|call 911)\b"
)
WEAK = re.compile(
    r"\b(?:trapped|stranded|stuck|need|help|requesting|requested|without|missing|rescue|ems|ambulance|urgent|injured|bleeding|evacuate|medical|wounded|casualties|gunshot|supplies|food|power|safe)\b"
)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def sources():
    for src in ("labels.gz", "test.gz"):
        for event in load(src):
            if event["eventid"] in EVENTS:
                for t in event["tweets"]:
                    if t.get("postText"):
                        yield EVENTS[event["eventid"]], t["postText"]
    for name in ("train", "dev", "test"):
        with (ROOT.parent / "extra" / (name + ".tsv")).open() as f:
            for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                if r["event"] in TOPICS:
                    yield TOPICS[r["event"]], r["text"]
                elif "sandy" in r["event"] or "joplin" in r["event"]:
                    yield ("sandy" if "sandy" in r["event"] else "joplin"), r["text"]
        for e, tag in HUM.items():
            for r in json.loads((BASE / e / (name + ".json")).read_text()):
                yield tag, r["tweet_text"]
    path = ROOT / "dfe.csv"
    if not path.exists():
        import subprocess

        subprocess.run(["curl", "-fsSL", DFE, "-o", str(path)], check=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected DFE version")
    with path.open(encoding="cp1252", errors="replace") as f:
        for r in csv.DictReader(f):
            s = r["text"].lower()
            if re.search("antioch|nashville|tennessee", s) and re.search(
                "theat|cinema|shoot|gunman|hatchet", s
            ):
                yield "theater", s
            elif "denver" in s and re.search("accident|collision|crash|motorcycl", s):
                yield "denver", s
            elif re.search(
                "wmata|silver spring|metro derail|metro train", s
            ) and re.search("train|metro|derail|line", s):
                yield "dc_rail", s


def packet():
    pool = {}
    for event, text in sources():
        s = " ".join(key(tokens(text)))
        if len(s.split()) < 4:
            continue
        i = digest(s)
        if i in pool:
            continue
        tier = 0 if STRONG.search(s) else 1 if WEAK.search(s) else 2
        pool[i] = dict(event=event, id=i, text=s, tier=tier)
    out = []
    for e in sorted({r["event"] for r in pool.values()}):
        items = sorted(
            (r for r in pool.values() if r["event"] == e), key=lambda r: r["id"]
        )
        if e in ("sandy", "joplin"):
            continue
        n = LIMIT.get(e, 15)
        if e in NEW - {"oklahoma"}:
            n = len(items)
        take = []
        for tier, budget in [(0, n * 2 // 3), (1, n // 5), (2, max(2, n // 8))]:
            take.extend([r for r in items if r["tier"] == tier][:budget])
        for r in sorted(items, key=lambda r: r["tier"]):
            if len(take) >= n:
                break
            if r not in take:
                take.append(r)
        out += take[:n]
    extra = re.compile(
        r"\b(?:rescue needed|rescue me|need(?:s|ing)? (?:to be )?rescu\w*|please rescue|rescueme|people trapped|family (?:is )?(?:trapped|stranded)|still trapped|roof top|rooftop|attic|need(?:s)? (?:a |an )?(?:boat|ride|ambulance|medic|oxygen|evacuation|transport|assistance getting)|send (?:an |a )?(?:ambulance|ems|police|boat|help)|requesting (?:more |additional )?(?:ems|buses|ambulances?|units|backup)|help (?:us |me )?(?:evacuate|evacuating|escape|get out)|help needed|running out of|can t get out|sos|need immediate|desperately need|urgent need)\b"
    )
    used = {r["id"] for r in out}
    for e in sorted({r["event"] for r in pool.values()}):
        candidates = [
            r
            for r in pool.values()
            if r["event"] == e and r["id"] not in used and extra.search(r["text"])
        ]
        for r in sorted(candidates, key=lambda x: x["id"])[:35]:
            out.append(dict(r, tier=3))
    seen = {r["id"] for r in out}
    urban = set(EVENTS.values()) - {
        "thomas",
        "lilac",
        "tennessee",
        "derecho",
        "dam",
        "baltimore",
    }
    medical = re.compile(
        r"\b(requesting|need|send|needs|needed|requested|asking for) (?:\w+ ){0,3}(blood|ems|police|ambulance\w*|medic\w*|backup|units|officers|assistance|evacuat\w*|donors|tourniquets|rescue)|\b(blood|ambulances?|ems|medics?|donors) (needed|requested)|please donate blood|need type|urgent call for blood"
    )
    for r in pool.values():
        if r["event"] in urban and r["id"] not in seen and medical.search(r["text"]):
            out.append(dict(r, tier=4))
    return out


def archive():
    rows = []
    for name in ["april", "colorado"]:
        for r in json.loads((ROOT.parent / "extra" / (name + ".json")).read_text()):
            text = " ".join(key(r["words"]))
            rows.append(
                dict(
                    text=text,
                    id=digest(text),
                    event=r["event"],
                    positive=r["role"] == 0,
                )
            )
    return rows


def embeddings(rows):
    import numpy as np
    from crisissignal.models.context_vectors import vectors

    return np.hstack(
        list(vectors([dict(tweet_id=r["id"], text=r["text"]) for r in rows]).values())
    )


ANNOTATIONS = Path(__file__).resolve().parents[2] / "annotations" / "us_requests.csv"
SHOOTINGS = {
    "brooklyn",
    "el_paso",
    "dallas",
    "dayton",
    "stem",
    "commerce",
    "gilroy",
    "saugus",
    "pittsburgh",
    "theater",
    "lax",
}
URBAN = SHOOTINGS | {
    "durham",
    "houston",
    "pier",
    "metro_north",
    "denver",
    "dc_rail",
    "boston",
}


def labeled(rows, path=ANNOTATIONS):
    with path.open() as f:
        annotations = list(csv.DictReader(f))
    lookup = {a["sha256"]: a for a in annotations}
    if (
        len(lookup) != len(annotations)
        or len(rows) != len(lookup)
        or {r["id"] for r in rows} != set(lookup)
    ):
        raise ValueError("Duplicate or missing annotations")
    result = []
    for r in rows:
        a = lookup[r["id"]]
        e = r["event"]
        split = "external" if e in NEW else "test" if e in HOLD else "train"
        if (
            digest(r["text"]) != r["id"]
            or a["event"] != e
            or a["split"] != split
            or int(a["tier"]) != r["tier"]
            or a["label"] not in set("RIOXD")
        ):
            raise ValueError("Invalid text, split or label")
        result.append(dict(r, label=a["label"], split=split))
    return result


def review_sample():
    """Sample new-to-manifest examples without exposing model scores to reviewers."""
    with ANNOTATIONS.open() as f:
        seen = {r["sha256"] for r in csv.DictReader(f)}
    groups = {}
    for event, text in sources():
        if event not in URBAN:
            continue
        text = " ".join(key(tokens(text)))
        h = digest(text)
        if len(text.split()) < 4 or h in seen:
            continue
        seen.add(h)
        tier = 0 if STRONG.search(text) else 1 if WEAK.search(text) else 2
        groups.setdefault((event, tier), []).append((h, text, event))
    sample = []
    for (_, tier), values in groups.items():
        sample.extend(sorted(values)[: (12, 5, 4)[tier]])
    return sorted(sample, key=lambda row: digest("blind:" + row[0]))


def write_blank(rows, path):
    with path.open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sha256", "text", "label"])
        for h, text, _ in rows:
            w.writerow([h, text, ""])


def reviewed(rows, path):
    expected = {h: text for h, text, _ in rows}
    labels = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            h = r["sha256"]
            if (
                h in labels
                or expected.get(h) != r["text"]
                or r["label"] not in set("RIOXD")
            ):
                raise ValueError("Unknown, modified, duplicate or unlabeled row")
            labels[h] = r["label"]
    if set(labels) != set(expected):
        raise ValueError("Incomplete review")
    return labels


def reconcile(rows, first, second, destination):
    if first.samefile(second):
        raise ValueError("Use two separate reviews")
    a, b = reviewed(rows, first), reviewed(rows, second)
    with destination.open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sha256", "event", "label", "agreement"])
        for h, _, event in rows:
            w.writerow([h, event, a[h] if a[h] == b[h] else "X", int(a[h] == b[h])])
    return sum(a[h] == b[h] for h in a)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--blank", type=Path)
    options.add_argument(
        "--compare", nargs=3, type=Path, metavar=("FIRST", "SECOND", "OUTPUT")
    )
    args = parser.parse_args()
    if args.blank:
        rows = review_sample()
        write_blank(rows, args.blank)
        print(len(rows), "items for independent review")
    elif args.compare:
        rows = review_sample()
        print(reconcile(rows, *args.compare), "agreements among", len(rows))
    else:
        rows = packet()
        (ROOT / "packet.json").write_text(json.dumps(rows))
        print(len(rows), Counter(r["event"] for r in rows))
