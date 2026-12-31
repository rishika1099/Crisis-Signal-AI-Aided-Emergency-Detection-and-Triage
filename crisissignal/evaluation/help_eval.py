"""Evaluate requests separately from incident mentions. Offline after archive preparation."""

import csv, json, hashlib, re, sys
from crisissignal.archives.trec_data import ROOT as CACHE, SOURCES
from crisissignal.archives.fetch_us import BASE, fetch
from crisissignal.archives.trec_data import load
from crisissignal.models.build import tokens, handles
from crisissignal.triage.help_requests import triage

ROOT = BASE.parents[1]
FILES = {
    "harvey": "hurricane_harvey_2017",
    "florence": "hurricane_florence_2018",
    "irma": "hurricane_irma_2017",
    "maria": "hurricane_maria_2017",
    "matthew": "hurricane_matthew_2016",
    "midwest": "midwestern_us_floods_2019",
    "california": "california_wildfires_2018",
}
SCOPE = {
    "irma": r"florida|miami|tampa|naples|broward|jacksonville|key west|orlando|fort myers|fl|fort lauderdale",
    "matthew": r"carolina|lumberton|fayetteville|florida|nc|sc|georgia|savannah|myrtle beach",
    "maria": r"puerto rico|puertorico|san juan|ponce|pr|usvi|st croix|us virgin islands",
}
SHOOT = {
    "daytonOhioShooting2020": "dayton",
    "elPasoWalmartShooting2020": "el_paso",
    "trecisSB2019saugushighschoolshooting": "saugus",
    "brooklynBlockPartyShooting2020": "brooklyn",
    "coloradoStemShooting2019": "stem",
    "shootingDallas2017": "dallas",
}


def raw(download):
    for tag, folder in FILES.items():
        for split in ("train", "dev", "test"):
            path = f"{folder}/{split}.json"
            if download:
                fetch(path)
            for p in json.loads((BASE / path).read_text()):
                text = p["tweet_text"]
                if tag in SCOPE and not re.search(
                    r"\b(?:" + SCOPE[tag] + r")\b", text, re.I
                ):
                    continue
                yield tag, p["tweet_id"], text, p[
                    "class_label"
                ] == "requests_or_urgent_needs"
    for file in ("labels.gz", "test.gz"):
        for event in load(file):
            tag = SHOOT.get(event["eventid"])
            if tag:
                for p in event["tweets"]:
                    if p.get("postText"):
                        yield tag, p["postID"], p["postText"], bool(
                            set(p["postCategories"])
                            & {"SearchAndRescue", "GoodsServices"}
                        )


def corpus(download=False):
    seen = set()
    rows = []
    for tag, uid, text, broad in raw(download):
        key = hashlib.sha256(" ".join(tokens(text)).encode()).hexdigest()
        if (
            key in seen
            or str(uid) in seen
            or not str(uid).isdigit()
            or int(uid) < 10**15
        ):
            continue
        seen.update([str(uid), key])
        rows.append(dict(text=text, tweet_id=str(uid), event=tag, key=key, broad=broad))
    return rows


CUE = re.compile(
    r"\b(trapped|stranded|rescue me|rescue us|need rescue|needs rescue|need to be rescued|needs to be rescued|need help|needs help|send help|please help|help us|help me|call 911|ambulance|sos|hiding|need a boat|need an ambulance|water rising|stuck|can t get out|not breathing|send police)\b",
    re.I,
)

FOCUS = re.compile(
    r"\b(?:rescue needed|need(?:s|ing)? (?:a |to be |an |immediate )?(?:rescu\w*|boat|evacuat\w*|ambulance|police)|send (?:police|ambulance|help)|help (?:me|my|us)|trapped|stranded|roof(?:top)?|bleeding|at gunpoint|hiding|stuck|water (?:is )?rising|call 911|911 (?:is|not)|rescue me|rescue us|in danger|can.t (?:breathe|get out))\b",
    re.I,
)

EXTRA = re.compile(
    r"\b(rescue needed|needs? (?:immediate |an? |to be )?(?:rescu\w*|ambulance|boat|evacuat\w*|police)|send (?:help|police|an ambulance)|help us now|rescue (?:me|my|us)|trapped|hiding|911|stranded|water rising|on (?:the )?roof|stuck in)\b",
    re.I,
)


def packet(rows):
    grouped = {}
    for r in sorted(rows, key=lambda p: p["key"]):
        tier = (
            0
            if FOCUS.search(r["text"])
            else 1 if CUE.search(r["text"]) or r["broad"] else 2
        )
        group = grouped.setdefault((r["event"], tier), [])
        if len(group) < (35, 4, 2)[tier]:
            group.append(r)
    selected = sorted(
        [r for group in grouped.values() for r in group], key=lambda r: r["key"]
    )
    keys = {r["key"] for r in selected}
    return selected + [
        r for r in rows if r["key"] not in keys and EXTRA.search(r["text"])
    ]


# These TREC collections were withheld entirely from the narrow review packet.
EXTERNAL = {
    "trecisSBtornadooutbreakofnovember30december2018": "november18",
    "trecisSB2020eastertornadooutbreak": "easter20",
    "trecisSB20191010saddleridgewildfire2019": "saddle",
    "trecisSB20171207lilacwildfire2017": "lilac",
    "trecisSB2018pittsburghsynagogueshooting": "pittsburgh",
    "trecisSB2019durhamgasexplosion": "durham",
    "trecisCB20200127houstonexplosion2020": "houston",
    "trecisSB20171204thomaswildfire2017": "thomas",
}


def external(rows):
    seen = {v for r in rows for v in (r["tweet_id"], r["key"])}
    for e in load("test.gz"):
        tag = EXTERNAL.get(e["eventid"])
        if not tag:
            continue
        for p in e["tweets"]:
            s = p.get("postText")
            uid = str(p["postID"])
            if not s or not uid.isdigit() or int(uid) < 10**15:
                continue
            key = hashlib.sha256(" ".join(tokens(s)).encode()).hexdigest()
            if uid in seen or key in seen:
                continue
            seen.update((uid, key))
            yield dict(
                text=s,
                tweet_id=uid,
                event=tag,
                key=key,
                broad=bool(
                    set(p["postCategories"]) & {"SearchAndRescue", "GoodsServices"}
                ),
            )


def metrics(truth, take):
    hits = len(take & truth)
    return dict(
        found=hits,
        missed=len(truth - take),
        false_alerts=len(take - truth),
        reviews=len(take),
        precision=hits / len(take) if take else -1,
        recall=hits / len(truth) if truth else -1,
    )


def score(rows, labels):
    # Only the input text and Snowflake go to the detector. Replay the entire
    # pooled stream, including unscored posts, before opening the label key.
    cards = triage([dict(text=r["text"], tweet_id=r["tweet_id"]) for r in rows])

    def keys(condition):
        return {rows[c["row"]]["key"] for c in cards if condition(c)}

    review = keys(lambda c: True)
    requests = keys(lambda c: c["intent"] != "distress")
    strict = keys(lambda c: c["additionalSourceGroups"] > 0)
    linked = keys(lambda c: c["support"] != "unconfirmed")
    prior = keys(lambda c: bool(c["priorRows"]))
    mentions = keys(lambda c: c["sharedRecipientCount"] > 0)

    def assess(tags):
        selected = {
            r["key"]
            for r in rows
            if r["event"] in tags
            and r["key"] in labels
            and labels[r["key"]] != "uncertain"
        }
        truth = {k for k in selected if labels[k] == "request"}
        risks = {k for k in selected if labels[k] == "distress"}
        active = selected & linked & requests
        return dict(
            posts=len(selected),
            text=metrics(truth, requests & selected),
            context_only=metrics(truth, requests & linked & selected),
            prior_context_only=metrics(truth, requests & prior & selected),
            linked_groups=len(
                {c["contextGroup"] for c in cards if rows[c["row"]]["key"] in active}
            ),
            require_support=metrics(truth, requests & strict & selected),
            distress_review=metrics(truth | risks, review & selected),
            linked=len(selected & requests & linked),
            shared_recipient=len(selected & requests & mentions),
        )

    tags = {r["event"] for r in rows}
    return dict(
        stream=len(rows),
        author_ids=0,
        with_mentions=sum(bool(handles(r["text"])) for r in rows),
        uncertain=sum(v == "uncertain" for v in labels.values()),
        all=assess(tags),
        shootings=assess(tags & (set(SHOOT.values()) | {"pittsburgh"})),
        events={k: assess({k}) for k in sorted(tags)},
    )


def packets():
    if "--fetch" not in sys.argv and any(
        not (CACHE / name).exists() for name in SOURCES
    ):
        raise SystemExit(
            "Missing historical archives. Run help-benchmark --fetch first."
        )
    rows = corpus("--fetch" in sys.argv)
    sample = packet(rows)
    if (
        hashlib.sha256("".join(p["key"] for p in sample).encode()).hexdigest()
        != "f4decfa705e67f7aa451232c229d2268ef719895837987728b0b60d77aba5beb"
    ):
        raise ValueError("Review packet changed, do not reuse labels")
    with (ROOT / "annotations/help_review.csv").open() as f:
        labels = {sample[int(r["index"])]["key"]: r["label"] for r in csv.DictReader(f)}
    if len(labels) != len(sample):
        raise ValueError("Incomplete review packet")
    held = list(external(rows))
    if {r["event"] for r in held} != set(EXTERNAL.values()):
        raise ValueError("Missing holdout event")
    ordered = sorted(held, key=lambda p: p["key"])
    with (ROOT / "annotations/help_holdout.csv").open() as f:
        entries = list(csv.DictReader(f))
    narrow = [ordered[int(r["index"])] for r in entries]
    if (
        hashlib.sha256("".join(p["key"] for p in narrow).encode()).hexdigest()
        != "8b15dc4a10d95600ac619e5a4697e79c8322e9699cfc56a69eb60ddbc56e1e91"
    ):
        raise ValueError("Holdout packet changed")
    narrow_labels = {p["key"]: r["label"] for p, r in zip(narrow, entries)}
    if len(narrow_labels) != len(narrow):
        raise ValueError("Incomplete holdout packet")
    return rows, labels, held, narrow_labels


def run():
    rows, labels, held, narrow_labels = packets()
    results = dict(
        heldout_review=score(held, narrow_labels),
        provisional=score(rows, labels),
    )
    for k, v in results.items():
        print(k, v["stream"], v["all"])
    (BASE.parent / "requests").mkdir(exist_ok=True)
    (BASE.parent / "requests" / "help_eval.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )


if __name__ == "__main__":
    run()
