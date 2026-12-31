"""Build a private, self-contained historical review dashboard. No message transport."""

import argparse, json, re, sys
from collections import defaultdict, Counter
from functools import lru_cache
from pathlib import Path
from crisissignal.models.build import tokens
from crisissignal.models.help_tune import OUT, restore
from crisissignal.evaluation.combined_eval import compare
from crisissignal.triage.help_requests import intent, prepare, RISK, context_sites
from crisissignal.network.evidence import time_ms

TYPES = {
    "shooting": r"shooter|shooting|gunfire|gunman|shots fired|been shot|gunshot",
    "assault": r"assault\w*|attacked|stabb\w*|at gunpoint",
    "medical": r"ambulance|medic\w*|unconscious|not breathing|overdose|bleeding|heart attack",
    "fire": r"fire|wildfire\w*|smoke|flames|burning|explosion",
    "crash": r"crash|collision|wreck|accident|derail\w*",
    "flood": r"flood\w*|water rising|dam (?:breach\w*|failure|collapse\w*)|boat",
    "storm": r"tornado\w*|storm\w*|hurricane\w*|derecho|earthquake",
    "missing": r"missing|help (?:us )?find|can t find",
}
TEAMS = {
    "medical": "EMS",
    "assault": "Police",
    "shooting": "Police and EMS",
    "crash": "Fire and EMS",
    "fire": "Fire and rescue",
    "missing": "Search and rescue",
    "flood": "Water rescue",
    "storm": "Emergency management",
    "unknown": "Manual routing",
}


@lru_cache
def gazetteer():
    try:
        import geonamescache
    except ModuleNotFoundError:
        sys.path.append(str(OUT / "vendor"))
        import geonamescache
    cities = defaultdict(list)
    for c in geonamescache.GeonamesCache().get_cities().values():
        if c["countrycode"] == "US":
            cities[" ".join(tokens(c["name"]))].append(
                (
                    c["name"],
                    c["admin1code"],
                    round(c["longitude"], 2),
                    round(c["latitude"], 2),
                )
            )
    return cities


BLOCK = set(
    "help rescue mobile normal reading police fire water union orange enterprise university surprise commerce central independence safety home paradise park spring station college shelter national media town center".split()
)


def locate(text):
    words = tokens(text)
    hits = set()
    for n in (4, 3, 2, 1):
        for i in range(len(words) - n + 1):
            key = " ".join(words[i : i + n])
            if key in BLOCK or key not in gazetteer():
                continue
            options = gazetteer()[key]
            state = words[i + n].upper() if i + n < len(words) else ""
            scoped = [c for c in options if c[1] == state]
            if len(scoped or options) == 1:
                hits.add((scoped or options)[0])
        if hits:
            break
    return next(iter(hits)) if len(hits) == 1 else None


def category(s):
    s = re.sub(r"\b[a-z]{3,}(fire|shooting|flood|earthquake)\b", r" \1", s)
    return next(
        (k for k, v in TYPES.items() if re.search(r"\b(?:" + v + r")\b", s)), "unknown"
    )


def role(text, kind):
    label = intent(text)
    return "report" if label == "discussion" and kind != "unknown" else label


def describe(r):
    s = " ".join(tokens(r["text"]))
    kind = category(s)
    tone = (
        "fear"
        if re.search(r"\b(?:scared|afraid|terrified|panic\w*)\b", s)
        else "distress" if RISK.search(s) else "unspecified"
    )
    urgent = bool(
        RISK.search(s)
        or re.search(r"\b(?:asap|immediate\w*|urgent\w*|right now|send help|sos)\b", s)
    )
    return dict(
        kind=kind,
        team=TEAMS[kind],
        tone=tone,
        urgent=urgent,
        city=locate(r["text"]),
        role=role(r["text"], kind),
        time=time_ms(r),
    )


def cluster(output, rows):
    """Preserve every person. Group near reports around fixed, time-limited anchors."""
    anchors = defaultdict(list)
    sizes = Counter()
    for card in output:
        i = card["row"]
        r = rows[i]
        text = " ".join(tokens(r["text"]))
        words = set(text.split())
        sites = context_sites(text)
        place = r.get("site_id") or (tuple(card["city"]) if card["city"] else None)
        key = (card["kind"], str(place))
        card["incident"] = i
        if place and card["kind"] != "unknown":
            for previous, terms, locations in reversed(anchors[key]):
                if card["time"] - previous["time"] > 3600000:
                    break
                match = bool(
                    r.get("site_id")
                    or sites & locations
                    or len(words & terms) >= 0.6 * max(1, len(words | terms))
                )
                if match:
                    card["incident"] = previous["row"]
                    break
            if card["incident"] == i:
                anchors[key].append((card, words, sites))
        sizes[card["incident"]] += 1
    for card in output:
        card["incidentSize"] = sizes[card["incident"]]


def package(rows, cards, versions):
    flags = {k: set(v) for k, v in versions.items()}
    chosen = set.union(*flags.values()) | {c["row"] for c in cards}
    byrow = {c["row"]: c for c in cards}
    groups = Counter()
    output = []
    for i in sorted(chosen, key=lambda j: (time_ms(rows[j]), j)):
        c = byrow.get(i, {})
        desc = describe(rows[i])
        links = []
        for field, label in [
            ("parentRows", "parent"),
            ("replyRows", "reply"),
            ("priorRows", "earlier"),
            ("laterRows", "later"),
        ]:
            for j in c.get(field, []):
                links.append(
                    [j, label, round((time_ms(rows[j]) - desc["time"]) / 60000, 1)]
                )
        group = c.get("contextGroup", i)
        groups[group] += 1
        output.append(
            dict(
                desc,
                row=i,
                group=group,
                versions=[k for k in flags if i in flags[k]],
                links=links,
                reason=c.get("reason", "baseline only"),
                support=c.get("support", "unconfirmed"),
                sources=c.get("additionalSourceGroups", 0),
                community=c.get("community", -1),
                depth=c.get("depth", 0),
                rank=round(c.get("pageRank", 0), 6),
                diversity=c.get("supportingCommunities", 0),
            )
        )
    for r in output:
        r["groupSize"] = groups[r["group"]]
    cluster(output, rows)
    return output


def render(batches):
    template = Path(__file__).with_name("combined.html").read_text()
    points = [c[2:] for group in gazetteer().values() for c in group]
    data = json.dumps(dict(batches=batches, points=points), allow_nan=False).replace(
        "<", "\\u003c"
    )
    OUT.mkdir(exist_ok=True, parents=True)
    dest = OUT / "combined.html"
    dest.write_text(template.replace("ARCHIVE_DATA", data))
    print(dest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()
    batches = {}
    if args.input:
        rows = json.loads(args.input.read_text())
        if not isinstance(rows, list):
            raise ValueError("Expected a JSON array")
        list(prepare(rows))
        versions, cards, network = compare(rows, *restore())
        batches["local"] = dict(cards=package(rows, cards, versions), network=network)
    else:
        results = json.loads((OUT / "combined.json").read_text())
        for tag, result in results.items():
            replay = json.loads((OUT / (tag + "_replay.json")).read_text())
            batches[tag] = dict(
                cards=package(**replay),
                network=result["network"],
                metrics=result["overall"],
            )
    render(batches)


if __name__ == "__main__":
    main()
