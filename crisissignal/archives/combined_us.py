"""Event transfer pools, in a fixed priority order for cross-archive deduplication."""

import csv, hashlib
from crisissignal.evaluation.help_eval import packets, ROOT
from crisissignal.evaluation.help_transfer import additional, disjoint
from crisissignal.archives.ferguson import read
from crisissignal.archives.trec_data import load
from crisissignal.models.help_tune import candidate

NEW = {
    "earthquakeCalifornia2014",
    "hurricaneBarry2020",
    "edenvilleDamFailure2020",
    "trecisSB2020tornadooutbreakofapril",
    "trecisSB20180805holywildfire2018",
    "trecisSB20180723klamathonwildfire2018",
    "trecisCB20200506tnderecho2020",
    "trecisCB20200210mideasttornadoesday1mississipi2020",
    "trecisCB20200210mideasttornadoesday2al2020",
    "trecisCB20200210mideasttornadoesday3md2019",
}


def fresh():
    for source in ("labels.gz", "test.gz"):
        for e in load(source):
            if e["eventid"] in NEW:
                for p in e["tweets"]:
                    if p.get("postText"):
                        yield dict(
                            event=e["eventid"],
                            tweet_id=str(p["postID"]),
                            text=p["postText"],
                            rescue="SearchAndRescue" in p["postCategories"],
                        )


def sample(rows):
    return sorted(
        (r for r in rows if candidate(r) or r.get("rescue")), key=lambda r: r["key"]
    )


def labels(rows, name, digest):
    subset = sample(rows)
    if hashlib.sha256("".join(r["key"] for r in subset).encode()).hexdigest() != digest:
        raise ValueError("Changed review packet")
    with (ROOT / "annotations" / name).open() as f:
        result = {subset[int(r["index"])]["key"]: r["label"] for r in csv.DictReader(f)}
    if len(result) != len(subset):
        raise ValueError("Missing reviews")
    return result


def pools():
    train, _, held, review = packets()
    other = list(disjoint(additional(), train + held))
    raw = list(read())
    eligible = list(disjoint(raw, train + held + other))
    past = labels(
        other + eligible,
        "help_transfer.csv",
        "2929d313183a715aca1deae1f936f2eeb3a3057332921350926a2df6282de400",
    )
    new = list(disjoint(fresh(), train + held + other + eligible))
    if {r["event"] for r in new} != NEW:
        raise ValueError("Missing collection")
    return held, review, other, raw, past, new
