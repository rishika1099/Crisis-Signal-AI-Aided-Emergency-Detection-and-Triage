"""Fixed threshold transfer. Keep proxy labels and unlabelled graph diagnostics separate."""

import csv, hashlib, json
import torch
from crisissignal.triage.help_requests import hybrid
from crisissignal.archives.ferguson import read, replies, audit
from crisissignal.archives.trec_data import load
from crisissignal.evaluation.help_eval import ROOT, packets, metrics, tokens
from crisissignal.models.help_tune import (
    restore,
    classify,
    OUT,
    explicit,
    candidate,
)

ADDITIONAL = {
    "gilroygarlicShooting2020",
    "sandiegoSynagogueShooting2019",
    "texasAMCommerceShooting2020",
    "sanFranciscoPierFire2020",
    "tennesseeTornadoOutbreak2020",
    "baltimoreFlashFlood2020",
    "trecisSB20191025kincadewildfire2019",
    "trecisSB2018marylandflood",
    "trecisSB20181107Woolseywildfire2018",
}


def additional():
    for name in ["labels.gz", "test.gz"]:
        for e in load(name):
            if e["eventid"] not in ADDITIONAL:
                continue
            for p in e["tweets"]:
                if p.get("postText"):
                    yield dict(
                        event=e["eventid"],
                        tweet_id=str(p["postID"]),
                        text=p["postText"],
                        rescue="SearchAndRescue" in p["postCategories"],
                    )


def disjoint(rows, existing):
    seen = {k for r in existing for k in [r["tweet_id"], r["key"]]}
    for r in rows:
        k = hashlib.sha256(" ".join(tokens(r["text"])).encode()).hexdigest()
        if k in seen or r["tweet_id"] in seen:
            continue
        seen.update([r["tweet_id"], k])
        yield dict(r, key=k)


def evaluate(rows, labels, flags):
    baseline = {i for i, r in enumerate(rows) if explicit(r)}
    blend = {i for i, r in enumerate(rows) if hybrid(r, i in flags)}
    guarded = {i for i in baseline if hybrid(rows[i], False)}

    def score(event=None):
        ids = {
            i
            for i, r in enumerate(rows)
            if (event is None or r["event"] == event)
            and labels.get(r["key"]) not in (None, "uncertain")
        }
        truth = {i for i in ids if labels[rows[i]["key"]] == "request"}
        return dict(
            scored=len(ids),
            rules=metrics(truth, baseline & ids),
            transformer=metrics(truth, flags & ids),
            guarded_rules=metrics(truth, guarded & ids),
            hybrid=metrics(truth, blend & ids),
            lost=len((truth & baseline) - blend),
            gained=len((truth & blend) - baseline),
        )

    return dict(
        posts=len(rows),
        overall=score(),
        events={event: score(event) for event in sorted({r["event"] for r in rows})},
    )


def run():
    torch.set_num_threads(4)
    net, info = restore()
    train, _, held, labels = packets()
    assert all(r["key"] in labels for r in held if candidate(r))
    results = dict(training=info)
    results["repeat"] = evaluate(held, labels, classify(net, info, held))
    print(results["repeat"]["overall"], flush=True)
    other = list(disjoint(additional(), train + held))
    assert {r["event"] for r in other} == ADDITIONAL
    proxy = {r["key"]: "request" if r["rescue"] else "other" for r in other}
    flags = classify(net, info, other)
    results["rescue_proxy"] = evaluate(other, proxy, flags)
    print(results["rescue_proxy"]["overall"], flush=True)
    raw = list(read())
    # Preserve the reply topology even for repeated content. Exclude overlapping texts from scoring.
    eligible_rows = list(disjoint(raw, train + held + other))
    eligible = {r["tweet_id"] for r in eligible_rows}
    graph = replies(raw)
    idx = [i for i, r in enumerate(raw) if r["tweet_id"] in eligible]
    fflags = classify(net, info, eligible_rows)
    combined = other + eligible_rows
    sample = sorted(
        [r for r in combined if candidate(r) or r.get("rescue")], key=lambda r: r["key"]
    )
    if (
        hashlib.sha256("".join(r["key"] for r in sample).encode()).hexdigest()
        != "2929d313183a715aca1deae1f936f2eeb3a3057332921350926a2df6282de400"
    ):
        raise ValueError("Transfer sample changed")
    with (ROOT / "annotations/help_transfer.csv").open() as f:
        reviewed = {
            sample[int(r["index"])]["key"]: r["label"] for r in csv.DictReader(f)
        }
    if len(reviewed) != len(sample):
        raise ValueError("Missing labels")
    results["additional_review"] = evaluate(
        combined, reviewed, flags | {len(other) + i for i in fflags}
    )
    print(results["additional_review"]["overall"])
    flags = {idx[i] for i, r in enumerate(eligible_rows) if hybrid(r, i in fflags)}
    results["ferguson"] = dict(audit(raw, graph, flags), eligible=len(idx))
    print(results["ferguson"])
    (OUT / "help_transfer.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    run()
