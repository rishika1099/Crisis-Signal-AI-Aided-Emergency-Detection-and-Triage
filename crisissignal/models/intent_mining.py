"""Additional training on archive labels with difficult background examples."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from crisissignal.archives.intent_dataset import (
    ROOT,
    EVENTS,
    HOLD,
    load,
    tokens,
    key,
    digest,
    embeddings,
    archive,
    labeled,
    SHOOTINGS,
)
from crisissignal.evaluation.intent_validate import extract
from crisissignal.models.intent_retrain import features, counts, cutoff, fit, previous_queue
from crisissignal.archives.trec_data import role


def supplement(existing):
    events = {k: v for k, v in EVENTS.items() if v not in HOLD}
    events.update(
        {
            "hurricaneBarry2020": "barry",
            "trecisSB20191010saddleridgewildfire2019": "saddleridge",
            "trecisSB20191025kincadewildfire2019": "kincade",
        }
    )
    if set(events.values()) & {
        r["event"] for r in existing if r.get("split") != "train"
    }:
        raise ValueError("Shared event")
    seen = {r["id"] for r in existing}
    pool = {}
    for f in ("labels.gz", "test.gz"):
        for e in load(f):
            event = events.get(e["eventid"])
            if not event:
                continue
            for t in e["tweets"]:
                text = " ".join(key(tokens(t.get("postText") or "")))
                d = digest(text)
                if not text or d in seen:
                    continue
                seen.add(d)
                pool[d] = dict(
                    event=event,
                    id=d,
                    text=text,
                    positive=role(t["postCategories"]) == 0,
                )
    out = []
    for event in sorted(set(events.values())):
        candidates = [pool[k] for k in sorted(pool) if pool[k]["event"] == event]
        out.extend(r for r in candidates if r["positive"])
        negative = [r for r in candidates if not r["positive"]]
        flags = features([r["text"] for r in negative], np.zeros((len(negative), 0)))
        difficulty = flags.sum(axis=1)
        out.extend(negative[j] for j in np.argsort(-difficulty, kind="stable")[:100])
        remaining = [r for r in negative if r not in out]
        out.extend(remaining[:50])
    return out


def design(rows):
    return features([r["text"] for r in rows], embeddings(rows))


def run():
    rows = labeled(json.loads((ROOT / "packet.json").read_text()))
    validation = extract()
    old = archive()
    extra = supplement(rows + validation + old)
    print(len(extra), flush=True)
    x = design(extra)
    base = design(rows)
    i = np.array([r["split"] == "train" and r["label"] != "X" for r in rows])
    train = [r for r, keep in zip(rows, i) if keep] + extra
    y = np.array([r["label"] == "R" if "label" in r else r["positive"] for r in train])
    model, oof = fit(np.vstack([base[i], x]), y, np.array([r["event"] for r in train]))
    report = dict(training=len(train), requests=int(sum(y)))
    datasets = {}
    for name, data, matrix in [
        ("custom", rows, base),
        ("archive", validation, design(validation)),
        ("replay", old, design(old)),
    ]:
        labels = np.array(
            [r["label"] == "R" if "label" in r else r["positive"] for r in data]
        )
        test = np.array(
            [r.get("split") != "train" and r.get("label") != "X" for r in data]
        )
        shootings = np.array([r["event"] in SHOOTINGS | {"san_diego"} for r in data])
        datasets[name] = (labels, model.decision_function(matrix), test, shootings)
    prev = previous_queue()
    cuts = {}
    for mode, target in [("standard", 0.8), ("high", 0.95), ("floor", 1)]:
        cut = cuts[mode] = cutoff(y, oof, target)
        result = report[mode] = dict(development=counts(y, oof >= cut))
        for name, (labels, s, test, shootings) in datasets.items():
            keep = s >= cut
            result[name] = counts(labels[test], keep[test])
            if name == "replay":
                result["screen"] = counts(labels, prev & keep)
                top = np.argsort(-s, kind="stable")[: prev.sum()]
                result["same_budget"] = counts(labels, np.isin(np.arange(len(s)), top))
            else:
                j = test & shootings
                result[name + "_shootings"] = counts(labels[j], keep[j])
    np.savez(
        ROOT / "mined.npz", weight=model.coef_[0], bias=model.intercept_[0], **cuts
    )
    print(report)
    (ROOT / "mined.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
