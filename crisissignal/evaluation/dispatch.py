"""Test whether separate, staff-coded dispatch reasons help request ranking."""

import json
import re
import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from crisissignal.archives.expand import eligible
from crisissignal.archives.fetch_calls import dispatch_rows
from crisissignal.archives.intent_dataset import ROOT
from crisissignal.archives.trec_data import key
from crisissignal.evaluation.incident_confirm import corpus, extract
from crisissignal.evaluation.intent_validate import training, heldout, URBAN
from crisissignal.models.context_vectors import vectors
from crisissignal.models.intent_retrain import counts
from crisissignal.triage.context_rank import direction_features
from crisissignal.triage.request_rank import read

GUN = re.compile(r"\b(gunshots?|gun shots?|shots fired|shooting|firearm|gun)\b")


def matrix(rows):
    return np.hstack(list(vectors(rows).values()))


def auxiliary():
    rows = list(dispatch_rows())
    z = matrix(rows)
    train = np.array([r["event"] < "2024" for r in rows])
    probe = np.array([r["positive"] is None for r in rows])
    test = ~train & ~probe
    gun = np.array([bool(GUN.search(r["text"])) for r in rows])
    y = np.array([bool(r["positive"]) for r in rows])
    model = LogisticRegression(C=4, class_weight="balanced", max_iter=400).fit(
        z[train], y[train]
    )
    keep = model.predict(z)
    return model, dict(
        train=int(train.sum()),
        train_positive=int(y[train].sum()),
        train_firearm=int(sum(train & gun)),
        future=counts(y[test], keep[test]),
        future_firearm=counts(y[test & gun], keep[test & gun]),
        probe=int(probe.sum()),
        probe_flags=int(sum(keep & probe)),
    )


def identifiers(rows):
    return {str(r["tweet_id"]) for r in rows}, {key(r["words"]) for r in rows}


def distinct(rows, against):
    ids, texts = identifiers(against)
    return np.array(
        [str(r["tweet_id"]) not in ids and key(r["words"]) not in texts for r in rows]
    )


def calibrate(y, baseline, s):
    # Match or exceed the baseline's detection count on calibration events only.
    n = int(sum(y & baseline))
    if not n:
        raise ValueError("No reference hits on calibration events")
    return float(np.sort(s[y])[-n])


def compare(y, old, new):
    return dict(
        previous=counts(y, old),
        candidate=counts(y, new),
        lost=int(sum(y & old & ~new)),
        gained=int(sum(y & new & ~old)),
    )


def allowed(result):
    return (
        result["candidate"]["tp"] > 0
        and result["lost"] == 0
        and result["candidate"]["fp"] < result["previous"]["fp"]
    )


def evaluate():
    aux, report = auxiliary()
    train, z = training()
    held = heldout(train)
    h = matrix(held)
    # New TREC assessments. Exclude even the older HumAID examples of this storm.
    new = [
        r
        for r in extract(train + corpus()[0], {"trecisSB20190825hurricanedorian2019"})
        if eligible(r["words"])
    ]
    v = matrix(new)
    valid, _, u, _ = read("fresh")
    mask = distinct(valid, train + held + new)
    valid = [r for r, k in zip(valid, mask) if k]
    u = u[mask]
    mask = distinct(new, held)
    new = [r for r, k in zip(new, mask) if k]
    v = v[mask]

    def block(rows, vec):
        x = direction_features(rows, vec)
        y = np.array([r["role"] == 0 for r in rows])
        with np.load(ROOT / "transfer.npz") as p:
            old = x @ p["weight"] + p["bias"] >= 0
        return np.column_stack((x, aux.decision_function(vec))), y, old

    x, y, _ = block(train, z)
    a, b, old = block(held, h)
    c, d, ref = block(valid, u)
    f, t, prior = block(new, v)
    e = np.array([r["event"] for r in held])
    pool = np.isin(e, list(URBAN))
    report = {
        "dispatch": report,
        "train": len(x),
        "extra_urban_positives": int(sum(pool & b)),
        "extra_urban_rows": int(pool.sum()),
    }
    pred = np.zeros(len(e), bool)
    for event in sorted(URBAN) + ["other"]:
        more = pool & (e != event)
        test = e == event if event != "other" else (~pool) & (e != "news")
        model = LogisticRegression(
            C=0.5, solver="liblinear", max_iter=500, random_state=0
        ).fit(np.vstack((x, a[more])), np.r_[y, b[more]])
        cut = calibrate(d, ref, model.decision_function(c))
        pred[test] = model.decision_function(a[test]) >= cut
        report[event] = compare(b[test], old[test], pred[test])
    report["calibration"] = compare(d, ref, model.decision_function(c) >= cut)
    report["dorian"] = compare(t, prior, model.decision_function(f) >= cut)
    for name, idx in [("shootings", pool & (e != "houston")), ("all", e != "news")]:
        report[name] = compare(b[idx], old[idx], pred[idx])
    report["pass"] = int(
        all(allowed(report[k]) for k in ("shootings", "dorian", "all"))
    )
    for group in ("shootings", "all", "dorian"):
        print(group, report[group])
    print("Passed" if report["pass"] else "Rejected", "Existing model unchanged")
    (ROOT / "dispatch.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        evaluate()
