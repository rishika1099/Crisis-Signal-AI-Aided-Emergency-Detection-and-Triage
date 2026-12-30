"""Offline request ranking. Fit only on the custom training events."""

import json
import re
import sys
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from threadpoolctl import threadpool_limits
from crisissignal.archives.intent_dataset import (
    ROOT,
    labeled,
    archive,
    embeddings,
    SHOOTINGS,
    URBAN,
    key,
    tokens,
    digest,
)

PATTERNS = [
    r"needs?|needed|needing|requests?|requesting|requested|asking for",
    r"please|plz|anyone|can someone|help us|help me|send help",
    r"blood|ems|ambulances?|medics?|equipment|units|backup|officers",
    r"trapped|stranded|stuck|cannot leave|unable to (?:exit|leave)",
    r"rescu\w*|evacuat\w*|transport\w*|boats?|trailers?|ride",
    r"water|food|goods|supplies|medicine|shelter|volunteers?|foster|clothing|diapers",
    r"urgence|urgent|asap|immediately|now|desperately|sos",
    r"if (?:you|anyone|someone)|we can|i can|available|offering|free|here to help",
    r"pray\w*|hope|thanks?|sorry|money|fund\w*|gift|donate",
    r"when|why|how to|where|advice|tips|watch|warning",
    r"rescued|en route|responding|helped|saved|responded",
    r"help needed|need(?:s)? (?:\w+ ){0,2}help|please (?:send|help|rescue)",
]
RX = [re.compile(r"\b(?:" + p + r")\b") for p in PATTERNS]


def features(texts, z):
    flags = np.array([[float(bool(p.search(t))) for p in RX] for t in texts])
    need, appeal, ems, trapped, rescue, goods, urgent, offer, *_ = flags.T
    resource = np.maximum.reduce([ems, trapped, rescue, goods])
    interaction = np.column_stack(
        [
            need * resource,
            appeal * resource,
            urgent * resource,
            offer * need,
            trapped * rescue,
            need * ems,
        ]
    )
    return np.column_stack([z * 5, flags, interaction * 2])


def cutoff(y, s, recall):
    positives = np.sort(s[y])[::-1]
    if not len(positives) or not 0 < recall <= 1:
        raise ValueError("Invalid calibration sample or target")
    return float(positives[int(np.ceil(recall * len(positives))) - 1])


def fit(x, y, groups):
    def train(i):
        return LogisticRegression(
            class_weight="balanced", max_iter=500, solver="liblinear", random_state=0
        ).fit(x[i], y[i])

    oof = np.empty(len(y))
    for a, b in LeaveOneGroupOut().split(x, y, groups):
        oof[b] = train(a).decision_function(x[b])
    return train(np.arange(len(y))), oof


def counts(y, mask):
    return dict(
        tp=int(sum(y & mask)),
        fp=int(sum(~y & mask)),
        fn=int(sum(y & ~mask)),
        tn=int(sum(~y & ~mask)),
    )


def previous_queue():
    from crisissignal.triage.request_rank import read, rank_batch
    from crisissignal.evaluation.evidence_benchmark import features as evidence, policy, risks

    a, b = read("april"), read("colorado")
    rows = a[0] + b[0]
    base, z, s = [np.concatenate([a[i], b[i]]) for i in range(1, 4)]
    _, context, _, x = evidence(rows, base, z, s)
    with np.load(ROOT.parent / "extra" / "incident_policy.npz") as p:
        return rank_batch(base, policy(context, x, p["weights"])) & (
            risks(z) <= p["limits"] + 1e-6
        ).all(axis=1)


def lexical_features(texts):
    return HashingVectorizer(
        ngram_range=(1, 2), n_features=65536, alternate_sign=False
    ).transform(texts)


def benchmark():
    rows = labeled(json.loads((ROOT / "packet.json").read_text()))
    y = np.array([r["label"] == "R" for r in rows])
    e = np.array([r["event"] for r in rows])
    use = np.array([r["label"] != "X" for r in rows])
    train = use & np.array([r["split"] == "train" for r in rows])
    test = use & ~train
    if set(e[train]) & set(e[test]):
        raise ValueError("Shared events")
    texts = [r["text"] for r in rows]
    lexical = lexical_features(texts)
    x = features(texts, embeddings(rows))
    report = {
        "excluded": int(sum(~use)),
        "training": int(sum(train)),
        "requests": int(sum(y[train])),
    }
    subsets = {
        "all": test,
        "shootings": test & np.isin(e, list(SHOOTINGS)),
        "other_urban": test & np.isin(e, list(URBAN - SHOOTINGS)),
        "external": test & np.array([r["split"] == "external" for r in rows]),
    }
    subsets.update({event: test & (e == event) for event in sorted(set(e[test]))})
    for name, data in [("lexical", lexical), ("context", x)]:
        model, oof = fit(data[train], y[train], e[train])
        threshold = cutoff(y[train], oof, 0.8)
        score = model.decision_function(data)
        report[name] = dict(
            development=counts(y[train], oof >= threshold), cutoff=threshold
        )
        for k, i in subsets.items():
            report[name][k] = counts(y[i], score[i] >= threshold)
        report[name]["false_positive_labels"] = {
            l: int(
                sum(
                    test
                    & (score >= threshold)
                    & np.array([r["label"] == l for r in rows])
                )
            )
            for l in "IOD"
        }
        if name == "lexical":
            lexical_keep = score >= threshold
            np.savez(
                ROOT / "lexical.npz",
                weight=model.coef_[0],
                bias=model.intercept_[0],
                threshold=threshold,
            )
    floor = cutoff(y[train], oof, 1)
    for name, keep in [
        ("conservative", score >= floor),
        ("filtered_lexical", lexical_keep & (score >= floor)),
        ("high_recall", score >= cutoff(y[train], oof, 0.95)),
    ]:
        report[name] = {k: counts(y[i], keep[i]) for k, i in subsets.items()}
        report[name]["lost_lexical_hits"] = int(sum(test & y & lexical_keep & ~keep))
    report["floor"] = floor
    np.savez(
        ROOT / "intent.npz",
        weight=model.coef_[0],
        bias=model.intercept_[0],
        threshold=threshold,
        floor=floor,
        high=cutoff(y[train], oof, 0.95),
    )
    old = archive()
    if {r["id"] for r in rows} & {r["id"] for r in old}:
        raise ValueError("Repeated archive text")
    truth = np.array([r["positive"] for r in old])
    prev = previous_queue()
    s = model.decision_function(features([r["text"] for r in old], embeddings(old)))
    top = np.argsort(-s, kind="stable")[: prev.sum()]
    report["replay"] = {
        "previous": counts(truth, prev),
        "same_budget": counts(truth, np.isin(np.arange(len(old)), top)),
        "screen": counts(truth, prev & (s >= threshold)),
        "conservative": counts(truth, prev & (s >= cutoff(y[train], oof, 1))),
    }
    (ROOT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["replay"])
    for k in ("lexical", "context"):
        print(
            k,
            {
                j: report[k][j]
                for j in ["development", "all", "shootings", "other_urban", "external"]
            },
        )


def predict(texts, cutoff_name="floor"):
    if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
        raise ValueError("Expected a JSON list of strings")
    rows = []
    for text in texts:
        t = " ".join(key(tokens(text)))
        rows.append(dict(text=t, id=digest(t)))
    if not rows:
        return []
    with np.load(ROOT / "intent.npz") as p:
        margins = (
            features([r["text"] for r in rows], embeddings(rows)) @ p["weight"]
            + p["bias"]
            - p[cutoff_name]
        )
    return [float(m) if r["text"] else None for r, m in zip(rows, margins)]


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        if sys.argv[1:] in (["--score"], ["--high-recall"]):
            from contextlib import redirect_stdout

            with redirect_stdout(sys.stderr):
                out = predict(
                    json.load(sys.stdin),
                    "high" if sys.argv[1] == "--high-recall" else "floor",
                )
            print(json.dumps(out, allow_nan=False))
        else:
            benchmark()
