"""Independent archive check using existing TREC assessments, never for fitting."""

import csv
import hashlib
import json
import re
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from crisissignal.archives.intent_dataset import (
    ROOT,
    EVENTS,
    SHOOTINGS,
    DIGEST,
    archive,
    digest,
    embeddings,
    labeled,
)
from crisissignal.archives.trec_data import key, load, role
from crisissignal.evaluation.incident_confirm import extract as collect_events
from crisissignal.models.build import tokens
from crisissignal.models.context_vectors import vectors
from crisissignal.models.intent_retrain import (
    features,
    counts,
    lexical_features,
    cutoff,
    previous_queue,
)
from crisissignal.triage.context_rank import direction_features, advice_only
from crisissignal.triage.request_rank import read

CHECK = {
    "trecisSB20181107Woolseywildfire2018": "woolsey",
    "trecisSB20180805holywildfire2018": "holy",
    "trecisSB20180723klamathonwildfire2018": "klamathon",
    "sandiegoSynagogueShooting2019": "san_diego",
}


def extract():
    corpus = labeled(json.loads((ROOT / "packet.json").read_text()))
    seen = {r["id"] for r in corpus}
    ids = set()
    allowed = {r["event"] for r in corpus if r["split"] == "test"} & (
        SHOOTINGS | {"houston"}
    )
    events = {k: v for k, v in EVENTS.items() if v in allowed}
    events.update(CHECK)
    if set(events.values()) & {r["event"] for r in corpus if r["split"] == "train"}:
        raise ValueError("Training event")
    rows = []
    for file in ("labels.gz", "test.gz"):
        for e in load(file):
            name = events.get(e["eventid"])
            if not name:
                continue
            for t in e["tweets"]:
                text = " ".join(key(tokens(t.get("postText") or "")))
                uid = str(t["postID"])
                d = digest(text)
                if not text or d in seen or uid in ids:
                    continue
                seen.add(d)
                ids.add(uid)
                rows.append(
                    dict(
                        text=text,
                        id=d,
                        event=name,
                        positive=role(t["postCategories"]) == 0,
                    )
                )
    return rows


def validate():
    rows = extract()
    print(len(rows), flush=True)
    x = features([r["text"] for r in rows], embeddings(rows))
    y = np.array([r["positive"] for r in rows])
    e = np.array([r["event"] for r in rows])
    subsets = {k: e == k for k in sorted(set(e))}
    subsets["shootings"] = np.isin(e, list(SHOOTINGS | {"san_diego"}))
    subsets["all"] = np.ones(len(e), bool)
    report = {}
    with np.load(ROOT / "intent.npz") as p:
        score = x @ p["weight"] + p["bias"]
        for cut in ("threshold", "high", "floor"):
            report[cut] = {
                k: counts(y[i], score[i] >= p[cut]) for k, i in subsets.items()
            }
    with np.load(ROOT / "lexical.npz") as p:
        score = lexical_features([r["text"] for r in rows]) @ p["weight"] + p["bias"]
        report["lexical"] = {
            k: counts(y[i], score[i] >= p["threshold"]) for k, i in subsets.items()
        }
    (ROOT / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["high"])


GROUPS = {
    "trecisSB2018marylandflood": "maryland",
    "hurricaneFlorence2018": "florence",
    "trecisSB2020tornadooutbreakofmarch": "march",
    "tennesseeTornadoOutbreak2020": "march",
    "shootingDallas2017": "dallas",
    "brooklynBlockPartyShooting2020": "brooklyn",
    "trecisCBbrooklynblockpartyshooting2019": "brooklyn",
    "trecisSB2019saugushighschoolshooting": "saugus",
    "houstonExplosion2020": "houston",
    "trecisCB20200127houstonexplosion2020": "houston",
}
URBAN = {"dallas", "brooklyn", "saugus", "houston"}


def training():
    rows, _, z, _ = read("archive")
    mask = np.array([r["event"] not in GROUPS and r["role"] >= 0 for r in rows])
    return [r for r, k in zip(rows, mask) if k], z[mask]


def additional():
    path = ROOT / "dfe.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected archive")
    # Manually reviewed news reports with no appeal. Only a negative control.
    with path.open(encoding="cp1252", errors="replace") as f:
        for t in csv.DictReader(f):
            text = t["text"]
            words = tokens(text)
            s = " ".join(key(words))
            if (
                re.search(
                    r"\b(asbury park|holmdel|fife|stockton|richmond|auburn gresham|woodlawn|california cops)\b",
                    s,
                )
                and re.search(
                    r"shooting|gunman|gunfire|officer wounded|officer was wounded", s
                )
                or "green line derailment in chicago" in s
            ):
                yield dict(
                    words=words,
                    text=re.sub(r"https?://\S+|@[a-zA-Z0-9_]+", " ", text).strip(),
                    tweet_id=digest(s),
                    event="news",
                    role=3,
                )


def heldout(train):
    rows = collect_events(train, set(GROUPS), "labels.gz")
    rows += collect_events(train + rows, set(GROUPS))
    seen = {key(r["words"]) for r in train + rows}
    for r in additional():
        k = key(r["words"])
        if k and k not in seen:
            seen.add(k)
            rows.append(r)
    assert len(seen) == len(train) + len(rows)
    for r in rows:
        r["event"] = GROUPS.get(r["event"], r["event"])
    return rows


def fit_transfer(x, y, g):
    # Hold out whole events during calibration. Never calibrate on replay.
    oof = np.empty(len(y))

    def fit(i):
        return LogisticRegression(
            C=0.5, solver="liblinear", max_iter=500, random_state=0
        ).fit(x[i], y[i])

    for a, b in GroupKFold(5).split(x, y, g):
        oof[b] = fit(a).decision_function(x[b])
    return fit(np.arange(len(y))), cutoff(y, oof, 0.4)


def replay():
    rows = archive()
    with np.load(ROOT / "intent.npz") as p:
        x = features([r["text"] for r in rows], embeddings(rows))
        old = previous_queue() & (x @ p["weight"] + p["bias"] >= p["floor"])
    advice = np.array([advice_only(r["text"].split()) for r in rows])
    y = np.array([r["positive"] for r in rows])
    return dict(previous=counts(y, old), screened=counts(y, old & ~advice))


def transfer():
    train, z = training()
    test = heldout(train)
    v = np.hstack(list(vectors(test).values()))
    g = np.array([r["event"] for r in train])
    e = np.array([r["event"] for r in test])
    y = np.array([r["role"] == 0 for r in train])
    truth = np.array([r["role"] == 0 for r in test])
    if set(g) & set(GROUPS) or set(e) != set(GROUPS.values()) | {"news"}:
        raise ValueError("Unexpected event split")
    subsets = {k: e == k for k in sorted(set(e))}
    subsets.update(
        urban=np.isin(e, list(URBAN)),
        shootings=np.isin(e, list(URBAN - {"houston"})),
        all=e != "news",
    )
    report = {"train": len(y), "positive": int(y.sum()), "replay": replay()}
    for name, a, b in [
        ("embedding", 4 * z, 4 * v),
        ("direction", direction_features(train, z), direction_features(test, v)),
    ]:
        model, cut = fit_transfer(a, y, g)
        keep = model.decision_function(b) >= cut
        if name == "direction":
            np.savez(
                ROOT / "transfer.npz",
                weight=model.coef_[0],
                bias=model.intercept_[0] - cut,
            )
        report[name] = {k: counts(truth[i], keep[i]) for k, i in subsets.items()}
    filtered = keep & ~np.array([advice_only(r["words"]) for r in test])
    report["filtered"] = {k: counts(truth[i], filtered[i]) for k, i in subsets.items()}
    (ROOT / "transfer.json").write_text(json.dumps(report, indent=2) + "\n")
    for name in ("embedding", "direction", "filtered"):
        print(name, report[name]["all"], "shootings", report[name]["shootings"])
    print("Earlier replay", report["replay"])
    print("Full results", ROOT / "transfer.json")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        if "--transfer" in sys.argv:
            transfer()
        else:
            validate()
