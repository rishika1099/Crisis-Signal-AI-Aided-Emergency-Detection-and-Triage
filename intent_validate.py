"""Independent archive check using existing TREC assessments, never for fitting."""

import json
import numpy as np
from intent_dataset import (
    ROOT,
    load,
    tokens,
    key,
    digest,
    embeddings,
    labeled,
    EVENTS,
    SHOOTINGS,
)
from trec_data import role
from intent_retrain import features, counts, lexical_features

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


if __name__ == "__main__":
    validate()
