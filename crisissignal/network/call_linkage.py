"""Retrospective linkage to documented shootings. No raw records in the report."""

import json
from collections import Counter, deque
from datetime import datetime
import numpy as np
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from crisissignal.archives.fetch_calls import DATA, CODES

WINDOW = 300
RADIUS = 150


def location(r):
    if not r.get("latitude") or not r.get("longitude"):
        return None
    a, b = float(r["latitude"]), float(r["longitude"])
    if 40.4 < a < 41 and -74.3 < b < -73.6:
        return (a * 111100, b * 84400)


def stamp(t):
    return (datetime.fromisoformat(t) - datetime(2000, 1, 1)).total_seconds()


def distance(a, b):
    return np.hypot(a[0] - b[0], a[1] - b[1])


def clusters(entries):
    # Entries must be near the original anchor. No chaining across blocks.
    seen = set()
    active = deque()
    groups = []
    for t, uid, point, code in sorted(entries):
        if uid in seen:
            continue
        seen.add(uid)
        while active and t - active[0][0] > WINDOW:
            active.popleft()
        d, idx = min(
            ((distance(point, p), j) for _, p, j in active), default=(np.inf, -1)
        )
        if d > RADIUS:
            idx = len(groups)
            groups.append([])
            active.append((t, point, idx))
        groups[idx].append((t, point, code))
    return groups


def records(year):
    raw = json.loads((DATA / f"calls{year}.json").read_text())
    entries = [
        (stamp(r["add_ts"]), r["cad_evnt_id"], location(r), r["radio_code"])
        for r in raw
        if location(r)
    ]
    groups = clusters(entries)
    incidents = {}
    for r in json.loads((DATA / f"shootings{year}.json").read_text()):
        if location(r):
            t = stamp(r["occur_date"][:10] + "T" + r["occur_time"].zfill(8))
            incidents.setdefault(r["incident_key"], (t, location(r)))
    # A label can belong to at most one candidate. Assign without looking at scores.
    candidates = []
    tree = cKDTree([g[0][1] for g in groups])
    for uid, (t, p) in incidents.items():
        for j in tree.query_ball_point(p, 200):
            dt = abs(t - groups[j][0][0])
            if dt <= 1200:
                candidates.append(
                    (dt / 1200 + distance(p, groups[j][0][1]) / 200, uid, j)
                )
    y = np.zeros(len(groups), bool)
    matched = set()
    for _, uid, j in sorted(candidates):
        if uid not in matched and not y[j]:
            matched.add(uid)
            y[j] = True
    first = []
    evidence = []
    for g in groups:
        codes = Counter(r[2] for r in g)
        first.append([int(g[0][2] == code) for code in CODES])
        evidence.append(
            [min(codes[k], 3) for k in CODES]
            + [
                int(len(g) > 1),
                len(codes),
                min(len(g), 5),
                int("10S4" in codes and len(codes) > 1),
                (g[-1][0] - g[0][0]) / WINDOW,
            ]
        )
    info = dict(
        raw=len(raw),
        entries=sum(map(len, groups)),
        clusters=len(groups),
        multiple=sum(len(g) > 1 for g in groups),
        reference=len(incidents),
        linked=len(matched),
    )
    return np.array(first), np.column_stack((first, evidence)), y, info


def metrics(y, take, total):
    tp = int(y[take].sum())
    return dict(
        found=tp,
        reviews=int(take.sum()),
        unmatched=int(take.sum()) - tp,
        precision=tp / max(1, int(take.sum())),
        recall=tp / total,
    )


def run():
    dev = records(2023)
    test = records(2024)
    results = {"development": dev[3], "test": test[3]}
    # Prioritize reports coded as assaults with shots as the reference policy.
    assault = np.array([c.startswith(("24S", "34S")) for c in CODES])
    old = (test[0] @ assault) > 0
    target = int(dev[2][(dev[0] @ assault) > 0].sum())
    results["assault_codes"] = metrics(test[2], old, test[3]["reference"])
    for k, label in enumerate(("first_only", "corroborated")):
        clf = LogisticRegression(C=1, max_iter=500).fit(dev[k], dev[2])
        v = clf.decision_function(dev[k])
        cut = np.sort(v[dev[2]])[-target]
        scores = clf.decision_function(test[k])
        keep = np.zeros(len(scores), bool)
        keep[np.argsort(-scores, kind="stable")[: int(old.sum())]] = True
        results[label] = {
            "budget": metrics(test[2], keep, test[3]["reference"]),
            "threshold": metrics(test[2], scores >= cut, test[3]["reference"]),
        }
    (DATA / "linkage.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results)


if __name__ == "__main__":
    run()


def city_incidents(traffic=False, year=2022):
    """No social joins. Compare raw and grouped calls against a separate incident table."""
    calls, reference = (
        (f"traffic{year}06", f"crashes{year}06")
        if traffic
        else (f"calls{year}", f"shootings{year}")
    )
    raw = json.loads((DATA / (calls + ".json")).read_text())
    refs = json.loads((DATA / (reference + ".json")).read_text())
    entries = [
        (stamp(r["add_ts"]), r["cad_evnt_id"], location(r), r["radio_code"])
        for r in raw
        if location(r)
    ]
    groups = clusters(entries)
    anchors = [g[0] for g in groups]
    unique = {}
    for t, uid, p, code in sorted(entries):
        unique.setdefault(uid, (t, p, code))
    actual = {}
    for r in refs:
        if not location(r):
            continue
        if traffic:
            uid = r["collision_id"]
            t = stamp(r["crash_date"][:10] + "T" + r["crash_time"].zfill(5))
        else:
            uid = r["incident_key"]
            t = stamp(r["occur_date"][:10] + "T" + r["occur_time"].zfill(8))
        actual.setdefault(uid, (t, location(r)))
    tree = cKDTree([p for t, p in actual.values()])
    times = [t for t, p in actual.values()]

    def match(alerts):
        options = []
        for i, (t, p, _) in enumerate(alerts):
            for j in tree.query_ball_point(p, 200):
                dt = t - times[j]
                if abs(dt) <= 1200:
                    options.append(
                        (abs(dt) / 1200 + distance(p, tree.data[j]) / 200, i, j, dt)
                    )
        selected = set()
        found = set()
        delays = []
        for _, i, j, dt in sorted(options):
            if i not in selected and j not in found:
                selected.add(i)
                found.add(j)
                delays.append(dt)
        return (
            dict(
                alerts=len(alerts),
                matched=len(found),
                unmatched=len(alerts) - len(found),
                missed=len(actual) - len(found),
                median_signed_seconds=float(np.median(delays)) if delays else -1,
            ),
            found,
        )

    tight = []
    last = {}
    for t, point, code in unique.values():
        key = point, code
        if key not in last or t - last[key] > 60:
            tight.append((t, point, code))
            last[key] = t
    raw_metrics, baseline = match(list(unique.values()))
    result = dict(reference=len(actual), raw=raw_metrics)
    for name, alerts in (("grouped", anchors), ("tight", tight)):
        scores, found = match(alerts)
        scores.update(lost=len(baseline - found), gained=len(found - baseline))
        result[name] = scores
    if year == 2020:
        # A separate density check. Match at the arrival of the third call.
        triple, supported = match([g[2] for g in groups if len(g) >= 3])
        triple.update(lost=len(baseline - supported), gained=len(supported - baseline))
        result["three_calls"] = triple
        result["singletons"] = sum(len(g) == 1 for g in groups)
    return result
