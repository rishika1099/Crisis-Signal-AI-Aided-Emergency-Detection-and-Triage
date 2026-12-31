"""Replay unlabeled posts before joining adjudication keys for each experiment."""

import json
import torch
from crisissignal.archives.combined_us import pools, labels
from crisissignal.models.course import detect
from crisissignal.models.help_tune import OUT, restore, candidate, predict
from crisissignal.network.request_graph import analyze
from crisissignal.network.evidence import time_ms
from crisissignal.triage.help_requests import guarded
from crisissignal.evaluation.help_eval import metrics
from crisissignal.models.build import tokens
import hashlib


def compare(rows, net, info):
    ids = [i for i, r in enumerate(rows) if candidate(r)]
    subset = [rows[i] for i in ids]
    recurrent = {ids[i] for i in detect(subset)}
    scores = predict(net, subset)
    transformer = {i for i, s in zip(ids, scores) if s >= info["threshold"]}
    cards, graph = analyze(rows, transformer)
    versions = dict(
        v1=recurrent,
        v2=transformer,
        v3={c["row"] for c in cards if c["priority"]},
        rules={i for i in ids if guarded(rows[i])},
    )
    return versions, cards, graph


def score(rows, truth, take):
    result = metrics(truth, take)
    result["f1"] = (
        2 * len(truth & take) / (len(truth) + len(take)) if truth or take else -1
    )
    delays = []
    events = {rows[i]["event"] for i in truth}
    for event in events:
        positives = {i for i in truth if rows[i]["event"] == event}
        if positives & take:
            delays.append(
                min(time_ms(rows[i]) for i in positives & take)
                - min(time_ms(rows[i]) for i in positives)
            )
    result.update(
        positive_collections=len(events),
        matched_collections=len(delays),
        first_hit_ms=sorted(delays),
    )
    return result


def benchmark(rows, review, net, info):
    inputs = [
        {
            k: r[k]
            for k in ("tweet_id", "text", "author_id", "reply_to", "parent_id")
            if k in r
        }
        for r in rows
    ]
    versions, cards, graph = compare(inputs, net, info)
    valid = {
        i
        for i, r in enumerate(rows)
        if review.get(r.get("key")) not in (None, "uncertain")
    }
    truth = {i for i in valid if review[rows[i]["key"]] == "request"}

    def summarize(ids):
        return dict(
            scored=len(ids),
            **{
                name: score(rows, truth & ids, take & ids)
                for name, take in versions.items()
            }
        )

    events = {
        event: summarize({i for i in valid if rows[i]["event"] == event})
        for event in sorted({r["event"] for r in rows})
    }
    output = dict(
        stream=len(rows), network=graph, overall=summarize(valid), events=events
    )
    if all("rescue" in r for r in rows):
        proxy = {i for i, r in enumerate(rows) if r["rescue"]}
        output["search_rescue_proxy"] = {
            name: score(rows, proxy, take) for name, take in versions.items()
        }
    return output, cards, versions


def run():
    torch.set_num_threads(4)
    net, info = restore()
    held, review, other, raw, past, new = pools()
    fresh = labels(
        new,
        "combined_us.csv",
        "13d34a150b965a708bd7ab75e02235b66e4797c8daee5feb3d93f8b8eea0565e",
    )
    # Keep every parent in the social graph. Score only the first eligible text.
    seen = {r["key"] for r in other}
    for r in raw:
        key = hashlib.sha256(" ".join(tokens(r["text"])).encode()).hexdigest()
        if key not in seen and key in past:
            r["key"] = key
        seen.add(key)
    results = {}
    for tag, rows, annotations in [
        ("new", new, fresh),
        ("repeat", held, review),
        ("additional", other, past),
        ("ferguson", raw, past),
    ]:
        print(tag, len(rows), flush=True)
        results[tag], cards, versions = benchmark(rows, annotations, net, info)
        print(results[tag]["overall"], flush=True)
        (OUT / (tag + "_replay.json")).write_text(
            json.dumps(
                dict(
                    rows=rows,
                    cards=cards,
                    versions={k: sorted(v) for k, v in versions.items()},
                )
            )
        )
    (OUT / "combined.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    run()
