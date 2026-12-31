"""Causal review decisions over the unchanged merged and sparse policies."""

import re
from collections import Counter
from crisissignal.models.build import tokens, handles
from crisissignal.network.incidents import (
    Cluster,
    DIRECT,
    CHAT,
    STALE,
    ALIASES,
    URL,
    locality_index,
    review_time,
    append_sparse,
)

# Only suppress clear nonliteral uses. An ambiguous or urgent plea stays visible.
PROTECT = re.compile(
    r"\b(?:911|sos|trapped|hiding|bleeding|injured|ambulance|in danger|send help|send police|"
    r"can t breathe|can t get out|not breathing|attacked|gunshots?|shots fired|"
    r"fire|burning|flood\w*|escape|safety|evacuate|rescue|medical|hospital|shooting|stabbing|gunfire|accident|crash|hurt|drowning|need help|threatening|danger|trouble|survive|"
    r"please help us(?: now| here|$)|save us|immediate danger|stranded|stuck|kidnap\w*|screaming|choking|unconscious|overdose|someone is|dying|shooter|gunman|armed|house fire|right now|immediately|emergency here)\b"
)
CIVIC = re.compile(
    r"\b(?:campaign|petition|donat\w*|chip in|fundrais\w*|vote|voting|election|deadline|"
    r"sign up|add your name|congress|legislation|our bill|democrats?|republicans?|"
    r"volunteer\w*|grants?|ndaa|november|reclaimingourtime|netneutrality)\b"
)
HELP = re.compile(
    r"\b(?:(?:will|would|could|can|god) help us\b|help us (?:better|understand|"
    r"fight back|take back|win|flip|pass|reach|achieve|meet|protect|build|deliver|"
    r"spread the word|wish|kick off|attain|pay special tribute|celebrate|organize|"
    r"keep organizing|keep on fighting|tell ourselves|take the next step|prioritize|"
    r"fight gun violence|secure .* future|make a difference|keep it up|reduce stress)\b)"
)
IDIOM = re.compile(
    r"\b(?:one shot (?:at|to)|shot at (?:pursuing|the american dream|the end of)|flu shot)\b"
)


def nonurgent(post):
    text = post["text"]
    if PROTECT.search(text) or re.search(r"\b911\b", post.get("raw", "")):
        return None
    cues = [m[0] for m in DIRECT.finditer(text)]
    if cues and all(c == "help us" for c in cues):
        if CIVIC.search(text):
            return "civic appeal"
        if HELP.search(text):
            return "figurative help"
    if len(cues) == 1 and cues[0].endswith("shot") and IDIOM.search(text):
        return "figurative shot"
    return None


# Reposts may justify review, but do not establish independent corroboration.
EVENT = re.compile(
    r"\b(?:(?P<shooting>active ?shooter|mass ?shooting|shooting|shooter|shots fired|gunfire|multiple people shot)|"
    r"(?P<crash>derail\w*|collision|crash\w*|accident|collided|struck a truck)|"
    r"(?P<collapse>(?:bridge|building|garage|roof) (?:has )?collaps\w*)|"
    r"(?P<explosion>explosions?|gas leak)|(?P<fire>structure fire|building fire|house fire)|"
    r"(?P<medical>unconscious|not breathing|cardiac arrest|overdose)|(?P<violence>stabb\w*))\b"
)
ACTIVE = re.compile(
    r"\b(?:breaking|just in|reports? of|reported|responding|on (?:the )?scene|ongoing|"
    r"lockdown|shelter in place|stay away|avoid the area|this morning|this afternoon|"
    r"this evening|right now|just happened|monitoring|police say|multiple injuries|"
    r"active ?shooter|shots fired|derail\w*|train|amtrak|bridge collapse\w*|"
    r"lanes? blocked|road closed|evacuat\w*|gas explosions?)\b"
)
PAST = re.compile(
    r"\b(?:last (?:month|summer)|days ago|months ago|aftermath|memorial|victims of|"
    r"since the|remembering|investigation|recovery|trial|sentenced|anniversary|"
    r"funeral|obituary|updates? on|resum\w*|restore\w*|tribute|memorial|fund\w*|rebuild\w*|months? after|days? after|commemorat\w*|recap|false report|not an active|no longer|simulation|"
    r"legislation|fundraiser|gun control|gun laws|political|stock market)\b"
)


def bulletin(row, index):
    raw = row["text"]
    words = tokens(raw)
    text = " ".join(words)
    if not EVENT.search(text) or not ACTIVE.search(text):
        return
    if STALE.search(text) or PAST.search(text) or CHAT.search(text):
        return
    options = []
    # Keep named roads and schools from displacing explicit town names.
    if re.search(r"\b(?:train|amtrak|derail\w*)\b", text) and not re.search(
        r"\b(?:breaking|today|this morning|injur\w*|reports?|just|respond\w*|passengers?|collid\w*|crashed)\b",
        text,
    ):
        return
    for clause in re.split(r"[!?;\n]|\bqt\b", raw, flags=re.I):
        parts = tokens(clause)
        line = " ".join(parts)
        for event in EVENT.finditer(line):
            if not ACTIVE.search(line):
                continue
            pos = len(line[: event.start()].split())
            end = pos + len(event[0].split())
            for i in range(max(0, pos - 10), min(len(parts), end + 9)):
                for size in range(min(4, len(parts) - i), 0, -1):
                    name = " ".join(parts[i : i + size])
                    state = parts[i + size : i + size + 1]
                    if name == "orange" and state in (["ca"], ["california"]):
                        area = name
                    elif name in index:
                        area = index[name]
                    else:
                        continue
                    if i < end and i + size > pos:
                        continue
                    if name in {
                        "early",
                        "ward",
                        "rifle",
                        "marathon",
                        "hospital",
                        "landing",
                        "center",
                        "island",
                        "union",
                        "international",
                        "federal",
                        "county",
                        "commercial",
                        "police",
                        "united",
                        "running",
                        "shooter",
                        "brothers",
                        "airport",
                    }:
                        continue
                    if size == 1 and (
                        parts[i + size : i + size + 2] == ["high", "school"]
                        or state in (["elementary"], ["high"], ["island"])
                    ):
                        continue
                    if state and state[0] in {
                        "st",
                        "street",
                        "road",
                        "ave",
                        "rd",
                        "blvd",
                        "avenue",
                    }:
                        continue
                    if not re.search(r"\b" + re.escape(name) + r"\b", clause, re.I):
                        continue
                    attached = i > 0 and parts[i - 1] in {
                        "at",
                        "in",
                        "outside",
                        "near",
                        "downtown",
                        "st",
                        "rd",
                        "street",
                        "road",
                    }
                    attached = attached or (
                        i > 1
                        and parts[i - 2 : i]
                        in (["at", "the"], ["in", "the"], ["near", "the"])
                    )
                    gap = max(pos - i - size, i - end)
                    if gap > 8:
                        continue
                    if not attached and not (
                        gap <= 2 and size > 1 and name.title() in clause
                    ):
                        continue
                    if (
                        name in ("sf", "atl", "dc", "us", "mit", "usc")
                        and name.upper() not in clause
                    ):
                        continue
                    options.append(((int(attached), size, -gap), area, event.lastgroup))
                    break
    if not options:
        return
    rank, place, kind = max(options)
    if any(a == rank and (p, k) != (place, kind) for a, p, k in options):
        return
    return dict(
        idx=row["idx"],
        time=row["time"],
        kind=kind,
        place=place,
        text=text,
        role="report",
        words=set(words),
        author=str(row.get("author_id") or "").lower().lstrip("@"),
        accounts=set(handles(raw)),
        urls=set(URL.findall(raw)),
        reply="",
        rt=bool(re.match(r"^\s*(?:rt|via)\s+@", raw, re.I)),
        score=0.0,
    )


def decide(rows, groups, links, sparse, index=None):
    """Keep an audit trail for every baseline card and issue new leads in time order."""
    index = locality_index() if index is None else index
    originals = {r["idx"]: r for r in rows}
    decisions = {}
    reasons = Counter()
    prior = []
    for i, c in enumerate([*groups, *sparse]):
        t = review_time(c, i in links) if i < len(groups) else c.members[-1]["time"]
        if t is None:
            continue
        if not c.place:
            post = c.members[0]
            reason = nonurgent(dict(post, raw=originals[post["idx"]]["text"]))
            if reason:
                decisions[i] = (None, reason)
                reasons[reason] += 1
                continue
        prior.append((t, i, c))
        decisions[i] = (t, None)
    prior.sort(key=lambda a: a[:2])
    cursor = 0
    visible = {}
    leads = []
    for row in sorted(rows, key=lambda r: (r["time"], r["idx"])):
        p = bulletin(row, index)
        if not p:
            continue
        t = p["time"]
        while cursor < len(prior) and prior[cursor][0] <= t:
            when, _, c = prior[cursor]
            visible[ALIASES.get(c.place, c.place), c.kind] = when
            cursor += 1
        key = p["place"], p["kind"]
        if key in visible and t - visible[key] <= 86400:
            continue
        visible[key] = t
        c = Cluster(p)
        c.add(p)
        c.first_support = [p["idx"]]
        leads.append(c)
    # A subsequent review can update an earlier bulletin only with evidence
    # available by the review time. Never suppress a direct danger trigger.
    by_key = {}
    offset = len(groups) + len(sparse)
    for i, lead in enumerate(leads, offset):
        by_key.setdefault((lead.place, lead.kind), []).append((i, lead.members[0]))
    alerts = [(c.start, c.place, c.kind) for c in leads]
    parents = {}
    for t, i, c in prior:
        support = [p for p in c.members if p["time"] <= t]
        candidates = by_key.get((c.place, c.kind), [])
        for j, p in candidates:
            if not 0 < t - p["time"] <= 7200:
                continue
            if any(x["role"] == "danger" and not x["rt"] for x in support):
                continue
            if any(
                x["idx"] == p["idx"] or x["urls"] & p["urls"] or x["text"] == p["text"]
                for x in support
            ):
                # Keep the new evidence visible, even if the bulletin predated
                # a different incident or its reference window.
                parents[i] = j
                break
        alerts.append((t, c.place, c.kind))
    return alerts, decisions, reasons, leads, parents


def apply_decisions(cards, plan):
    _, decisions, _, leads, parents = plan
    for i, c in enumerate(cards):
        c["previousTime"] = c["reviewTime"]
        if i in decisions:
            c["reviewTime"], c["filteredReason"] = decisions[i]
    for lead in leads:
        append_sparse(cards, [lead])
        cards[-1].update(
            tier="early", previousTime=None, reason="unverified local bulletin"
        )
    for i, j in parents.items():
        cards[i]["followupOf"] = j
        cards[j].setdefault("followups", []).append(i)
    return cards
