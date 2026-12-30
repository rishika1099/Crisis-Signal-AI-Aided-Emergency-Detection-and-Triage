"""Offline streaming incident detector. No event keys or future posts in decisions."""

from collections import Counter, defaultdict
from itertools import combinations
import hashlib
import re
import networkx as nx
from crisissignal.models.build import handles, tokens
from crisissignal.network.incident_groups import cities

KINDS = {
    "shooting": r"shots fired|shootings?|shooters?|gunshots?|gunfire|gunman|opened fire|shot (?:at|in|near|outside|dead)|been shot|people shot|shots? heard|being shot",
    "explosion": r"blast|explosions?|exploded|bombings?|gas leak",
    "crash": r"crash(?:es|ed)?|collision|accident|derail\w*|hit by (?:a )?(?:car|bus|truck)|pileup",
    "fire": r"fire|ablaze|burning|flames|smoke",
    "violence": r"stabb\w*|assault\w*|attacking|hostage|break in",
    "medical": r"overdose|bleeding|unconscious|heart attack|can t breathe|not breathing|ambulance",
    "rescue": r"trapped|stranded|rescue me|flooding|stuck inside",
    "danger": r"gun|hiding|armed|in danger|send help|call 911",
}
RX = {k: re.compile(r"\b(?:" + p + r")\b") for k, p in KINDS.items()}
DIRECT = re.compile(
    r"\b(?:i|we|my|our|i m|we re) (?:\w+ ){0,3}(?:hiding|trapped|bleeding|shot|in danger|being attacked|can t breathe|can t get out|need an ambulance|not breathing)\b|\b(?:send (?:help|police|an ambulance)|please (?:help me|call 911)|help us)\b"
)
OBSERVE = re.compile(
    r"\b(?:i|we) (?:just )?(?:heard|see|saw|feel|felt|witnessed|ran from)\b"
)
OFFER = re.compile(
    r"\b(?:i can offer|we can provide|i can provide|available for|offering shelter|free rides)\b"
)
CHAT = re.compile(
    r"\b(?:thoughts and prayers|pray for|gun control|gun laws|anniversary|years ago|movie review|photo shoot|shooting stars?|shooting a video|drill|false alarm)\b"
)
URL = re.compile(r"https?://\S+", re.I)
EXTRA = {
    "lax",
    "nyc",
    "new york",
    "west texas",
    "san francisco",
    "new york city",
    "dc",
    "los angeles",
    "bronx",
    "queens",
    "manhattan",
    "sf",
    "philly",
    "atl",
}
NOISE = {
    "reading",
    "mobile",
    "normal",
    "hope",
    "media",
    "university",
    "victoria",
    "police",
    "national",
    "fire",
    "rescue",
    "south",
    "north",
    "west",
    "east",
    "today",
    "security",
    "school",
    "report",
    "orange",
    "victor",
    "pleasant",
}
STOP = set(
    "a an the of for on and at by in near to from via with rt this that s is was are has have been after it be about i we as now".split()
)


def fingerprint(value):
    return hashlib.sha256(value.encode()).hexdigest()[:16]


def place(words, gazetteer):
    text = " ".join(words)
    # Handle schools and campuses in towns below the city population cutoff.
    campus = re.search(r"\b(?:university|a m) (?:at )?([a-z]+)\b", text)
    if campus and campus[1] not in STOP | {
        "shooting",
        "campus",
        "police",
        "student",
        "students",
        "gunman",
    }:
        return campus[1]
    school = re.search(r"\b([a-z]+) high school\b", text)
    if school and school[1] not in STOP | {"local", "his", "her", "my", "their", "our"}:
        return school[1]
    for n in (3, 2, 1):
        for i in range(len(words) - n + 1):
            p = " ".join(words[i : i + n])
            if p in gazetteer:
                return p
    return None


def parse(row, gazetteer):
    raw = row["text"]
    words = tokens(raw)
    text = " ".join(words)
    kind = next((k for k, v in RX.items() if v.search(text)), None)
    direct = bool(
        DIRECT.search(text) or re.search(r"\b(?:call|dial) 911\b", raw.lower())
    )
    if direct and not kind:
        kind = "danger"
    if not kind and not OFFER.search(text):
        return None
    role = (
        "danger"
        if direct
        else (
            "offer"
            if OFFER.search(text)
            else (
                "discussion"
                if CHAT.search(text)
                else "witness" if OBSERVE.search(text) else "report"
            )
        )
    )
    origin = re.match(r"^\s*(?:rt|via)\s+@(\w+)", raw, re.I)
    return dict(
        time=row["time"],
        idx=row["idx"],
        kind=kind,
        place=place(words, gazetteer),
        role=role,
        words=set(words) - STOP,
        text=text,
        accounts=set(handles(raw)),
        urls=set(URL.findall(raw)),
        rt=bool(origin or raw.lower().startswith("rt ")),
        author=str(row.get("author_id") or "").lower().lstrip("@"),
        reply=str(row.get("reply_to") or "").lower().lstrip("@"),
    )


def overlap(a, b):
    return len(a & b) / max(1, len(a | b))


def ties(a, b):
    """Separate common origin from structural links. A mention can be a recipient."""
    same = a["author"] and a["author"] == b["author"]
    shared = a["accounts"] & b["accounts"]
    interacts = any(
        x["author"] and (x["author"] in y["accounts"] or x["author"] == y["reply"])
        for x, y in ((a, b), (b, a))
    )
    if same:
        return "author"
    if a["urls"] & b["urls"]:
        return "link"
    if overlap(a["words"], b["words"]) >= 0.68:
        return "copy"
    if interacts:
        return "interaction"
    if shared:
        return "mention"
    return None


class Cluster:
    def __init__(self, r):
        self.start = r["time"]
        self.place = r["place"]
        self.kind = r["kind"]
        self.members = []
        self.sources = []
        self.unique = []
        self.social = nx.Graph()
        self.contacts = {}
        self.peak = 0
        self.first_support = []
        self.bursts = 0
        self.links = Counter()
        self.edges = []
        self.alerts = {}
        self.roles = Counter()
        self.count = 0

    def add(self, r):
        self.roles[r["role"]] += 1
        urgent = r["role"] == "danger" and not r["rt"]
        good = r["role"] in ("danger", "witness", "report") and (
            urgent or r["score"] >= 0.5
        )
        if good:
            self.count += 1
            self.alerts.setdefault("text", r["time"])
            if urgent or self.count >= 3:
                self.alerts.setdefault("volume", r["time"])
            # Collapse copies before measuring disconnected source groups.
            if not r["rt"] and not any(
                ties(r, p) in ("copy", "link", "author") for p in self.unique
            ):
                self.unique.append(r)
                i = r["idx"]
                self.social.add_node(i)
                contacts = r["accounts"] | {v for v in (r["author"], r["reply"]) if v}
                for account in contacts:
                    if account in self.contacts:
                        self.social.add_edge(i, self.contacts[account])
                    self.contacts[account] = i
                self.sources = [min(c) for c in nx.connected_components(self.social)]
                self.peak = max(self.peak, len(self.sources))
            if urgent or len(self.unique) >= 3:
                self.alerts.setdefault("dedup", r["time"])
            if (urgent or len(self.sources) >= 3) and "network" not in self.alerts:
                self.alerts["network"] = r["time"]
                self.first_support = [r["idx"]] if urgent else list(self.sources)
        for p in reversed(self.members[-100:]):
            reason = ties(r, p)
            if reason:
                if (
                    reason in ("copy", "link")
                    and r["time"] - p["time"] <= 300
                    and (r["accounts"] & p["accounts"])
                ):
                    self.bursts += 1
                self.links[reason] += 1
                if len(self.edges) < 120:
                    self.edges.append([p["idx"], r["idx"], reason])
        self.members.append(r)

    def describe(self):
        account_graph = nx.Graph()
        directed = nx.DiGraph()
        for r in self.members:
            accounts = sorted(r["accounts"])
            account_graph.add_nodes_from(accounts)
            # A tag list contributes one total unit even if it contains 50 names.
            credit = 2 / max(2, len(accounts) * (len(accounts) - 1))
            for a, b in combinations(accounts, 2):
                account_graph.add_edge(
                    a,
                    b,
                    weight=account_graph.get_edge_data(a, b, {}).get("weight", 0)
                    + credit,
                )
            if r["author"]:
                for target in r["accounts"] | ({r["reply"]} if r["reply"] else set()):
                    if target != r["author"]:
                        directed.add_edge(r["author"], target)
        components = list(nx.connected_components(account_graph))
        communities = (
            nx.community.louvain_communities(account_graph, seed=17)
            if account_graph.size()
            else components
        )
        degree = dict(account_graph.degree(weight="weight"))
        rank = nx.pagerank(account_graph) if degree else {}
        bridge = (
            nx.betweenness_centrality(account_graph, k=min(64, len(degree)), seed=17)
            if degree
            else {}
        )
        broadcast = sum(len(r["accounts"]) > 8 for r in self.members)
        nodes = sorted(degree, key=lambda a: (-degree[a], a))[:30]
        network = dict(
            mentions=len(degree),
            coMentions=account_graph.size(),
            directed=directed.size(),
            communities=len(communities),
            components=len(components),
            authors=len({r["author"] for r in self.members if r["author"]}),
            nodes=[
                dict(
                    id=fingerprint(a),
                    degree=degree[a],
                    rank=round(rank[a], 5),
                    bridge=round(bridge[a], 5),
                    community=next(i for i, c in enumerate(communities) if a in c),
                )
                for a in nodes
            ],
            edges=[
                [fingerprint(a), fingerprint(b), w]
                for a, b, w in account_graph.edges(data="weight")
                if a in nodes and b in nodes
            ],
        )
        tier = (
            "direct"
            if any(r["role"] == "danger" and not r["rt"] for r in self.members)
            else (
                "network"
                if "network" in self.alerts
                else "limited" if "volume" in self.alerts else "watch"
            )
        )
        return dict(
            tier=tier,
            bursts=self.bursts,
            broadcast=broadcast,
            start=self.start,
            place=self.place,
            kind=self.kind,
            alerts=self.alerts,
            posts=len(self.members),
            reports=self.count,
            unique=len(self.unique),
            distinct=len(self.sources),
            peak=self.peak,
            firstSupport=self.first_support,
            roles=dict(self.roles),
            links=dict(self.links),
            network=network,
            edges=self.edges,
            timeline=[
                [r["idx"], r["time"], r["role"], round(r["score"], 3), r["rt"]]
                for r in self.members
            ],
            rows=[r["idx"] for r in self.members],
            reason=(
                "direct danger"
                if "network" in self.alerts
                and any(
                    r["role"] == "danger"
                    and not r["rt"]
                    and r["time"] == self.alerts["network"]
                    for r in self.members
                )
                else (
                    "multiple reports"
                    if "network" in self.alerts
                    else (
                        "linked or repeated reports"
                        if tier == "limited"
                        else "insufficient support"
                    )
                )
            ),
        )


def detect(rows, model, gazetteer=None):
    gazetteer = (cities() | EXTRA) - NOISE if gazetteer is None else gazetteer
    reports = [p for r in rows if (p := parse(r, gazetteer))]
    if not reports:
        return []
    scores, vectors = model([r["text"] for r in reports])
    for p, s, v in zip(reports, scores, vectors, strict=True):
        p["score"] = float(s)
        p["vector"] = v
    active = defaultdict(list)
    clusters = []
    for r in sorted(reports, key=lambda p: (p["time"], p["idx"])):
        # An explicit reply can provide context when the new post omits the place.
        if not r["place"] and r["reply"]:
            linked = [
                c
                for groups in active.values()
                for c in groups
                if r["time"] - c.start <= 7200
                and r["kind"] in (None, c.kind, "danger")
                and any(p["author"] == r["reply"] for p in c.members)
            ]
            if len(linked) == 1:
                linked[0].add(r)
                continue
        if r["role"] == "offer" and not r["kind"]:
            matches = [
                c
                for (location, _), groups in active.items()
                for c in groups
                if location and location == r["place"] and r["time"] - c.start <= 7200
            ]
            if len(matches) == 1:
                matches[0].add(r)
            continue
        if not r["place"]:
            if r["role"] == "danger":
                c = Cluster(r)
                clusters.append(c)
                c.add(r)
            continue
        k = (r["place"], r["kind"])
        candidates = [c for c in active[k] if r["time"] - c.start <= 7200]
        active[k] = candidates
        # A broad city alone cannot join late unrelated reports.
        matches = []
        for c in candidates:
            anchor = c.members[0]
            semantic = float(r["vector"] @ anchor["vector"])
            similarity = overlap(r["words"], anchor["words"])
            if (
                semantic >= 0.81
                or similarity >= 0.15
                or ties(r, anchor)
                or r["time"] - c.start <= 600
            ):
                matches.append((semantic + similarity, c.start, c))
        if matches:
            c = max(matches, key=lambda v: v[:2])[2]
        else:
            c = Cluster(r)
            clusters.append(c)
            active[k].append(c)
        c.add(r)
    return clusters


# Compare snapshots at the original trigger. Later evidence must never erase a
# previously visible danger report or extend an incident indefinitely.
ALIASES = {
    "sf": "san francisco",
    "nyc": "new york",
    "new york city": "new york",
    "philly": "philadelphia",
    "atl": "atlanta",
}
GENERIC = set(
    "news update breaking reports reported shooting shooter shots fired shot police dead wounded injured killed people suspect live via latest crash explosion fire scene mass multiple says after more this that from with about there they their have been were into outside where near hospital".split()
)
VENUE = re.compile(
    r"\b([a-z]+) (?:high school|elementary school|street|avenue|road|station|mall|theater|bridge|airport|plaza)\b"
)


def snapshot(cluster):
    t = cluster.alerts["volume"]
    first = []
    for p in cluster.members:
        if p["time"] > t:
            break
        if p["role"] == "danger" and not p["rt"]:
            return None
        if p["role"] in ("witness", "report", "danger") and p["score"] >= 0.5:
            first.append(p)
        if len(first) == 3:
            break
    if not cluster.place or len(first) < 3:
        return None
    area = ALIASES.get(cluster.place, cluster.place)
    terms = (
        set().union(*(r["words"] for r in first))
        - GENERIC
        - set(area.split())
        - set(cluster.place.split())
    )
    sites = {
        w for r in first for w in VENUE.findall(r["text"]) if w not in STOP | GENERIC
    }
    return dict(
        time=t,
        area=area,
        kind=cluster.kind,
        terms={s for s in terms if len(s) > 3},
        sites=sites,
        posts=first,
    )


def similarity(a, b):
    if (a["area"], a["kind"]) != (b["area"], b["kind"]):
        return None
    gap = b["time"] - a["time"]
    if not 0 <= gap <= 86400:
        return None
    if a["sites"] and b["sites"] and a["sites"].isdisjoint(b["sites"]):
        return None
    pairs = [(x, y) for x in a["posts"] for y in b["posts"]]
    if any(x["text"] == y["text"] or x["urls"] & y["urls"] for x, y in pairs):
        return 2.0, "repeated text or URL"
    score = max(float(x["vector"] @ y["vector"]) for x, y in pairs)
    common = len(a["terms"] & b["terms"])
    linked = any(ties(x, y) in ("interaction", "mention", "author") for x, y in pairs)
    if common >= 2 and score >= 0.84:
        return score, "shared details"
    if gap <= 21600 and common and score >= 0.80 and linked:
        return score, "shared details and account"
    if gap <= 21600 and score >= 0.91 and common:
        return score, "similar report"
    return None


def consolidate(groups):
    """Return parent index and reason for each update. Never chain through children."""
    roots = []
    updates = {}
    order = sorted(
        (c.alerts["volume"], i) for i, c in enumerate(groups) if "volume" in c.alerts
    )
    for t, i in order:
        now = snapshot(groups[i])
        if now is None:
            continue
        roots = [(j, r) for j, r in roots if t - r["time"] <= 86400]
        options = [
            (result[0], -r["time"], -j, result[1])
            for j, r in roots
            if (result := similarity(r, now))
        ]
        if options:
            _, _, neg, reason = max(options)
            updates[i] = (-neg, reason)
        else:
            roots.append((i, now))
    return updates


def review_time(cluster, is_update):
    if not is_update:
        return cluster.alerts.get("volume")
    # A later direct cue reopens a linked report at the cue's own timestamp.
    return next(
        (r["time"] for r in cluster.members if r["role"] == "danger" and not r["rt"]),
        None,
    )


def review_cards(groups, updates):
    cards = [g.describe() for g in groups]
    for i, card in enumerate(cards):
        card.update(card=i, updates=[], reviewTime=review_time(groups[i], i in updates))
    for i, (j, reason) in updates.items():
        cards[i].update(parent=j, mergeReason=reason)
        cards[j]["updates"].append(i)
    return cards
