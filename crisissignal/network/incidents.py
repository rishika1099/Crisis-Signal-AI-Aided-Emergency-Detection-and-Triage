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


# Sparse evidence is intentionally separate from the trained three-report policy.
CAMPUS = {
    "mit": "cambridge",
    "ucla": "los angeles",
    "nyu": "new york",
    "usc": "los angeles",
    "ucsd": "san diego",
    "ucla hospital": "los angeles",
}
AMBIGUOUS = (
    STOP
    | NOISE
    | GENERIC
    | set(
        "will can my us me at all union center spring surprise college station town independence paradise enterprise society park washington point home while may now way many man woman young chase vehicle city driver car people traffic street road north south hill red alert county new first school water river area major mountain view green valley mission shelter sun day clear air burns wild west central beach lake".split()
    )
)
SPARSE_RX = {
    "shooting": r"shots fired|gun ?shots?|gunfire|gun ?fight|shootout|firefight|active shooter|shootings?|opened fire|gunned down|(?:person|man|woman|officer|child|people) shot",
    "crash": r"crash(?:es|ed)?|collision|accident|derailment|pedestrian struck|hit by a car|pileup",
    "medical": r"overdose|unconscious|not breathing|cardiac arrest|heart attack|collapsed",
    "violence": r"stabbing|stabbed|assault|hostage",
    "fire": r"wildfires?|brush fire|structure fire|house fire|fires?|flames|ablaze",
    "explosion": r"explosion|gas leak|bombing",
}
HAZARD = re.compile(
    "|".join(r"\b(?P<" + k + ">" + v + r")\b" for k, v in SPARSE_RX.items())
)
SPECIFIC = re.compile(
    r"\b(?:shots fired|gunshots?|active shooter|gunfire|gunfight|shootout|opened fire|gunned down|officer shot|shooting at|(?:person|man|woman|child) shot|pedestrian struck|not breathing|cardiac arrest|unconscious|stabbed|structure fire|house fire|evacuat\w*|leave now|acres|spreading|trapped|injur\w*|overturned|blocking|lanes? (?:closed|blocked)|derailment|gas leak|send help|call 911)\b"
)
STALE = re.compile(
    r"\b(?:yesterday|last (?:night|week|year)|years? ago|anniversary|memorial|movie|game|photo|practice|drill|hoax|rumou?r|unconfirmed|no (?:reports? of |active )?(?:shots|shooting|gunfire|shooter|fire|crash)|not (?:a |an )?(?:shooting|fire|active shooter)|cleared|all clear|contained|reopened|suspect arrested|investigation into|video games?|fire department|fire station)\b"
)


def locality_index():
    import json
    from crisissignal.archives.fetch_calls import DATA

    names = set(json.loads((DATA / "localities.json").read_text())) | cities() | EXTRA
    names -= set(
        "california arizona oregon texas virginia florida georgia colorado nevada kansas indiana ohio illinois kentucky maryland pennsylvania michigan minnesota montana mississippi louisiana arkansas utah nebraska alaska hawaii wyoming iowa delaware wisconsin tennessee alabama missouri idaho vermont maine massachusetts oklahoma grill strong canyon".split()
    )
    names = {n for n in names if len(n) >= 4 and n not in AMBIGUOUS}
    return {
        **{n: n for n in names},
        **{
            n.replace(" ", ""): n
            for n in sorted(names)
            if " " in n and n.replace(" ", "") not in names
        },
        **ALIASES,
        **CAMPUS,
        "the bronx": "bronx",
    }


def local_report(row, index):
    raw = row["text"]
    if re.match(r"^\s*(?:rt|via)\s+@", raw, re.I):
        return
    clean = URL.sub(" ", re.sub(r"@\w+", " ", raw))
    clean = re.sub(r"#([a-z]{3,})(fire|shooting|crash)\b", r"\1 \2", clean, flags=re.I)
    clean = re.sub(r"(?<=\d),(?=\d)", "", clean)
    words = tokens(clean)
    text = " ".join(words)
    if CHAT.search(text) or OFFER.search(text) or STALE.search(text):
        return
    # A named fire tag alone does not establish a locality.
    fire_names = {m.lower() for m in re.findall(r"#([a-z]+)fire\b", raw, re.I)}
    options = []
    # Prefer a place attached to the hazard over a city in a list of news stories.
    for clause in re.split(r"[,;!\n]|\band (?=now\b)", clean, flags=re.I):
        parts = tokens(clause)
        line = " ".join(parts)
        hazards = list(HAZARD.finditer(line))
        if not hazards:
            continue
        for i in range(len(parts)):
            for size in (4, 3, 2, 1):
                if i + size > len(parts):
                    continue
                key = " ".join(parts[i : i + size])
                if key not in index:
                    continue
                if key in fire_names and parts[i + size : i + size + 1] == ["fire"]:
                    continue
                if parts[i + size : i + size + 1] and parts[i + size] in {
                    "road",
                    "street",
                    "avenue",
                    "rd",
                    "st",
                    "canyon",
                    "hwy",
                    "highway",
                }:
                    continue
                prep = i > 0 and parts[i - 1] in {
                    "in",
                    "at",
                    "near",
                    "outside",
                    "into",
                    "from",
                    "entering",
                    "through",
                }
                if (
                    key not in cities()
                    and key not in EXTRA
                    and not (
                        prep
                        or key in CAMPUS
                        or re.search(
                            r"\b"
                            + re.escape(key.title())
                            + r"\b|#"
                            + re.escape(key)
                            + r"\b",
                            clause,
                        )
                        or key.upper() in clause.split()
                    )
                ):
                    continue
                for h in hazards:
                    j = len(line[: h.start()].split())
                    end = j + len(h[0].split())
                    if j < i + size and end > i:
                        continue
                    gap = max(i - end, j - i - size)
                    if gap > 6:
                        continue
                    rank = (int("now" in parts), int(prep), int(i >= end), -gap, size)
                    options.append(
                        (
                            rank,
                            index[key],
                            h.lastgroup,
                            line,
                            prep or key in CAMPUS,
                            "?" in clause.split(".")[0],
                        )
                    )
                break
    if not options:
        return
    options.sort(reverse=True)
    rank, area, kind, line, attached, question = options[0]
    if any(x[0] == rank and x[1] != area for x in options):
        return
    witness = bool(OBSERVE.search(text))
    strong = bool(SPECIFIC.search(text) or witness)
    if re.search(
        r"\b(pray\w*|yesterday|last night|victims|funeral|coverage|remember|recap|resume|resumes|tomorrow|donate|death toll|investigat\w*|shelter|recovery|condolences|suspect in custody)\b",
        text,
    ):
        return
    if kind == "fire":
        strong = bool(
            re.search(
                r"\b(evacuate now|leave now|trapped|structure fire|house fire|triggering evacuations|mandatory evacuations?|evacuations underway|spreading rapidly)\b",
                text,
            )
            or witness
        )
    if kind == "explosion":
        strong = witness or "gas leak" in line
    if kind == "shooting":
        strong = witness or bool(
            re.search(
                r"\b(shots fired|gunshots?|active shooter|gunfire|gunfight|shootout|opened fire|gunned down|officer shot|shooting at|(?:person|man|woman|child) shot)\b",
                line,
            )
        )
    if question and not witness and re.search(r"\w\?(?:\s|$)", clean):
        return
    if (
        not attached
        and not witness
        and not re.search(
            r"\b(scanner|breaking|alert|evacuat\w*|blocked|blocking|injur\w*|leave now|acres)\b",
            text,
        )
    ):
        strong = False
    if not strong and not (
        attached
        and re.search(
            r"\b(now|just|currently|breaking|reports?|reported|responding|scene|lockdown|blocked|injuries|police)\b",
            line,
        )
    ):
        return
    return dict(
        idx=row["idx"],
        time=row["time"],
        text=text,
        words=set(words) - STOP,
        role="witness" if witness else "report",
        kind=kind,
        place=area,
        author=str(row.get("author_id") or "").lower().lstrip("@"),
        reply=str(row.get("reply_to") or "").lower().lstrip("@"),
        accounts=set(handles(raw)),
        urls=set(URL.findall(raw)),
        rt=False,
        strong=strong,
        score=0.0,
    )


def sparse_reviews(rows, baseline, index=None):
    """Additional provisional reviews. Only previously visible alerts can block one."""
    index = locality_index() if index is None else index
    pending = defaultdict(list)
    visible = {}
    existing = iter(sorted(baseline, key=lambda x: x[0]))
    prior = next(existing, None)
    for row in sorted(rows, key=lambda x: (x["time"], x["idx"])):
        r = local_report(row, index)
        if not r:
            continue
        t = r["time"]
        while prior and prior[0] <= t:
            when, area, kind = prior
            visible[ALIASES.get(area, area), kind] = when
            prior = next(existing, None)
        key = r["place"], r["kind"]
        if key in visible and t - visible[key] <= 86400:
            continue
        recent = [p for p in pending[key] if t - p["time"] <= 1800]
        support = next(
            (
                p
                for p in recent
                if not ties(p, r)
                and (p["words"] & r["words"])
                - GENERIC
                - AMBIGUOUS
                - set(r["place"].split())
                - {
                    "shootings",
                    "crash",
                    "accident",
                    "wildfire",
                    "collision",
                    "explosion",
                    "stabbing",
                    "overdose",
                }
            ),
            None,
        )
        if not r["strong"] and not support:
            pending[key] = recent[-49:] + [r]
            continue
        visible[key] = t
        evidence = [support, r] if support else [r]
        cluster = Cluster(evidence[0])
        for p in evidence:
            cluster.add(p)
        cluster.first_support = [p["idx"] for p in evidence]
        yield cluster


def append_sparse(cards, clusters):
    for c in clusters:
        item = c.describe()
        item.update(
            tier="sparse",
            reviewTime=c.members[-1]["time"],
            card=len(cards),
            updates=[],
            reason=(
                "specific single report"
                if len(c.members) == 1
                else "two reports without observed ties"
            ),
            unique=len(c.members),
            peak=len(c.members),
            reports=len(c.members),
            distinct=len(c.members),
        )
        # The provisional rule has no calibrated model score.
        for entry in item["timeline"]:
            entry[3] = None
        cards.append(item)
    return cards
