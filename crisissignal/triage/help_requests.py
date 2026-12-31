"""Offline request-first triage. A social link never creates or suppresses a plea."""

from collections import defaultdict, deque
import json
import re
import sys
import networkx as nx
from crisissignal.models.build import handles, tokens
from crisissignal.network.evidence import time_ms

NEED = re.compile(
    r"\b(?:need(?:s|ing)?|request(?:s|ing)?|send|require(?:s)?|desperate for|looking for) (?:\w+ ){0,4}"
    r"(?:help|rescu\w*|evacuat\w*|ambulance|police|medic\w*|boat|oxygen|insulin|assistance|safety|transport|ems)\b"
    r"|\b(?:please |someone |anyone |can you |come )?(?:help|rescue|save|evacuate) (?:us|me|my|our|them|him|her|this family)\b"
    r"|\b(?:(?:rescue|ambulance|evacuation) (?:needed|required)|please (?:help|rescue|send)|send help|sos|call (?:the )?(?:police|an ambulance)|get us out|come get)\b"
)
RISK = re.compile(
    r"\b(?:trapped|stranded|hiding|bleeding|unconscious|not breathing|can t breathe|can t get out|water (?:is )?rising|on (?:the )?roof|stuck|at gunpoint|in danger|being attacked|been shot|i m shot|i was shot|we re flooded)\b"
)
PERSON = re.compile(
    r"\b(?:i|i m|we|my|our|us|me|him|her|they|family|parents|friend|kids|children|elderly|people|baby|someone|woman|man|victim)\b"
)
RESOURCE = re.compile(
    r"\b(?:ambulance|medics?|police|ems|rescu\w*|evacuat\w*|boat|oxygen|insulin|emergency|asap|immediately|urgent\w*|right now)\b"
)
OFFER = re.compile(
    r"\b(?:anyone (?:else )?need help|if (?:you|anyone|someone|u) (?:need|needs|are|is)|i can (?:help|offer|provide)|we can (?:help|offer|provide)|available to help|here to help|offering|have a boat|willing to help)\b"
)
ADVICE = re.compile(
    r"\b(?:do not call|don t call|if you (?:see|hear|have|re)|in case of|only call|should call|please share this number|for information|for assistance call|safety tips)\b"
)
OTHER = re.compile(
    r"\b(?:donat\w*|fundrais\w*|gofundme|pray\w*|campaign|petition|legislation|volunteers?|contribute|supplies|relief efforts|rebuild\w*|vote|blood drive|help us (?:raise|spread|pass|fight|support|find)|god help|lord help|help us (?:get the word|earn|build|congratulate|continue|reach|ensure|make|improve|understand)|help me (?:share|understand)|need your help|would help us|will help us)\b"
)
DONE = re.compile(
    r"\b(?:has been rescued|have been rescued|were rescued|already rescued|no longer need|found safe|now safe|was rescued|rescued yesterday|no longer trapped)\b"
)
STREET = re.compile(
    r"\b(\d{1,6} (?:[a-z]+ ){1,3}(?:st|street|rd|road|ave|avenue|drive|dr|blvd|lane|ln|ct|court|way))\b"
)
URL = re.compile(r"https?://\S+", re.I)
DROP = set(
    "emergency immediate please rescue needs need help send trapped stranded police water anyone people family someone right rising flood hurricane urgent boat this that with from there them their they your have some still been could".split()
)


def intent(raw):
    s = " ".join(tokens(raw))
    danger = bool(RISK.search(s) and PERSON.search(s))
    call = bool(
        re.search(r"\b(?:call|dial|tried|calling)\s*9[ -]?1[ -]?1\b", raw, re.I)
    )
    ask = bool(NEED.search(s) or call)
    explicit = bool(
        re.search(
            r"\b(?:send (?:help|police|an ambulance)|rescue (?:us|me)|help (?:us|me) now|i need an ambulance|we need help|please help me|please call)\b",
            s,
        )
    )
    firsthand = bool(re.search(r"\b(?:i|my|we|me|us|our)\b", s)) and not re.match(
        r"^\s*rt\b", raw, re.I
    )
    if DONE.search(s) and not explicit:
        return "resolved"
    if (
        explicit
        and re.search(r"\b(?:send help|please call|please help me|help us now)\b", s)
        and not ADVICE.search(s)
    ):
        return "direct" if firsthand else "relay"
    if re.search(
        r"\b(?:i|we) (?:need|require) (?:urgent |immediate )?help (?:now|asap|immediately)\b",
        s,
    ):
        return "direct" if firsthand else "relay"
    if (
        re.search(
            r"\b(?:heart is bleeding|no one trapped|no one is trapped|if you get trapped|was trapped|were trapped|drill|joke)\b",
            s,
        )
        and not explicit
    ):
        return "discussion"
    if re.search(
        r"\b(?:i|we) (?:am |are |m |re )?(?:trapped|hiding|bleeding|stranded|being attacked|in danger|can t breathe|can t get out)\b",
        s,
    ):
        return "distress" if not ask else ("direct" if firsthand else "relay")

    if not explicit and not (
        danger and re.search(r"\b(?:i m|we re|my family|i am|we are)\b", s)
    ):
        if OFFER.search(s):
            return "offer"
        if ADVICE.search(s):
            return "advice"
        if OTHER.search(s) and not danger:
            return "discussion"
    if ask and (
        explicit
        or RESOURCE.search(s)
        or call
        or danger
        or re.search(
            r"\b(?:help (?:us|me) please|shooting|gunman|attack|fire|flooding|dying|shooter|rescueneeded)\b",
            s,
        )
    ):
        return "direct" if firsthand else "relay"
    if danger and (
        firsthand
        or re.search(r"\b(?:kids|family|baby|children|elderly|woman|man|victim)\b", s)
    ):
        return "distress"
    return "unclear" if ask else "discussion"


# Retain explicit pleas in the absence of a clear counter-signal. A
# transformer can also promote an implicit emergency missed by the rules.
NONPERSONAL = re.compile(
    r"\b(?:dogs?|cats?|horses?|puppies|pets?|animals?|livestock|shelter animals|fundrais\w*|gofundme|donat\w*|volunteers?|prayers?|pray|lord|hotline|thank you|thanks|if you|if u|please share|help me share|we urge|please retweet|recovery|lost everything|help us raise|how can i help)\b"
)
PERSONAL = re.compile(
    r"\b(?:i m|we re|i am|we are|my|our|kids|child\w*|baby|elderly|mother|father|dad|mom|grandma|grandpa|family|families|woman|man|people|person|victim\w*)\b"
)


def hybrid(r, hit):
    s = " ".join(tokens(r["text"]))
    risk = bool(RISK.search(s) and PERSONAL.search(s))
    if intent(r["text"]) in ("direct", "relay"):
        return risk or not NONPERSONAL.search(s) or (hit and bool(PERSONAL.search(s)))
    return hit and (
        risk
        or bool(
            re.search(
                r"\b(?:need\w* (?:an? |to be )?(?:rescue\w*|ambulance|boat)|rescue needed|send police|evacuation needed)\b",
                s,
            )
        )
    )


def guarded(r):
    return hybrid(r, False)


def prepare(items):
    """Use post time, never archive order, and preserve the original row number."""
    seen = set()
    for i, r in enumerate(items):
        if not isinstance(r, dict) or not isinstance(r.get("text"), str):
            raise ValueError("Each post needs text")
        uid = str(r.get("tweet_id", ""))
        if (
            not uid.isascii()
            or not uid.isdecimal()
            or not 10**15 <= int(uid) < 2**63
            or uid != str(int(uid))
            or uid in seen
        ):
            raise ValueError("Expected unique Twitter snowflake IDs")
        seen.add(uid)
        yield dict(r, idx=i, time=time_ms(r))


def account(value):
    return str(value or "").strip().lower().lstrip("@")


def summarize(card, anchor, sources, now):
    # Repeated authors, same-source reposts and near copies cannot add votes.
    graph = nx.Graph()
    records = [anchor] + sources
    for k, a in enumerate(records):
        graph.add_node(a["idx"])
        for b in records[:k]:
            if (
                a["thread"] == b["thread"]
                or a["author"] == b["author"]
                or a["links"] & b["links"]
                or len(a["terms"] & b["terms"]) / max(1, len(a["terms"] | b["terms"]))
                >= 0.65
            ):
                graph.add_edge(a["idx"], b["idx"])
    reps = sorted(
        min(c) for c in nx.connected_components(graph) if anchor["idx"] not in c
    )
    card.update(additionalSourceGroups=len(reps), supportRows=reps)
    if reps:
        card["support"] = "distinct reports"
        if card["firstSupportDelayMs"] is None:
            card["firstSupportDelayMs"] = now - anchor["time"]
    elif sources:
        card["support"] = "linked only"


HAZARDS = {
    "violence": r"shoot\w*|shot\w*|gun\w*|armed|hiding|stabbed|attack\w*",
    "water": r"flood\w*|boat|attic|roof|water|drown\w*",
    "fire": r"fire|burn\w*|smoke|flames",
    "medical": r"ambulance|medic\w*|bleeding|unconscious|breathing|overdose",
    "traffic": r"collision|crash|wreck|accident",
}

SITE = re.compile(
    r"\b([a-z]{3,}) (?:canyon|ridge|creek|street|st|ave|avenue|road|rd|boulevard|drive|lane|plaza|hospital|mall|station|high school|elementary school|airport)\b"
)
GENERIC = set(
    "the near high school main our their elementary fire police every this from area county local first other any your his her gas that home into with".split()
)


def context_sites(text):
    return {"named:" + m[0] for m in SITE.finditer(text) if m[1] not in GENERIC}


def triage(items, priority=None):
    """Build a bounded graph of reports that share concrete case details."""
    if not isinstance(items, list):
        raise ValueError("Expected a JSON array")
    rows = sorted(prepare(items), key=lambda r: (r["time"], r["idx"]))
    from crisissignal.archives.ferguson import replies

    graph = replies(items)
    threads_by_row = {
        i: min(group) for group in nx.weakly_connected_components(graph) for i in group
    }
    recent = defaultdict(deque)
    out = []
    waiting = {}
    for r in rows:
        raw = r["text"]
        i = r["idx"]
        t = r["time"]
        label = intent(raw)
        if priority is not None and i in priority and label not in {"direct", "relay"}:
            label = "possible request"
        request = label in {"direct", "relay", "distress", "possible request"}
        relevant = (
            request
            or RISK.search(" ".join(tokens(raw)))
            or re.search(
                r"\b(?:shots fired|gunfire|fire|flooded|shooting|gunman|rescue|ambulance|crash|evacuation)\b",
                raw,
                re.I,
            )
        )
        if not relevant or label in {"resolved", "offer", "advice"}:
            continue
        author = account(r.get("author_id"))
        reply = account(r.get("reply_to"))
        mentions = set(handles(raw))
        links = set(URL.findall(raw))
        terms = set(tokens(raw))
        hazards = {
            k
            for k, pattern in HAZARDS.items()
            if re.search(r"\b(?:" + pattern + r")\b", " ".join(tokens(raw)))
        }
        street = {x for x in STREET.findall(raw.lower())}
        anchors = {"street:" + x for x in street} | context_sites(" ".join(tokens(raw)))
        # Only a caller-provided specific site can substitute for an address.
        site = str(r.get("site_id") or "").strip()
        if site:
            anchors.add("site:" + site)
        affected = account(r.get("subject_id"))
        if affected:
            anchors.add("subject:" + affected)
        keys = anchors | {"contact:" + x for x in mentions | {author, reply} if x}
        record = dict(
            hazards=hazards,
            idx=i,
            time=t,
            terms=terms,
            author=author,
            thread=threads_by_row[i],
            mentions=mentions,
            reply=reply,
            links=links,
            anchors=anchors,
            repost=bool(re.match(r"^\s*(rt|via)\s+@", raw, re.I)),
        )
        prior = {}
        neighborhood = set()
        for key in keys:
            q = recent[key]
            while q and t - q[0]["time"] > 3600000:
                q.popleft()
            for p in q:
                if p["time"] < t:
                    prior[p["idx"]] = p
        context = []
        independent = []
        for j, p in prior.items():
            shared = anchors & p["anchors"]
            addressed = bool(
                (reply and reply == p["author"])
                or (author and author == p["reply"])
                or author in p["mentions"]
                or p["author"] in mentions
            )
            if mentions & p["mentions"]:
                neighborhood.add(j)
            if not shared and not (
                addressed
                and (terms & p["terms"]) - DROP
                and any(len(w) > 4 for w in (terms & p["terms"]) - DROP)
            ):
                continue
            if any(
                a.split(":", 1)[0] == b.split(":", 1)[0]
                and a != b
                and not a.startswith("named:")
                for a in anchors
                for b in p["anchors"]
            ):
                continue
            if hazards and p["hazards"] and not hazards & p["hazards"]:
                continue
            context.append(j)
            if (
                not shared
                or not author
                or not p["author"]
                or record["repost"]
                or p["repost"]
                or addressed
                or threads_by_row[i] == threads_by_row[j]
            ):
                continue
            if not hazards & p["hazards"]:
                continue
            # Street names alone can recur across cities. Require a scoped site or person.
            if not any(key.startswith(("site:", "subject:")) for key in shared):
                continue
            independent.append(j)
        # Revisit prior pleas when a later report supplies evidence. Keep
        # reception and first corroboration times separate.
        if request:
            card = dict(
                row=i,
                intent=label,
                priorRows=sorted(context),
                laterRows=[],
                sharedRecipientCount=len(neighborhood),
                additionalSourceGroups=0,
                support="unconfirmed",
                supportRows=[],
                firstSupportDelayMs=None,
            )
            out.append(card)
            waiting[i] = (card, record, [])
        if request or any(j in waiting for j in context):
            if request:
                card["support"] = "linked only" if context else "unconfirmed"
                waiting[i][2].extend(prior[j] for j in independent)
                summarize(*waiting[i], t)
            for j in context:
                if j not in waiting:
                    continue
                old, anchor, others = waiting[j]
                old["laterRows"].append(i)
                if old["support"] == "unconfirmed":
                    old["support"] = "linked only"
                if j in independent:
                    others.append(record)
                    summarize(old, anchor, others, t)
        for key in keys:
            recent[key].append(record)
    threads = nx.Graph()
    for card in out:
        i = card["row"]
        threads.add_node(i)
        threads.add_edges_from((i, j) for j in card["priorRows"] + card["laterRows"])
    groups = {
        i: min(group) for group in nx.connected_components(threads) for i in group
    }
    for card in out:
        card["contextGroup"] = groups[card["row"]]
        # An adjacency list with local row references only. Preserve the
        # distinction between a credible lead and confirmed identity.
        i = card["row"]
        card["parentRows"] = sorted(graph.successors(i))
        card["replyRows"] = sorted(graph.predecessors(i))
        if priority is not None:
            card["priorityReview"] = i in priority
        card["review"] = True
    return out


if __name__ == "__main__":
    items = json.load(sys.stdin)
    priority = None
    if "--guarded" in sys.argv:
        priority = {i for i, r in enumerate(items) if guarded(r)}
    elif "--tuned" in sys.argv:
        from crisissignal.models.help_tune import restore, classify

        list(prepare(items))
        hits = classify(*restore(), items)
        priority = {i for i, r in enumerate(items) if hybrid(r, i in hits)}
    print(json.dumps(triage(items, priority)))
