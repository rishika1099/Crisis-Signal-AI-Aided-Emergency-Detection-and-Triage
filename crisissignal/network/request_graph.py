"""Priority at arrival and retrospective network diagnostics are kept separate."""

import re
import networkx as nx
from crisissignal.archives.ferguson import replies
from crisissignal.models.build import handles, tokens
from crisissignal.network.evidence import time_ms
from crisissignal.triage.help_requests import RISK, PERSON, intent, triage, account


def social(rows):
    """Directed reply and mention network. Missing authors stay post-local."""
    graph = nx.DiGraph()
    authors = []
    for i, r in enumerate(rows):
        author = account(r.get("author_id"))
        node = "id:" + author if author else "post:" + str(i)
        authors.append(node)
        graph.add_node(node)
        targets = {"id:" + x for x in handles(r["text"])}
        if account(r.get("reply_to")):
            targets.add("id:" + account(r["reply_to"]))
        for target in sorted(targets - {node}):
            graph.add_edge(
                node,
                target,
                weight=graph.get_edge_data(node, target, {}).get("weight", 0) + 1,
            )
    threads = replies(rows)
    for i, j in threads.edges:
        if authors[i] != authors[j] and not graph.has_edge(authors[i], authors[j]):
            graph.add_edge(authors[i], authors[j], weight=1)
    active = graph.subgraph([v for v in graph if graph.degree(v)]).copy()
    communities = (
        nx.community.louvain_communities(active.to_undirected(), seed=42)
        if active
        else []
    )
    community = {node: n for n, group in enumerate(communities) for node in group}
    central = nx.pagerank(active, max_iter=400) if active else {}
    depth = {}
    for i in reversed(list(nx.topological_sort(threads))):
        depth[i] = max((depth[j] + 1 for j in threads.successors(i)), default=0)
    summary = dict(
        knownAuthors=len({a for a in authors if a.startswith("id:")}),
        links=graph.number_of_edges(),
        communities=len(communities),
        replies=threads.number_of_edges(),
        maxDepth=max(depth.values(), default=0),
        crossCommunity=sum(community[a] != community[b] for a, b in active.edges),
    )
    return summary, authors, community, central, depth


def decide(rows, card, flag):
    """Use only strictly earlier parent text and source support available at arrival."""
    i = card["row"]
    text = " ".join(tokens(rows[i]["text"]))
    danger = bool(RISK.search(text) and PERSON.search(text))
    if card["firstSupportDelayMs"] == 0 and danger:
        return True, "prior source support"
    if not flag:
        return False, "secondary review"
    if (
        card["parentRows"]
        and not danger
        and not re.search(
            r"\b(?:please|send help|help me|help us|i need|we need|sos|now|urgent|ambulance|rescue|immediately)\b",
            text,
        )
    ):
        if all(
            intent(rows[j]["text"]) in {"discussion", "advice", "resolved", "offer"}
            for j in card["parentRows"]
        ):
            return False, "reply to discussion"
    return True, "text priority"


def analyze(rows, flags):
    cards = triage(rows, flags)
    stats, authors, community, central, depth = social(rows)
    for c in cards:
        i = c["row"]
        author = authors[i]
        c["priority"], c["reason"] = decide(rows, c, i in flags)
        c.update(
            depth=depth[i],
            community=community.get(author, -1),
            pageRank=central.get(author, 0.0),
            supportingCommunities=len(
                {
                    community[authors[j]]
                    for j in c["supportRows"]
                    if authors[j] in community
                }
            ),
        )
    stats.update(
        promoted=sum(c["priority"] and c["row"] not in flags for c in cards),
        deferred=sum(not c["priority"] and c["row"] in flags for c in cards),
        linked=sum(bool(c["priorRows"]) for c in cards),
        supported=sum(c["firstSupportDelayMs"] == 0 for c in cards),
    )
    return cards, stats
