"""Read only US threads from the historical PHEME rumour archive."""

import hashlib, json, tarfile, subprocess, sys
from pathlib import Path
import networkx as nx
from crisissignal.network.evidence import time_ms

ARCHIVE = Path(__file__).resolve().parents[2] / "data/requests/pheme.tar.bz2"
DIGEST = "4c3cc2acacb2124c0d9d9858a9a33692ab29a068abbb6c72d870f9511e373dac"


def read():
    if not ARCHIVE.exists() and "--fetch" in sys.argv:
        ARCHIVE.parent.mkdir(exist_ok=True, parents=True)
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "https://ndownloader.figshare.com/files/6453753",
                "-o",
                str(ARCHIVE),
            ],
            check=True,
        )
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected PHEME release")
    seen = set()
    with tarfile.open(ARCHIVE, "r|bz2") as t:
        for f in t:
            parts = f.name.split("/")
            if (
                len(parts) != 6
                or parts[1] != "ferguson"
                or not parts[-1][:1].isdigit()
                or not f.isfile()
            ):
                continue
            p = json.load(t.extractfile(f))
            uid = p["id_str"]
            if uid in seen:
                continue
            seen.add(uid)
            yield dict(
                tweet_id=uid,
                text=p["text"],
                author_id=p["user"]["id_str"],
                reply_to=p.get("in_reply_to_user_id_str"),
                parent_id=p.get("in_reply_to_status_id_str"),
                root=parts[4] == "source-tweet",
                rumour=parts[2] == "rumours",
                event="ferguson",
            )


def replies(rows):
    """Resolved earlier parent posts only. Multiple replies need not be independent."""
    index = {str(r["tweet_id"]): i for i, r in enumerate(rows)}
    graph = nx.DiGraph()
    graph.add_nodes_from(range(len(rows)))
    for i, r in enumerate(rows):
        j = index.get(str(r.get("parent_id")))
        if (
            j is not None
            and time_ms(rows[j]) < time_ms(r)
            and (not r.get("reply_to") or r["reply_to"] == rows[j].get("author_id"))
        ):
            graph.add_edge(i, j)
    return graph


def audit(rows, graph, flags):
    authors = nx.DiGraph(
        (rows[i]["author_id"], rows[j]["author_id"]) for i, j in graph.edges
    )
    return dict(
        posts=len(rows),
        authors=len({r["author_id"] for r in rows}),
        roots=sum(r["root"] for r in rows),
        rumour_roots=sum(r["root"] and r["rumour"] for r in rows),
        resolved_replies=graph.number_of_edges(),
        author_edges=authors.number_of_edges(),
        threads=sum(len(g) > 1 for g in nx.weakly_connected_components(graph)),
        flags=len(flags),
        flags_with_parent=sum(graph.out_degree(i) > 0 for i in flags),
        flags_with_later_reply=sum(graph.in_degree(i) > 0 for i in flags),
    )


if __name__ == "__main__":
    rows = list(read())
    print(audit(rows, replies(rows), set()))
