import json
from pathlib import Path
import unittest
from unittest.mock import patch
from crisissignal.network.request_graph import analyze, social
from crisissignal.triage.combined import package, describe, locate
from crisissignal.models.course import words
from tests.test_help_requests import post, PLEA, REPORT


class CombinedTests(unittest.TestCase):
    def test_replies_only_earlier(self):
        parent = post(1, "Some conversation", "a")
        reply = post(2, "Need police reform", "b", parent_id=parent["tweet_id"])
        direct = post(3, PLEA, "c", parent_id=reply["tweet_id"])
        cards, stats = analyze([parent, reply, direct], {1, 2})
        self.assertEqual(stats["maxDepth"], 2)
        self.assertEqual(stats["replies"], 2)
        self.assertEqual(stats["deferred"], 1)
        self.assertFalse(cards[0]["priority"])
        self.assertTrue(cards[1]["priority"])
        self.assertEqual(cards[1]["depth"], 2)
        self.assertGreater(cards[0]["pageRank"], 0)

    def test_evidence_before_and_after(self):
        distress = post(2, "We are hiding from gunfire", "a", "x")
        later = post(3, REPORT, "b", "x")
        earlier = post(1, REPORT, "b", "x")
        for rows, expected in [
            ([distress], False),
            ([distress, later], False),
            ([distress, earlier], True),
        ]:
            cards, _ = analyze(rows, set())
            self.assertEqual(cards[0]["priority"], expected)
        cards, _ = analyze([distress], {0})
        self.assertTrue(cards[0]["priority"])

    def test_absent_accounts(self):
        summary, *_ = social([post(1, "@help"), post(2, "@help")])
        self.assertEqual(summary["knownAuthors"], 0)
        self.assertEqual(summary["links"], 2)

    def test_local_privacy_and_routing(self):
        r = post(2, PLEA + " @secretHandle", "private_author", "secret_site")
        cards, _ = analyze([r], {0})
        result = package([r], cards, dict(v3=[0]))
        for forbidden in [
            r["text"],
            r["tweet_id"],
            "secretHandle",
            "private_author",
            "secret_site",
        ]:
            self.assertNotIn(forbidden, json.dumps(result))
        self.assertEqual(result[0]["team"], "Police and EMS")
        self.assertTrue(result[0]["urgent"])
        self.assertEqual(describe(post(3, "I can help with shelter"))["role"], "offer")
        self.assertNotIn("secrethandle", " ".join(words(r["text"])))

    def test_bound_cluster_preserves_people(self):
        rows = [post(i, PLEA, str(i), "mall") for i in [1, 50, 3600002]]
        result = package(rows, [], dict(v1=[0, 1, 2]))
        self.assertEqual([r["incidentSize"] for r in result], [2, 2, 1])

    def test_ambiguous_city(self):
        with patch(
            "crisissignal.triage.combined.gazetteer",
            return_value={
                "springfield": [
                    ("Springfield", "OH", 0, 0),
                    ("Springfield", "IL", 1, 1),
                ]
            },
        ):
            self.assertIsNone(locate("Springfield"))
            self.assertEqual(locate("Springfield IL")[1], "IL")

    def test_reports(self):
        data = json.loads(
            (Path(__file__).resolve().parents[1] / "results/combined.json").read_text()
        )
        self.assertEqual(len(data["new"]["events"]), 10)
        self.assertFalse(set(data["new"]["events"]) & set(data["repeat"]["events"]))
        for report in data.values():
            for v in ("v1", "v2", "v3", "rules"):
                for metric in ("found", "missed", "false_alerts"):
                    self.assertEqual(
                        report["overall"][v][metric],
                        sum(e[v][metric] for e in report["events"].values()),
                    )
