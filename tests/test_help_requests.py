import json
import unittest
from pathlib import Path

from crisissignal.triage.help_requests import intent, triage

PLEA = "We are hiding from a gunman, send help"
REPORT = "Shots fired near the east exit"


def post(ms, text, author=None, site=None, **kw):
    return dict(
        tweet_id=str((10**11 + ms) << 22),
        text=text,
        author_id=author,
        site_id=site,
        **kw
    )


class HelpTests(unittest.TestCase):
    def test_roles(self):
        for text, label in [
            (PLEA, "direct"),
            ("Please rescue them, family trapped", "relay"),
            ("We are hiding", "distress"),
            ("I can help with rescue", "offer"),
            ("They have been rescued", "resolved"),
            ("If you see smoke call 911", "advice"),
        ]:
            self.assertEqual(intent(text), label, text)

    def test_unlinked_plea_is_retained(self):
        (card,) = triage([post(0, PLEA + " @operator"), post(1, REPORT + " @operator")])
        self.assertTrue(card["review"])
        self.assertEqual(card["support"], "unconfirmed")
        self.assertNotIn("operator", json.dumps(card))

    def test_later_support_and_source_collapse(self):
        (card,) = triage(
            [
                post(10, REPORT, "b", "x"),
                post(0, PLEA, "a", "x"),
                post(20, REPORT, "c", "x"),
                post(30, "Gunfire and shooting at entrance", "b", "x"),
            ]
        )
        self.assertEqual(card["priorRows"], [])
        self.assertEqual(card["laterRows"], [0, 2, 3])
        self.assertEqual(card["additionalSourceGroups"], 1)
        self.assertEqual(card["firstSupportDelayMs"], 10)

    def test_prior_subject(self):
        (card,) = triage(
            [
                post(0, REPORT, "b", subject_id="case"),
                post(5, PLEA, "a", subject_id="case"),
            ]
        )
        self.assertEqual(card["supportRows"], [0])
        self.assertEqual(card["firstSupportDelayMs"], 0)

    def test_social_dependency(self):
        for other in [
            post(1, REPORT, "a", "x"),
            post(1, REPORT, "b", "x", reply_to="a"),
            post(1, REPORT, None, "x"),
            post(1, "RT @xyz " + REPORT, "b", "x"),
            post(1, REPORT + " https://example.org", "b", "x"),
        ]:
            (card,) = triage([post(0, PLEA + " https://example.org", "a", "x"), other])
            self.assertEqual(card["support"], "linked only")
            self.assertIsNone(card["firstSupportDelayMs"])

    def test_context_and_conflicts(self):
        for other in [
            post(3600001, REPORT, "b", "x"),
            post(1, REPORT, "b", "y"),
            post(1, "Fire at the entrance", "b", "x"),
            dict(post(0, REPORT, "b", "x"), tweet_id=str((10**11 << 22) + 1)),
        ]:
            (card,) = triage([post(0, PLEA, "a", "x"), other])
            self.assertEqual(card["support"], "unconfirmed")
        a, b = triage(
            [
                post(0, PLEA + " at River Station"),
                post(50, PLEA + " near River Station"),
            ]
        )
        self.assertEqual(a["contextGroup"], b["contextGroup"])
        self.assertEqual(b["support"], "linked only")

    def test_invalid(self):
        for rows in [None, [{}], [post(0, PLEA)] * 2]:
            with self.assertRaises(ValueError):
                triage(rows)

    def test_saved_holdout(self):
        saved = json.loads(
            (Path(__file__).resolve().parents[1] / "results/help_eval.json").read_text()
        )["heldout_review"]
        self.assertEqual(len(saved["events"]), 8)
        self.assertEqual(saved["author_ids"], 0)
        self.assertEqual(saved["all"]["require_support"]["reviews"], 0)
        self.assertEqual(
            saved["all"]["text"]["found"] + saved["all"]["text"]["missed"], 13
        )
