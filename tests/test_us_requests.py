import csv
import json
import unittest
from pathlib import Path
from collections import Counter

HERE = Path(__file__).resolve().parents[1]


class DatasetTests(unittest.TestCase):
    def setUp(self):
        with (HERE / "annotations/us_requests.csv").open() as f:
            self.rows = list(csv.DictReader(f))
        self.metrics = json.loads((HERE / "results/us_requests.json").read_text())

    def test_manifest(self):
        self.assertEqual(len(self.rows), 672)
        self.assertEqual(len({r["sha256"] for r in self.rows}), len(self.rows))
        split = {}
        for r in self.rows:
            self.assertRegex(r["sha256"], r"^[a-f0-9]{64}$")
            self.assertEqual(r["split"], split.setdefault(r["event"], r["split"]))
            self.assertEqual(r["annotator"], "assistant")
        self.assertEqual(
            Counter(r["label"] for r in self.rows), dict(R=67, D=282, I=234, O=38, X=51)
        )

    def test_holdout(self):
        hold = [r for r in self.rows if r["split"] != "train" and r["label"] != "X"]
        for mode in (
            "lexical",
            "context",
            "high_recall",
            "conservative",
            "filtered_lexical",
        ):
            stats = self.metrics[mode]
            for event in {r["event"] for r in hold}:
                labels = [r["label"] for r in hold if r["event"] == event]
                self.assertEqual(len(labels), sum(stats[event].values()))
                self.assertEqual(
                    labels.count("R"), stats[event]["tp"] + stats[event]["fn"]
                )
            self.assertEqual(sum(stats["all"].values()), len(hold))

    def test_replay(self):
        old = json.loads((HERE / "results/evidence_eval.json").read_text())["unseen"][
            "screened"
        ]
        replay = self.metrics["replay"]
        self.assertEqual(old, replay["previous"])
        for counts in replay.values():
            self.assertEqual(sum(counts.values()), 3287)
            self.assertEqual(counts["tp"] + counts["fn"], 5)


@unittest.skipUnless(
    (HERE / "data/intent_us/packet.json").exists(), "Build the archive locally"
)
class LocalIntentTests(unittest.TestCase):
    def test_fingerprint(self):
        from crisissignal.archives.intent_dataset import ROOT, labeled

        rows = json.loads((ROOT / "packet.json").read_text())
        labeled(rows)
        rows[0]["text"] += " changed"
        with self.assertRaises(ValueError):
            labeled(rows)

    def test_recall_floor(self):
        from crisissignal.models.intent_retrain import cutoff
        import numpy as np

        y = np.array([True, False, True, True])
        s = np.array([0.6, 0.9, -0.1, 0.6])
        self.assertEqual(cutoff(y, s, 1), -0.1)
        self.assertEqual(cutoff(y, s, 0.5), 0.6)
        with self.assertRaises(ValueError):
            cutoff(y & False, s, 1)


class TransferTests(unittest.TestCase):
    def test_controls_and_totals(self):
        r = json.loads((HERE / "results/transfer.json").read_text())
        for mode in ("embedding", "direction", "filtered"):
            events = r[mode]
            for metric, value in events["all"].items():
                self.assertEqual(
                    value,
                    sum(
                        events[k][metric]
                        for k in (
                            "brooklyn",
                            "dallas",
                            "saugus",
                            "houston",
                            "march",
                            "maryland",
                            "florence",
                        )
                    ),
                )
            self.assertEqual(events["news"]["fn"] + events["news"]["tp"], 0)
        self.assertEqual(
            r["replay"]["previous"],
            json.loads((HERE / "results/us_requests.json").read_text())["replay"][
                "conservative"
            ],
        )

    def test_advice(self):
        from crisissignal.triage.context_rank import advice_only

        self.assertTrue(advice_only("seek shelter immediately".split()))
        self.assertFalse(advice_only("seek shelter we need an ambulance".split()))
        self.assertFalse(advice_only("police en route please send help".split()))
        self.assertFalse(advice_only("shots fired".split()))

    def test_launcher(self):
        import crisis

        for script, *_ in crisis.ALIASES.values():
            self.assertEqual(len(list(crisis.PACKAGE.glob("*/" + script + ".py"))), 1)


class DispatchTests(unittest.TestCase):
    def test_no_trade_for_lost_request(self):
        from crisissignal.evaluation.dispatch import allowed, compare
        import numpy as np

        result = compare(
            np.array([True, True, False]),
            np.array([True, False, True]),
            np.array([False, True, False]),
        )
        self.assertFalse(allowed(result))
        self.assertEqual(result["lost"], 1)

    def test_log_boundary(self):
        from crisissignal.archives.fetch_calls import log_rows

        log = """24-120   1230  911 - DISTURBANCE    Unfounded
 Location/Address: secret
 Narrative:
              CALLER REPORTS A LOUD NOISE
 Narrative:
              LATER RESPONSE DETAILS
24-121   1250  Phone - OTHER    Services Rendered
 Narrative:
              DO NOT INCLUDE THIS
"""
        self.assertEqual(list(log_rows(log)), [("caller reports a loud noise", True)])

    def test_disagreement(self):
        from tempfile import TemporaryDirectory
        from crisissignal.archives.intent_dataset import reconcile, write_blank

        with TemporaryDirectory() as tmp:
            a, b, c = [Path(tmp) / n for n in "abc"]
            rows = [("abc", "example", "event")]
            write_blank(rows, a)
            with self.assertRaises(FileExistsError):
                write_blank(rows, a)
            a.write_text("sha256,text,label\nabc,example,I\n")
            b.write_text("sha256,text,label\nabc,example,R\n")
            self.assertEqual(reconcile(rows, a, b, c), 0)
            self.assertIn("abc,event,X,0", c.read_text())
