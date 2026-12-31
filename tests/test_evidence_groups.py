import json
from pathlib import Path
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parents[1]


class AggregateTests(unittest.TestCase):
    def test_reports(self):
        report=json.loads((HERE/'results/evidence_eval.json').read_text())
        for key,r in report.items():
            if key=='weights':continue
            for model in ['previous','context','forms','combined','screened','support_trial']:
                m=r[model]
                self.assertEqual(sum(m.values()),r['rows'])
                self.assertEqual(m['tp']+m['fn'],r['previous']['tp']+r['previous']['fn'])
            for k in ['tp','fp']:
                self.assertLessEqual(r['screened'][k],r['combined'][k])
            self.assertLessEqual(r['positive_cards'],r['cards'])
        self.assertEqual(report['unseen']['rows'],3287)
        self.assertEqual(report['unseen']['known_sources'],0)

    def test_reference(self):
        data=json.loads((HERE/'results/linkage.json').read_text())
        for model in ['first_only','corroborated']:
            r=data[model]['budget']
            self.assertEqual(r['found']+r['unmatched'],r['reviews'])
            self.assertEqual(r['reviews'],data['assault_codes']['reviews'])
            self.assertLessEqual(r['found'],data['test']['linked'])


class GroupTests(unittest.TestCase):
    def test_anchor_and_repeated_calls(self):
        from crisissignal.network.call_linkage import clusters
        data=[(0,'a',(0,0),'10S1'),(10,'a',(0,0),'10S1'),(15,'b',(110,0),'34S1'),
              (20,'c',(220,0),'34S1'),(301,'d',(0,0),'10S1')]
        self.assertEqual([len(g) for g in clusters(data[::-1])],[2,1,1])

    def graph(self,changes=None):
        import numpy as np
        from crisissignal.network.incident_groups import graph
        from crisissignal.models.build import tokens
        rows=[]
        for i,text in enumerate(['Cars are trapped near Pine Road after a crash',
                                 'Crash at Pine Road, families need urgent assistance']):
            rows.append(dict(words=tokens(text),text=text,event='a',author_id=str(i+1),
                             tweet_id=str((10000+100*i)<<22)))
        rows[1].update(changes or {})
        with patch('crisissignal.network.incident_groups.cities',return_value=set()):
            return graph(rows[::-1],np.array([[1.,0],[.85,.52678]]))

    def test_evidence_direction(self):
        a,b=self.graph()
        self.assertEqual(a['prior'],[1])
        self.assertEqual(a['known'],1)
        self.assertEqual(b['prior'],[])
        self.assertEqual(a['root'],1)

    def test_exclusions(self):
        for change in [dict(event='b'),dict(author_id='1'),dict(tweet_id=str(10000<<22)),
                       dict(tweet_id=str(6000000<<22)),dict(text='Crash on Elm Road'),
                       dict(text='RT Crash at Pine Road')]:
            self.assertEqual(self.graph(change)[0]['prior'],[])

    def test_input(self):
        from crisissignal.triage.review_incidents import parse
        r=dict(text='Is there help?',tweet_id='200',event='a')
        with self.assertRaises(ValueError):parse([r,r])
        with self.assertRaises(ValueError):parse([dict(r,tweet_id='')])

    @unittest.skipUnless((HERE/'data/extra/incident_policy.npz').exists(),'Build local models')
    def test_offline_inference(self):
        from crisissignal.triage.review_incidents import review
        out=review([dict(text='Is there help?',tweet_id='200',event='a')])
        self.assertEqual(out[0]['rank'],1)
        self.assertEqual(out[0]['earlierRows'],[])
        self.assertNotIn('text',out[0])


class IncidentReplayTests(unittest.TestCase):
    def clusters(self, rows, score=1):
        from crisissignal.network.incidents import detect
        import numpy as np

        def classifier(texts):
            return [score]*len(texts), np.ones((len(texts),1))

        return detect([dict(idx=i,time=i+1,**r) if 'time' not in r else dict(idx=i,**r)
                       for i,r in enumerate(rows)],classifier,{'denver','boston'})

    def test_danger_without_explicit_request(self):
        c=self.clusters([dict(text="I'm hiding in the bathroom. Someone has a gun.")],0)[0]
        self.assertEqual(c.alerts['network'],1)
        self.assertIsNone(c.place)
        self.assertEqual(c.describe()['tier'],'direct')

    def test_copy_and_retweet(self):
        r=dict(text='Boston shooting outside the station @source')
        c=self.clusters([r,r,dict(text='RT @source Boston shooting outside the station')])[0]
        self.assertIn('volume',c.alerts)
        self.assertNotIn('network',c.alerts)
        self.assertEqual(len(c.unique),1)

    def test_shared_accounts_and_bridge(self):
        rows=[dict(text='Boston gunfire at the mall @red'),
              dict(text='Police respond to Boston shooting @blue'),
              dict(text='Boston shots fired outside campus @red @blue')]
        c=self.clusters(rows)[0]
        self.assertIn('dedup',c.alerts)
        self.assertNotIn('network',c.alerts)
        self.assertEqual(len(c.sources),1)
        graph=c.describe()['network']
        self.assertEqual(graph['coMentions'],1)
        self.assertNotIn('@red',json.dumps(c.describe()))

    def test_late_bridge_preserves_prior_decision(self):
        rows=[dict(text='Boston gunfire @red'),
              dict(text='Boston shooting police responding @blue'),
              dict(text='Gunman outside Boston central station @green')]
        bridge=dict(text='Boston shooter escaped @blue @red @green')
        c=self.clusters(rows+[bridge])[0]
        self.assertEqual(c.alerts['network'],3)
        self.assertEqual(c.first_support,[0,1,2])
        self.assertEqual(len(c.sources),1)

    def test_offer_and_reply(self):
        c=self.clusters([dict(text='Boston fire at station',author_id='alpha'),
                         dict(text='I can provide shelter',reply_to='alpha',author_id='beta')])[0]
        self.assertEqual(c.count,1)
        self.assertEqual(c.roles['offer'],1)
        self.assertEqual(c.describe()['network']['directed'],1)

    def test_bounds(self):
        rows=[dict(time=t,text=s) for t,s in [(7300,'Boston fire'),(1,'Boston fire'),
              (9,'Denver fire'),(5,'Boston gunshots')]]
        self.assertEqual(len(self.clusters(rows)),4)

    def test_reference_matching(self):
        from crisissignal.evaluation.incidents_eval import match,TEST,DEV
        self.assertTrue(TEST.isdisjoint(DEV))
        ref={'case':('1970-01-01T00:00+00:00','fire',{'boston'})}
        alerts=[(t,'boston','fire') for t in (-1,2,3,21601)]+[(1,'denver','fire')]
        m=match(alerts,ref)
        self.assertEqual((m['matched'],m['unmatched'],m['repeat']),(1,4,1))
        self.assertEqual(m['seconds']['case'],2)

    def test_benchmark_accounting(self):
        r=json.loads((HERE/'results/incidents.json').read_text())
        for k in ['individual','text','volume','dedup','network']:
            self.assertEqual(r[k]['matched']+r[k]['missed'],r['references'])
            self.assertEqual(r[k]['matched']+r[k]['unmatched'],r[k]['alerts'])
        self.assertEqual(r['tiers']['limited']+r['network']['alerts'],r['volume']['alerts'])
        for k in ['nyc_shootings','nyc_crashes']:
            for mode in ['raw','grouped']:
                self.assertEqual(r[k][mode]['matched']+r[k][mode]['missed'],r[k]['reference'])

    def test_anchor_and_update_history(self):
        from crisissignal.network.incidents import consolidate, review_cards
        groups = self.clusters([
            dict(time=t+i, text="Boston shooting at Arlington station")
            for t in (1, 50000, 90000) for i in range(3)
        ])
        updates = consolidate(groups)
        self.assertEqual(set(updates), {1})
        cards = review_cards(groups, updates)
        self.assertEqual(cards[0]["updates"], [1])
        self.assertEqual(cards[1]["parent"], 0)
        self.assertEqual([c["reviewTime"] for c in cards], [3, None, 90002])

    def test_different_venues_and_direct_cues(self):
        from crisissignal.network.incidents import consolidate
        rows = [
            dict(time=t+i, text=f"Boston shooting outside downtown {site} station")
            for t, site in [(1, "Arlington"), (8000, "Copley")] for i in range(3)
        ]
        rows.append(dict(time=16000, text="Boston shooting outside downtown Arlington station send help"))
        groups = self.clusters(rows)
        self.assertEqual(len(groups), 3)
        self.assertEqual(consolidate(groups), {})

    def test_late_danger_reopens_update(self):
        from crisissignal.network.incidents import consolidate, review_cards
        rows = [dict(time=t+i, text="Boston shooting at Arlington station")
                for t in (1, 8000) for i in range(3)]
        rows.append(dict(time=8100, text="Boston shooting at Arlington station send help"))
        groups = self.clusters(rows)
        cards = review_cards(groups, consolidate(groups))
        self.assertEqual(cards[1]["parent"], 0)
        self.assertEqual(cards[1]["reviewTime"], 8100)

    def test_merge_replay(self):
        report = json.loads((HERE / "results/incidents.json").read_text())
        for split in (report, report["holdout"]):
            self.assertEqual(split["volume"]["seconds"], split["merged"]["seconds"])
            self.assertLess(split["merged"]["alerts"], split["volume"]["alerts"])
            for mode, key in [("volume", "audit"), ("merged", "remaining")]:
                self.assertEqual(sum(split[key].values()), split[mode]["unmatched"])
        for kind in ["shootings", "crashes"]:
            city = report[f"nyc_{kind}_2021"]
            self.assertEqual(city["tight"]["lost"], 0)


class SparseReviewTests(unittest.TestCase):
    index = {"boston": "boston", "mit": "cambridge", "watertown": "watertown",
             "sanfrancisco": "san francisco", "denver": "denver"}

    def reviews(self, rows, baseline=()):
        from unittest.mock import patch
        from crisissignal.network.incidents import sparse_reviews, append_sparse
        with patch("crisissignal.network.incidents.cities", return_value=set(self.index)):
            posts = [dict({"time": i+1, "idx": i}, **r) for i, r in enumerate(rows)]
            return append_sparse([], sparse_reviews(posts, baseline, self.index))

    def test_clause_and_time(self):
        rows = [dict(text="Explosion in Boston, and now a shooting at MIT.")]
        cards = self.reviews(rows, [(2, "cambridge", "shooting")])
        self.assertEqual((cards[0]["place"], cards[0]["kind"]), ("cambridge", "shooting"))
        self.assertEqual(cards[0]["reviewTime"], 1)
        self.assertIsNone(cards[0]["timeline"][0][3])
        self.assertFalse(self.reviews(rows, [(0, "cambridge", "shooting")]))

    def test_sparse_roles(self):
        for text, kind in [("Shots fired in Watertown", "shooting"),
                           ("Crash blocking lanes in #SanFrancisco", "crash"),
                           ("Person unconscious in Denver", "medical"),
                           ("Man stabbed in Boston", "violence")]:
            with self.subTest(text=text):
                self.assertEqual(self.reviews([dict(text=text)])[0]["kind"], kind)

    def test_rejected_signals(self):
        for text in ["RT @news Shots fired in Boston", "No shots fired in Boston",
                     "Active shooter drill in Denver", "Shots fired on Boston Road",
                     "Shots fired in Denver?", "Shots fired in Watertown last night",
                     "Active shooter in Boston and active shooter in Denver"]:
            with self.subTest(text=text):
                self.assertFalse(self.reviews([dict(text=text)]))

    def test_pair_support(self):
        first = dict(text="Police responding to depot accident in Boston", author_id="one")
        second = dict(text="Reports of crash in Boston near depot bridge", author_id="two")
        cards = self.reviews([first, second])
        self.assertEqual(cards[0]["reviewTime"], 2)
        self.assertEqual(cards[0]["firstSupport"], [0, 1])
        self.assertFalse(self.reviews([first, first]))
        self.assertFalse(self.reviews([first, dict(second, author_id="one")]))
        self.assertFalse(self.reviews([first, dict(second, time=1900)]))
        self.assertFalse(self.reviews([dict(r, text=r["text"]+" @source") for r in (first,second)]))

    def test_replay_retains_first_matches(self):
        data = json.loads((HERE / "results/incidents.json").read_text())
        for split in (data, data["holdout"], data["unseen"], data["congress"]):
            original = split["merged"]
            expanded = split["sparse"]
            self.assertEqual(original["alerts"] + sum(split["added_by_kind"].values()),
                             expanded["alerts"])
            for name, t in original["seconds"].items():
                self.assertLessEqual(expanded["seconds"][name], t)
            self.assertEqual(expanded["matched"] + expanded["missed"], split["references"])
        self.assertGreater(data["congress"]["sparse"]["matched"], data["congress"]["merged"]["matched"])
        self.assertEqual(data["congress"]["control_added"], 0)


class EarlyReviewTests(unittest.TestCase):
    def plan(self, texts):
        from crisissignal.network.incidents import detect, consolidate, review_cards
        from crisissignal.network.early_review import decide, apply_decisions
        import numpy as np

        rows = [dict(idx=i, time=100+i, text=text) for i, text in enumerate(texts)]
        def classify(items):
            return np.ones(len(items)), np.ones((len(items), 1))
        index = {"boston": "boston", "denver": "denver"}
        groups = detect(rows, classify, set(index))
        links = consolidate(groups)
        plan = decide(rows, groups, links, [], index)
        cards = apply_decisions(review_cards(groups, links), plan)
        self.assertEqual(sorted((c["reviewTime"], c["place"] or "", c["kind"])
                                for c in cards if c["reviewTime"] is not None),
                         sorted((t, place or "", k) for t, place, k in plan[0]))
        return cards

    def test_appeals_and_idioms_are_auditable(self):
        cards = self.plan(["Help us pass this bill in Congress", "We have one shot to get this right"])
        self.assertEqual(len(cards), 2)
        self.assertTrue(all(c["reviewTime"] is None and c["filteredReason"] for c in cards))
        self.assertEqual([c["previousTime"] for c in cards], [100, 101])

    def test_unlocated_danger_overrides(self):
        for plea in ["Please help us", "Help us reach safety", "I am hiding at a campaign event",
                     "Help us, call 911 at the election office", "Help us escape the fire"]:
            with self.subTest(plea=plea):
                self.assertEqual(self.plan([plea])[0]["reviewTime"], 100)

    def test_later_evidence_does_not_replace_early_report(self):
        text = "Breaking shooting reported in Boston"
        first = self.plan([text])
        full = self.plan([text]*3)
        self.assertEqual([c["reviewTime"] for c in first if c["tier"] == "early"], [100])
        self.assertEqual([c["reviewTime"] for c in full if c["tier"] == "early"], [100])
        self.assertEqual(full[0]["reviewTime"], 102)
        self.assertEqual(full[0]["followupOf"], 1)

    def test_reports_with_ambiguous_or_stale_context(self):
        from crisissignal.network.early_review import bulletin
        for text in ["Breaking active shooter drill in Denver", "Shooting reported on Denver Street",
                     "Shooting reported in Denver yesterday", "Shooting reported in Denver and in Boston! Shooting reported in Boston"]:
            with self.subTest(text=text):
                self.assertIsNone(bulletin(dict(idx=1, text=text, time=0), {"denver":"denver", "boston":"boston"}))

    def test_preserves_every_first_match(self):
        report = json.loads((HERE / "results/incidents.json").read_text())
        for r in [report] + [report[k] for k in ("holdout", "unseen", "congress", "fresh_us")]:
            audit = r["review_audit"]
            self.assertEqual((audit["lost"], audit["delayed"]), (0, 0))
            self.assertEqual(r["early"]["alerts"], r["sparse"]["alerts"] + audit["leads"]
                             - sum(audit["filtered"].values()))
            for k, t in r["sparse"]["seconds"].items():
                self.assertLessEqual(r["early"]["seconds"][k], t)
