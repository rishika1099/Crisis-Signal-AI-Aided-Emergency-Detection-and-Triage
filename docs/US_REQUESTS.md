# US emergency requests, offline experiment

## Labeling

The [manifest](../annotations/us_requests.csv) contains 672 provisional assistant annotations across 31 historical US event collections. I reviewed normalized text before scoring, sometimes using truncated previews. There was no independent human adjudication. A label describes apparent intent. It cannot establish authenticity or current danger.

| Code | Count | Working definition |
| --- | ---: | --- |
| R | 67 | Active request, relay or concrete unmet rescue need. Includes emergency equipment, blood, animal evacuation, urgent supplies, immediate volunteers and restoration of essential services. |
| I | 234 | Incident report, warning, response update or completed rescue without a clear outstanding appeal |
| O | 38 | Offer or available assistance |
| D | 282 | Discussion, generic advice, prayers, fundraising, jokes or unrelated background |
| X | 51 | Unclear or out of scope, omitted from fitting and evaluation |

A request takes priority over an accompanying report. Distinguishing a relay from news about trapped people is subjective. For human review, regenerate the local packet, hide labels and scores, have two people label the same full posts independently and adjudicate disagreements before replacing provisional labels. No human agreement has been measured.

The sources are [TREC-IS](https://www.dcs.gla.ac.uk/~richardm/TREC_IS/2020/data.html), [CrisisBench](https://huggingface.co/datasets/timhigins/crisisbench), [HumAID](https://huggingface.co/datasets/QCRI/HumAID-events) and an [archived disaster tweet CSV](https://github.com/shahp7575/disaster-tweets/blob/master/socialmedia-disaster-tweets-DFE.csv). US scope is based on event metadata or topic filters. Background chatter can be unrelated or from elsewhere. The 11 shooting collections include 185 rows before exclusions. Seven other collections cover explosions, a pier fire, rail incidents, a crash and a bombing. The rest cover severe weather, flooding and wildfires.

[Sampling code](../crisissignal/archives/intent_dataset.py) removes exact normalized duplicates across sources, samples within events in digest order by strong, weak and background cues (tiers 0, 1, 2), then adds rescue and medical candidates (3, 4). Near copies may remain. Hashes allow source matching and do not guarantee anonymity. Keep text and model caches local. Some sources contain names and addresses.

## Holdout design

The custom model trains on 330 usable rows from 15 groups including 43 requests. All 16 evaluation groups stay outside fitting and threshold calibration. Pittsburgh and STEM were reserved before training to include shooting positives. Some events influenced prior project experiments. The classifier uses frozen BGE and E5 representations, language cues and a new class-balanced logistic regression. The baseline uses hashed words and bigrams. No prior supervised weights enter these two classifiers. The annotator also designed the features, so a blind human evaluation is important.

The baseline and first contextual threshold target 80% recall on training predictions made by leaving out one event at a time. The high and floor settings target 95% and 100%. They are training targets only. We explored the high setting after seeing recall fall with the first threshold.

| Custom holdout, 291 posts | Hits | False positives | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| Lexical | 22/24 | 140 | 13.6% | 91.7% |
| Context, first threshold | 20/24 | 32 | 38.5% | 83.3% |
| Context, high | 22/24 | 73 | 23.2% | 91.7% |
| Context, floor | 22/24 | 111 | 16.5% | 91.7% |

High recovered a Lilac Fire request but lost a Florence request. Both methods missed the short STEM appeal. On 87 shooting posts, high kept one of two positives and reduced 40 false positives to eight. The 55 other urban posts had zero requests and 29 false positives at high, so recall is undefined. The six external groups (theater, Denver, DC rail, Oklahoma, Joplin and Sandy) had one positive in 70 usable posts. High caught it with 21 false positives. These enriched samples cannot estimate feed precision.

## Separate archive check

[Human TREC assessments](../results/us_validation.json) use SearchAndRescue or GoodsServices. They differ from our narrower intent policy. We removed matching normalized texts from the custom packet and deduplicated remaining posts by ID and text. The ten collections include the Woolsey, Holy and Klamathon fires, Houston explosion and six shootings. They were held out of the custom fit. Some were used in earlier research.

| 14,226 posts | Hits | False positives | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| Lexical | 32/41 | 8,729 | 0.37% | 78.0% |
| Context, first threshold | 31/41 | 946 | 3.17% | 75.6% |
| Context, high | 34/41 | 2,615 | 1.28% | 82.9% |

Only four of 5,059 shooting posts had a positive assessment, all from Saugus. High found two with 264 false positives. Do not interpret the custom holdout gain as readiness for operational use.

## Original 11.1% benchmark

On the [same 3,287 posts](../results/us_requests.json), the previous screen found two of five requests in 18 reviews. Applying the custom floor to those candidates retained both hits in 16 reviews. Precision increased from 11.1% to 12.5% at 40% recall. This is a two-alert difference on a reused test. The first threshold discarded one hit. Replacing the previous queue with the top 18 custom scores found just one request. No default changed.

A [second training pass](../results/us_mined.json) added 194 archive positives and 1,950 negatives from training events, including Barry, Saddleridge and Kincade. Per event, select up to 100 negatives with the largest cue sums and up to 50 remaining negatives by hash. The 2,474-row model at high found 35 of 41 archive requests but produced 6,672 false positives, including 2,205 on shootings. We rejected this variant. This follow-up used the same evaluation sets after seeing the first results. Future evaluation needs independently adjudicated, positive everyday incidents from new collections.

## Reproduce

After the [existing archive build](REPRODUCE.md#reproduce) through evidence_benchmark.py, run the following locally. The first step downloads the pinned CSV if missing. All subsequent steps use local inputs.

```sh
python crisis.py intent_dataset
python crisis.py intent_retrain
python crisis.py intent_validate
python crisis.py intent_mining
python -m unittest -q
```

Outputs are in data/intent_us. Pipe an array of archived strings to `python crisis.py intent_retrain --high-recall` for high margins or `--score` for floor margins. Nonnegative values flag posts for offline review. Empty inputs return null per row. To reproduce the additional conservative filter on an existing batch, use `python crisis.py review_incidents --intent-screen` with the [archived post schema](INCIDENT_EVIDENCE.md#run-locally). The optional intentReview field retains screenedReview candidates that pass the floor. No live account, posting or emergency integration is involved.
