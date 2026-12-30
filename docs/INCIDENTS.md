# Emergency requests across US incidents

The detector ranks posts for offline review. It cannot confirm danger, verify a location or decide whether to dispatch responders. The largest remaining gap is help requests during shootings and explosions.

## Evidence

We used [Glasgow's human TREC-IS assessments](https://www.dcs.gla.ac.uk/~richardm/TREC_IS/2020/data.html) and the [information type definitions](https://www.dcs.gla.ac.uk/~richardm/TREC_IS/2020/ISCRAM_2020_TREC_IS.pdf). This is local research. Do not submit runs using the 2021 analysis labels to the track leaderboard. The repository contains aggregate metrics only. Review the source terms before downloading or sharing research data.

We selected US events by collection, without verifying the location of individual authors. The training set spans 19 collections covering a hurricane, flooding, a dam failure, a fire, tornadoes, shootings and public health emergencies. After filtering, the training labels were as follows.

| Class | Human categories | Tweets |
| --- | --- | ---: |
| Request | SearchAndRescue or GoodsServices | 62 |
| Offer or available service | ServiceAvailable | 669 |
| Discussion | Discussion | 1,911 |
| Other | Remaining categories, deterministic one in six sample | 3,016 |

For overlapping tags we used the first matching row. Available services include reports of someone else's service. Information requests alone are outside the request target. The model learned from these annotations on top of the existing HumAID system, which also used weak labels and fictional contrasts. A separate classifier detects EmergingThreats or NewSubEvent, including reports that make no request.

## Evaluation

We removed duplicate post IDs and normalized token sequences across the retained archives and the earlier HumAID corpus. Normalization discards links, handles, numbers and leading RT. This can collapse distinct messages. We kept all remaining categories in evaluation. No posts from test events entered fitting, mining or cutoff selection. We inspected aggregate label availability when choosing events. Event holdout does not guarantee that pretrained encoders have never encountered a post.

The new class-balanced linear SVM uses local BGE and E5 vectors, TF-IDF, direction features and previous model scores. The review model combines its margins with the previous intent blend. Five grouped training folds generate predictions for calibration. Candidate weights minimize reviews at the previous training recall, breaking ties by average precision. The stack uses the same folds at both stages, so development scores are tuning diagnostics. The request threshold and the intent class are separate decisions.

The initial average-precision selection gave zero weight to the new classifier. We revised selection after inspecting that result on the first eight events, then froze the model before scoring three additional events. The three-event check is the stronger evidence of transfer.

| Evaluation at model cutoffs | Reviews | Found | Missed | False alerts | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eight events, previous | 290 | 26 | 91 | 264 | 9.0% | 22.2% |
| Eight events, retrained | 285 | 30 | 87 | 255 | 10.5% | 25.6% |
| Three additional events, previous | 150 | 42 | 89 | 108 | 28.0% | 32.1% |
| Three additional events, retrained | 150 | 44 | 87 | 106 | 29.3% | 33.6% |

The first eight events contain 14,253 tweets with 117 requests. At 290 reviews with the previous per-event quotas, the revised ranking found 31 versus 26. The five shooting and explosion collections contributed seven requests. Both models missed all seven at their cutoffs. The extra check covers 6,041 tweets with 131 requests. With the same per-event quotas, both found 42. The two extra hits at the learned cutoffs reflect a change in where reviews were allocated.

| Held-out event | Requests | Previous hits | New hits | New false alerts |
| --- | ---: | ---: | ---: | ---: |
| Brooklyn block party shooting | 3 | 0 | 0 | 0 |
| El Paso Walmart shooting | 0 | 0 | 0 | 2 |
| Houston explosion | 0 | 0 | 0 | 4 |
| Durham gas explosion | 0 | 0 | 0 | 26 |
| Saugus High School shooting | 4 | 0 | 0 | 35 |
| Easter tornado outbreak | 6 | 0 | 0 | 29 |
| Thomas Fire | 76 | 18 | 22 | 90 |
| Kincade Fire | 28 | 8 | 8 | 69 |
| Additional Tennessee derecho | 54 | 3 | 4 | 38 |
| Additional Lilac Fire | 77 | 39 | 40 | 51 |
| Additional Pittsburgh synagogue shooting | 0 | 0 | 0 | 17 |

Zero positives means recall is undefined. These experiments have different labels and prevalence from the earlier hurricane benchmark. Small gains in a few events do not establish dependable recall.

## Intent and incident reports

On 741 posts bearing one of the three intent labels, forced three-way accuracy rose from 285/741 (38.5%) to 497/741 (67.1%). Macro F1 rose from 0.392 to 0.628. Correct service classifications rose from 68 to 297 of 453. Correct request classifications fell from 53 to 52 of 117. The offline CLI also allows Other. The three-way diagnostic excludes Other and does not measure accuracy on the whole archive.

The independent incident report classifier used the same event split and an F1 cutoff from grouped training predictions. It found 736 of 1,484 reports at 18.0% precision and 49.6% recall. Across shootings and explosions it found 334 of 785 at 25.9% precision and 42.5% recall. Houston alone contributed 257 of those hits. The labels describe posts about developments, without independent verification of incidents.

We also scored 1,827 deduplicated [CrisisBench](https://huggingface.co/datasets/timhigins/crisisbench) posts from [CrisisLex](https://crisislex.org/data-collections.html) events. The request model flagged 0/309 for a New York commuter train derailment, 0/528 for the LAX shooting, 3/421 for the Boston Marathon bombings and 4/569 for the West Texas explosion. They lack compatible request labels. These counts measure flag volume only. Subway-specific performance remains unknown.

See [main results](../results/benchmark.json), [confirmation](../results/confirmation.json) and [incident reports](../results/reports.json). Arrays of two model results list the previous system first. The matched policy preserves each event's previous number of flags. The rate policy allocates 404/7841 of each event to review. The threshold policy uses each model's own cutoff.
