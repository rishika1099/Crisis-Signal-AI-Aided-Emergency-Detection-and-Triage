# Request detection across US events

Two experiments answer different questions. Their precision figures have different denominators.

## Can we remove false alarms from the previous queue?

The [previous filter](US_REQUESTS.md) put 16 of 3,287 posts in the review queue. Two were labeled requests. Among the 14 false positives were three shelter warnings, rescues already underway and past needs. A warning to seek shelter and a request for shelter use similar language but call for different actions. Only five posts in this entire batch had a positive reference label. At this prevalence, even seven false alarms outweigh two hits.

The optional advice screen checks for warning or response phrases and retains posts with explicit active appeals. On this replay it kept both hits, reduced false positives from 14 to seven and raised precision from 12.5% to 22.2% at 40% recall. The three missed requests remain missed. We designed this rule after inspecting errors here. The gain is exploratory. In the separate event benchmark below, applying the rule after classification changed no decisions.

The default review fields remain intact. The launcher adds intentReview and adviceReview to each row so reviewers can inspect disagreements. A message can contain both a warning and an urgent need. No rule verifies the situation.

## Does the classifier generalize to held-out incidents?

Run `python crisis.py benchmark` after [setup](../README.md#start-here). See [counts by event](../results/transfer.json). The command writes model weights and metrics under data/intent_us. The score command returns a margin relative to the learned cutoff.

Both models use frozen BGE and E5 features with logistic regression. The second adds direction, resource, responder and warning cues. Both fit 21,947 earlier archive examples with 276 requests. Five group folds set each cutoff for 40% training recall. Features never use assessment tags, event names as metadata or old supervised predictions. The original training archive subsamples some background categories.

All seven evaluation groups are held out of both fits. We grouped the two March tornado collections, the two Brooklyn collections and the two Houston collections before splitting. We excluded matching IDs and normalized texts. The evaluation covers the Maryland floods, Florence, March tornadoes, shootings in Brooklyn, Dallas and Saugus, and the Houston explosion. Some incidents appeared in earlier project experiments. Only the new fit treats all seven as held out.

| TREC-IS posts | Model | Hits | False alerts | Precision | Recall |
| --- | --- | ---: | ---: | ---: | ---: |
| All 17,667 | Embeddings | 19/66 | 235 | 7.5% | 28.8% |
| All 17,667 | Added cues | 21/66 | 193 | 9.8% | 31.8% |
| 7,488 shooting posts | Embeddings | 1/8 | 52 | 1.9% | 12.5% |
| 7,488 shooting posts | Added cues | 1/8 | 39 | 2.5% | 12.5% |

The extra hits came from Maryland and March. Shooting hits came only from Brooklyn. Houston had no positive labels and produced 17 false alerts with cues. The TREC categories SearchAndRescue and GoodsServices describe broader needs than immediate requests. For instance, a prayer appeal counted as positive in the replay. These labels cannot establish urgency or authenticity.

Separately, 18 newly selected news posts from the [historical CSV](US_REQUESTS.md#labeling) cover incidents including Stockton, Asbury Park, Richmond and a Chicago train derailment. Both models flagged zero. These were AI-reviewed negative examples, including similar headlines. They provide no estimate of recall on new everyday incidents. Independent human labels on more direct pleas remain the main evidence gap.

## Dispatch experiment and stopping rule

The [candidate](../results/dispatch.json) failed the recall check. The previous model remains in place. The 22.2% replay described above uses a smaller, previously inspected sample and a separate ranking policy. It is excluded from this comparison.

| Evaluation | Previous hits | Candidate hits | False alerts before and after |
| --- | ---: | ---: | ---: |
| Seven event groups | 21/66 | 18/66 | 193 to 116 |
| Shooting subset | 1/8 | 1/8 | 39 to 21 |
| Houston explosion | 0/0 | 0/0 | 17 to 7 |
| Separate US-filtered Dorian sample | 0/7 | 0/7 | 4 to 4 |

We found no verified new collection of human annotations for direct shooting requests in US tweets. We used eight existing TREC positives from Brooklyn, Dallas and Saugus in rotation. Each urban group was excluded from its own fit. The other evaluations used all four urban groups including Houston. The old transfer model excluded them all. This comparison changes both training coverage and the input features, so it cannot attribute gains to either alone.

[Hingham dispatch logs](https://alternate.hingham-ma.gov/police/records/2024/09/20240914.pdf) provide staff-coded reasons. We selected 34 dates via firearm-related searches. We used the first usable narrative from phone or 911 records and excluded duplicates. The [reason mapping](../crisissignal/archives/fetch_calls.py) is a research proxy. For example, disturbances count in the incident group and generic 911 entries count in the comparison group. Neither category proves urgency. Of 628 records, 24 mentioned firearm terms. A classifier trained on 445 earlier records detected 93 of 115 incident-group cases with 15 false positives on 183 later records from 2024 onward. Its score was an extra input for the tweet classifier. Four [Minneapolis caller transcripts](https://www.minneapolismn.gov/resident-services/public-safety/police-public-safety/police-reports-and-data-requests/frequently-requested/critical-incidents/june-12-2024-critical-incident/) from one event all scored positive. They have no request labels and contribute no accuracy counts.

The tweet model matched the old detection count on separate calibration events. We required fewer false positives, at least one hit and no lost hits on each of the shooting, overall and Dorian checks. The Dorian posts were filtered using US place terms, excluding prior HumAID IDs and normalized text. This is a separate assessment sample of a storm used earlier in the project. We have no untouched positive shooting benchmark. Do not tune the threshold on these results.

After running the benchmark, install Poppler for pdftotext and run the following from the repository root. Only the first command downloads historical files.

```sh
python crisis.py fetch_calls --logs
python crisis.py dispatch
python crisis.py intent_dataset --blank data/intent_us/blind.csv
```

The final command creates a private 173-row sample from urban collections outside the existing annotation manifest. It mixes request cues, weaker cues and background. It is for label development. It may overlap research splits. Keep all text local. Have independent reviewers fill separate copies using the [label guide](US_REQUESTS.md#labeling) without seeing model scores. Compare the two files with `python crisis.py intent_dataset --compare first.csv second.csv consensus.csv`. Disagreements receive X and need adjudication. This checks file consistency only. It cannot establish who reviewed a file. No new human judgments have been collected. Reserve fresh events before using new labels in another fit.
