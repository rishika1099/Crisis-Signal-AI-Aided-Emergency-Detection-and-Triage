# CrisisSignal archive lab

The project combines the original course proposal for disaster classification and two-way notification with immediate request detection and social network analysis. It runs entirely on historical batches. A preview is local, temporary and never contacts a responder or requester.

## Run

Install `requirements-study.txt`. For first use, follow [archive and BGE preparation](HELP_TRANSFER.md#reproduce-locally) through `help_tune`. The preparation downloads public historical data and model files. All commands below run from cached inputs without X access.

```sh
python3 crisis.py course
python3 crisis.py combined_eval
python3 crisis.py combined
```

Open `data/requests/combined.html`. Switch between archives and select a version to move its flags to the top. The metrics cover scored rows only. All review cards include uncertain posts, secondary reviews and the union of version flags. Select a city or card, inspect earlier context and later replies, then choose **Approve local simulation** to preview a response desk message and a requester update. Reset clears the preview. No page data persists on reload.

For a private US archive run `python3 crisis.py combined --input posts.json`. Follow the [input schema](IMMEDIATE_HELP.md#local-replay) and supply the original post ID as `parent_id` on replies. Run `combined` again without arguments to restore the benchmark dashboard. Keep the entire data folder private, including replay files, which contain original messages and metadata. The standalone page uses row references, city centers and derived fields. It omits message text and account IDs. See [GeoNames](https://www.geonames.org/) for geographic data.

## Matched comparison

All versions start with the same text candidate screen for appeals, danger cues and rescue terms. Unscreened reviewed requests count as misses. For training, each neural model uses the same 1,452 human HumAID classifications and 296 narrower provisional examples, with separate output heads. There are only ten narrow training positives, all from Harvey. Thresholds are set independently to retain the three eligible narrow positives in four calibration events. This is a fragile operating point.

1. V1 uses NLTK TweetTokenizer and an eight-epoch GRU with 64 hidden units. The course slides identify an RNN and NLTK but omit architecture and training details. This reconstruction cannot reproduce the slide's reported accuracy.
2. V2 uses the existing [fine-tuned BGE](HELP_TRANSFER.md) final transformer block and two output heads. The previous rule hybrid is a different policy. Revised rules are shown separately as a control.
3. V3 starts with V2. A weak reply to earlier discussion, advice, an offer or a resolved post can move to secondary review. Personal danger and explicit urgency cues protect priority. Prior distinct source support can promote a distress card. An isolated request remains visible. No centrality, later reply or event label enters the priority decision.

The directed graph connects authors to mentioned accounts and reply recipients. Missing authors get separate post nodes. Numeric IDs and handles cannot be matched without a mapping. Louvain communities, cross-community links, PageRank and reply depth describe the whole replay. They measure interaction structure, with no implication of trustworthiness. The evidence graph collapses repeated authors, URLs, near copies and reply chains. Independent support needs compatible hazards, separate known authors and a shared scoped site or subject. The dashboard distinguishes retrospective evidence from the decision at arrival.

Role, urgency, emotional tone, emergency type and desk assignment are text heuristics. City lookup uses a US gazetteer. Inferred locations can be wrong. Incident candidates share type, location and a fixed one-hour window plus a site, landmark or token overlap of at least 0.6. Every message remains separately inspectable. Desk suggestions are service categories. There is no agency lookup or real dispatch. The map, grouping, cues and routing have no independent ground truth here.

## Benchmark

The [numeric results](../results/combined.json) cover 66,227 historical posts across four replay pools. Repeated post IDs and normalized text are excluded across scoring pools. The Ferguson replay retains its full reply topology. The evaluator supplies only text, post IDs and available author and reply metadata to the models.

The new pool contains 15,198 posts from ten TREC-IS collections held out of training and calibration and separate from both prior immediate-help packets. It covers a California earthquake, Hurricane Barry, Edenville dam failure, Holy and Klamathon fires, Tennessee derecho, April tornadoes and three daily collections of one multistate outbreak. Ten collections do not imply ten independent incidents. Older project studies used some of these archives. The new packet includes every screened post and every SearchAndRescue tag. The indexed [119 labels](../annotations/combined_us.csv) are provisional assistant assessments of redacted, sometimes truncated text before model scoring. Five uncertain messages were excluded. Two active missing-person or welfare searches qualified. All three model versions caught the April appeal and missed the Edenville inquiry. The revised rules caught the Edenville inquiry and missed the April appeal. The earthquake had no reviewed candidates.

| New pool, 114 scored | Found | False flags | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V1 | 1/2 | 76 | 1.3% | 50% | 2.5% |
| V2 | 1/2 | 23 | 4.2% | 50% | 7.7% |
| V3 | 1/2 | 23 | 4.2% | 50% | 7.7% |
| Revised rules | 1/2 | 59 | 1.7% | 50% | 3.2% |

| Separate prior samples | V1 hits / false flags | V2 hits / false flags | V3 hits / false flags |
| --- | ---: | ---: | ---: |
| Previous eight events, 13 positives | 9 / 92 | 7 / 54 | 7 / 54 |
| Additional TREC events, 9 positives | 2 / 42 | 1 / 22 | 1 / 22 |
| Ferguson, zero positives | 0 / 85 | 0 / 6 | 0 / 2 |

Only Ferguson supplies author and reply IDs. Its 10,834 authors and 21,743 resolved replies yielded 102 interaction communities and a maximum reply depth of 47. All four priority changes were deferrals. No archive could exercise promotion via distinct source groups with scoped identifiers. The Ferguson sample has no positives, so the effect on request recall is unknown. Shooting-specific recall also remains unmeasured. The other pools have mention links and limited context only.

The separate full-stream human SearchAndRescue proxy measures a broader category. On the new pool V1 matched two tags and V2 and V3 matched none. The narrow labels need independent human validation. These selected samples cannot estimate live precision.

`first_hit_ms` measures the gap from the first labeled request to the first detected labeled request per matched collection. All three versions caught the first labeled request in their one matched new collection. Unmatched collections have no delay estimate. This is not incident onset latency. Verified incident IDs and onset times are unavailable, so the study reports false message flags and avoids claiming a false alert rate per real incident.
