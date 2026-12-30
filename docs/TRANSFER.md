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
