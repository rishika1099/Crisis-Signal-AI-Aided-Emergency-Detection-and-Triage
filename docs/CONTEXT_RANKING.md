# Request ranking for service interruptions and urgent response

The earlier three-event batch improved at equal workload. The four new events showed no gain at equal workload. A follow-up relevance filter removed one false alert on the new events. The existing default remains in place. No system here verifies emergencies or sends alerts.

## Benchmark

The previous ranker and the new context ranker each take the same number of highest-ranked posts within each batch. The workload comes from the previous individual classifier's flags, without test labels. The optional relevance filter can leave slots empty.

| Batch and method | Reviews | Found | False alerts | Missed | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development, previous | 150 | 57 | 93 | 74 | 38.0% | 43.5% |
| Development, context | 150 | 62 | 88 | 69 | 41.3% | 47.3% |
| Development, context plus relevance | 149 | 62 | 87 | 69 | 41.6% | 47.3% |
| New events, previous | 105 | 15 | 90 | 9 | 14.3% | 62.5% |
| New events, context | 105 | 15 | 90 | 9 | 14.3% | 62.5% |
| New events, context plus relevance | 104 | 15 | 89 | 9 | 14.4% | 62.5% |
| Shootings and explosions, all three methods | 84 | 1 | 83 | 6 | 1.2% | 14.3% |

The new batch contains 5,789 deduplicated tweets from the Klamathon and Holy fires, a US tornado outbreak in late 2018 and the 2014 California earthquake. All 24 labeled requests were from the two fires. The earlier California wildfire training archive covers November and December 2018. The new fires were in July and August. We chose events after checking text and annotation availability. No event in the new batch was used in fitting. Pretraining exposure is unknown.

The earlier 6,041-post batch is now development data. We used its errors to design outage cues and choose their weight. The context queue gained eight requests and lost three. With each event processed independently, the Tennessee derecho went from eight to 14 hits and the Lilac Fire went from 46 to 45. The Pittsburgh shooting had no labeled requests. A pooled queue reallocates review slots across events, so per-event runs need not sum to the pooled results.

## Shooting and everyday emergency coverage

We refit both ranking stages excluding all six shooting and explosion evaluation collections together. These events were previously analyzed, so this is a diagnostic. The single detected positive out of seven does not establish reliable performance. The earlier analysis describes the [mixed meanings of the labels](REQUEST_ERRORS.md). The unused Parkland collection lacks text and positive request labels.

An additional 5,209 deduplicated posts from the Brooklyn shooting and Houston explosion cover incidents seen previously. There were no labeled requests. The fixed queue produced 94 false alerts and the relevance filter left 93. Recall is undefined on these posts. Similar limitations apply to transit and routine medical emergencies, which still lack adequate independent validation here.

## Method and reproduction

We retained the previous classifier, added features for explicit responder calls, offers, restoration questions and unresolved service needs, and retrained a logistic ranker on eleven earlier collections. Leave-one-event-out development predictions selected the language model variant without auxiliary tag scores. An auxiliary relevance classifier learned the Irrelevant tag using only the original 19 training collections. Evaluation uses only text and frozen model scores. Tweet tags are used for supervision and evaluation.

The first retraining attempt found 55 requests at 150 reviews. We tested a mix of prior and new scores on development data, then froze a 75% prior and 25% new blend with bounded boosts for outages and responder calls. No labels are used to choose the batch size. After seeing the tie on new events we explored two additional filters. Each minimum was set to retain all context queue hits on development data. The score filter found only 11 of 24 requests on new events and was rejected. The relevance filter preserved 15 of 24 but has no further untouched validation. A one-post difference is weak evidence.

Follow [the build instructions](REPRODUCE.md#reproduce). Run the CLI on a JSON array of offline texts with one of the following options.

* `python crisis.py predict_incident --rank-batch` retains the previous ranking.
* `python crisis.py predict_incident --context-rank` applies the experimental fixed-budget ranking.
* `python crisis.py predict_incident --screen-irrelevant` applies the experimental ranking and skips low relevance posts without backfilling.

The per-post requestReview and incidentReview fields remain unchanged. Use batchReview for queue membership. If the initial review budget is zero, the batch produces no flags. The [aggregate results](../results/context_eval.json) use before, after, screened and relevant for the previous ranker, context ranker, rejected score cutoff and optional relevance filter respectively.
