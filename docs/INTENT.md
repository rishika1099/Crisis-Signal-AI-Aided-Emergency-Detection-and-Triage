# Who needs help and who is offering it?

The intent blend found three more requests at 404 reviews. All of the net improvement came from Hurricane Maria. Use this as an offline ranking experiment only. The labels measure requests or urgent needs, without confirming authenticity or whether a response is warranted.

## Event benchmark

Each of the three US-focused HumAID hurricane collections was excluded in turn from training, mining and development. These 7,841 tweets include 460 labeled requests. The events have appeared in earlier experiments, so these are repeated holdouts. Event selection does not establish that every author was physically in the US.

| Review policy | Model | Reviews | Requests found | False alerts | Precision | Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Matched workload | Mined mix | 404 | 255 | 149 | 63.1% | 55.4% |
| Matched workload | Intent model | 404 | 253 | 151 | 62.6% | 55.0% |
| Matched workload | Intent blend | 404 | 258 | 146 | 63.9% | 56.1% |
| Development cutoff | Mined mix | 520 | 304 | 216 | 58.5% | 66.1% |
| Development cutoff | Intent blend | 549 | 312 | 237 | 56.8% | 67.8% |

| Held-out event | Reviews | Previous hits | Blend hits | Intent weight |
| --- | ---: | ---: | ---: | ---: |
| Dorian | 32 | 14 | 14 | 0% |
| Irma | 39 | 20 | 20 | 0% |
| Maria | 333 | 221 | 224 | 25% |

The blend added six requests and lost three, leaving 202 missed. Sympathy false alerts fell from 51 to 49 and other relevant information from 20 to 18. Infrastructure rose from six to seven. Rescue, volunteering and donations still accounted for 54 false alerts. The smaller 116-review queue tied at 75 hits. Holding out all three storms together yielded 251 hits versus 250 at 404 reviews. These differences are too small and concentrated to establish reliable gains across new emergencies.

## Training and checks

The classifier distinguishes an appeal for oneself or another person, an offer to provide assistance, and discussion such as reporting on aid already delivered. HumAID combines several activities under rescue and donation labels. Treating every such tweet as an offer would mislabel news and commentary.

The expanded training set uses 773 human-labeled request examples, 284 inferred offers and 14,811 inferred discussion examples. Rules look for willingness to provide a resource and non-appeal language, skipping ambiguous cases. Counts vary by fold. Another 312 fictional examples contrast the three intents on matched topics. No fictional tweets enter the event benchmark.

A class-balanced linear SVM uses BGE and E5 embeddings, TF-IDF, directional language cues and similarity to the contrast examples. The review model adds intent scores and direction features to the previous hard-negative system. Offers and discussion remain eligible for review. Out-of-fold development predictions select a blend weight in increments of 25% by average precision, favoring the old model on ties. The cutoff retains at least the previous development true positive count. This constraint cannot guarantee recall on future events.

### Three-class diagnostic

A model-blind assistant review of shortened, normalized text sampled 24 tweets per event, targeting offer language, labeled requests and related terms. Two ambiguous examples were excluded. This is a targeted development check with no independent human validation of offer and discussion labels. It cannot estimate population accuracy.

| Assigned intent | Predicted request | Predicted offer | Predicted discussion |
| --- | ---: | ---: | ---: |
| Request | 12 | 0 | 5 |
| Offer | 2 | 6 | 2 |
| Discussion | 4 | 4 | 35 |

The classifier matched 53 of 70 assignments (75.7%, macro F1 0.703). Five requests were mistaken for discussion, a reason to avoid automatically suppressing that class. On a separate fictional development check it matched 22 of 30 examples, including seven of ten offers.

## Reproduction

Follow the [README](../README.md) build order. See `data/context/intent_direction/report.json` and `blend.json` for the direct and blended results. Load a packet from `data/context/review` in the dashboard. The change filters for the intent models compare against the mined mix.

For local contextual inference after training, run the following command.

```sh
printf '%s' '["We need a ride to the shelter", "I can drive two people to the shelter", "The shelter posted a transport update"]' | python3 crisis.py predict_intent
```

The CLI returns an intent plus direct and blended margins and review flags. Flags use development cutoffs. To reproduce a fixed workload, rank by blendMargin within each event and take the specified number of reviews. Margins are scores, not calibrated probabilities. The browser uses saved contextual scores for recognized archives and a lightweight lexical model for typed intent predictions.
