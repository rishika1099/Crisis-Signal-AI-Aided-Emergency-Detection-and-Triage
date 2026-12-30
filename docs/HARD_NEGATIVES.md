# Hard-negative mining for urgent request detection

## Baseline error analysis

At the previous 404-review budget across 7,841 US-focused tweets, 158 frozen BGE + E5 flags had a different HumAID label. Of those, 64 were rescue, volunteering or donation efforts, 48 were sympathy or support, 21 were other relevant information, nine were caution and advice, eight were non-humanitarian, four were displacement or evacuation, three were infrastructure damage and one was injury or death. The first two groups account for 70.9% of false alerts. Maria alone contributed 56 of the 64 rescue and donation errors and 36 of the 48 sympathy errors.

These counts describe a mismatch with one annotated label. A message can mix several intents. The counts do not establish that a post is deceptive, unimportant or safe to ignore.

## Training

* For each outer fold, mine only its training partition. A four-fold logistic classifier on centered BGE and E5 features scores each training tweet out of fold. Retain the highest-scoring labeled negatives, four per positive in the candidate pool. No test mistakes are copied into training.
* Train the final transformer block of BGE and E5 separately for four epochs. The first eleven blocks are frozen and cached at 64 tokens. BGE uses the first token and E5 averages unpadded tokens. AdamW uses learning rates of 0.00006 for the transformer and 0.001 for the head. Auxiliary intent supervision adds a four-way loss for request, rescue or donation, sympathy and other, weighted 0.6 alongside binary loss.
* Per epoch, each positive has one mined negative and two randomly sampled negatives from outside the pool. The control has three uniformly sampled negatives per positive. Both use identical model architecture, seed, positive samples, training duration and loss. The pair averages the two fine-tuned scores. The mixes add the original frozen pair margin and fixed wording cues using development-trained logistic regression. The mined and random mixes have the same inputs except for the replacement of the tuned scores.
* Development thresholds maximize the lower Wilson precision bound with at least 55% development recall. The mixes use five-fold out-of-fold development predictions. All cutoffs are fixed before evaluation. Development recall is not a guarantee for new events.
* Dorian, Irma and Maria are held out one at a time. A second check excludes all three together. Neither training, mining nor calibration uses the evaluating storm within a fold. These events have been inspected before and baseline error categories informed the design, so this is an exploratory rerun. No additional never-examined event is claimed. The benchmark concerns requests in US-focused historical hurricane collections. Individual author location is unverified.

## Using the results

Follow the [reproduction commands](../README.md). Model files, training pools, aggregate results and per-record scores are stored under data/context/hard. Review packets stay local. The offline dashboard compares model rankings and lets reviewers inspect individual errors. The quick example text box continues to use the portable baseline. Nothing is transmitted to X, government agencies or emergency services.

## Held-out results

The same 7,841 records contain 460 positive labels. Matching the previous workload means ranking the top 32 Dorian posts, 39 Irma posts and 333 Maria posts. The table uses the same posts under two different review policies.

| Model | Precision at 404 | Recall at 404 | Found at 404 | Precision at own cutoff | Recall at own cutoff | Found at own cutoff | False alerts at own cutoff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen pair | 60.9% | 53.5% | 246 | 47.0% | 72.2% | 332 | 375 |
| Random pair | 60.1% | 52.8% | 243 | 48.7% | 76.1% | 350 | 368 |
| Mined BGE | 58.2% | 51.1% | 235 | 47.4% | 74.1% | 341 | 378 |
| Mined E5 | 61.6% | 54.1% | 249 | 55.4% | 68.9% | 317 | 255 |
| Mined pair | 60.9% | 53.5% | 246 | 54.3% | 72.4% | 333 | 280 |
| Random mix | 63.1% | 55.4% | 255 | 54.2% | 70.9% | 326 | 275 |
| Mined mix | 63.1% | 55.4% | 255 | 58.5% | 66.1% | 304 | 216 |

At the matched workload, the mined mix found 14, 20 and 221 requests respectively, versus 12, 15 and 219 for the frozen pair. It gained 35 requests and lost 26. The improvement cannot be credited to mining alone because the random mix tied it. The mined mix cut rescue or donation false alerts from 64 to 54, while sympathy errors rose from 48 to 51. At the smaller 116-review quota it found 75 versus 71 previously. On the separate original five-event 74-review queue it found only 37 versus 40. That queue retains its frozen default.

At development-selected thresholds the mined pair gained 25 previously missed requests and lost 24 previous hits. It removed 95 net false alerts, including a net drop of 42 in rescue or donation and 26 in other relevant information. The apparent near-equality of recall masks substantial turnover. If all three storms are excluded from a single training run together, the mined mix found 250 versus 245 at matched workload, but the mined pair's threshold recall fell to 67.4% from 73.7%. No general recall guarantee follows. Maria accounts for 376 of 460 positives.

As a retrospective ranking check, reaching the frozen threshold hit count separately on each storm (6, 20, 306) took 684 reviews for the frozen ranking, 614 for the mined pair and 623 for the mined mix. This diagnostic uses test labels to locate the last required hit and cannot define a prospective cutoff.

For manual review use the mined mix for matched storm packets. If using preselected thresholds, the mined pair preserved pooled recall relative to the frozen pair in the rotating folds. Do not automate response or interpret these flags as verified emergencies. The offline command returns both the mix and pair margins, along with review flags. See data/context/hard/benchmark.json for event-level metrics and error counts.
