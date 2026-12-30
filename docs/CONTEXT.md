# Contextual ranking and earlier reports

Use **BGE + E5** for offline review. Leave the earlier reports visible. Making their scores part of the ranking reduced the number of correct flags by three at the matched workload. A match warrants inspection, and no score establishes that an incident happened.

## Held-out event comparison

The same archived US-focused [HumAID](https://huggingface.co/datasets/QCRI/HumAID-events) subsets and per-event quotas as the [previous benchmark](FINE_TUNING.md) were used. These events have been examined in prior experiments. Each fold excludes its storm from all training, vocabulary fitting, calibration and threshold selection. The 7,841 test tweets include 460 labeled requests or urgent needs. US references include Puerto Rico. Author locations are unknown.

| Ranking at 404 reviews | Requests found | False alerts | Missed | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Expanded MiniLM plus words | 241 | 163 | 219 | 59.7% | 52.4% |
| BGE plus words | 235 | 169 | 225 | 58.2% | 51.1% |
| E5 plus words | 242 | 162 | 218 | 59.9% | 52.6% |
| BGE and E5 | 246 | 158 | 214 | 60.9% | 53.5% |
| BGE and E5 with evidence | 243 | 161 | 217 | 60.1% | 52.8% |

| Hurricane | Reviews | Requests | Expanded MiniLM found | BGE and E5 found | With evidence |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dorian | 32 | 55 | 10 | 12 | 11 |
| Irma | 39 | 29 | 17 | 15 | 15 |
| Maria | 333 | 376 | 214 | 219 | 217 |

In an additional sensitivity check a single model was trained on the original five training sets only. All three evaluating storms were excluded together. The ensemble found 245 requests, with 60.6% precision and 53.3% recall. The evidence variant found 242. Maria dominates these pooled results. Five extra hits across three events do not establish a reliable gain on future events. Irma lost two hits. Retrospective quotas require the complete batch and do not simulate a live feed.

At the original 116-review quota, the ensemble found 71 requests versus 69 for expanded MiniLM. At independently selected development thresholds, the ensemble found 332 with 375 false alerts (47.0% precision, 72.2% recall), compared with 266 and 196 for expanded MiniLM (57.6%, 57.8%). New models use a higher development recall floor. There is no simultaneous gain at those thresholds. On the separate original five test sets the ensemble found 40 of 102 in 74 reviews, versus 36 for the best prior queue. The evidence variant found 41.

## How it works

* The encoder weights for [BGE small English v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) and [E5 small v2](https://huggingface.co/intfloat/e5-small-v2) are pinned in fetch_context.py. Both run locally. URLs and handles are stripped before tokenization. BGE uses the first token, E5 uses a query prefix and masked pooling. Inputs are truncated to 128 tokens.
* Each frozen encoder feeds a balanced linear SVM with training-centered, normalized embeddings and training-fitted word TF-IDF. The ensemble averages raw margins. Thresholds maximize the lower Wilson precision bound subject to 55% development recall, compared with the earlier 45% constraint. Neither floor is guaranteed on future events.
* The corroboration search uses only strictly earlier posts from the same storm and partition in the past six hours. Matching requires a shared place and need category. Average cosine similarity across encoders must reach 0.76 for a local match or 0.82 for a broad region. Conflicting named towns are rejected when only the region agrees.
* A similarity of at least 0.96, word-set overlap of at least 70% by Jaccard similarity, common URLs or common mentions exclude a potential repeat. The same checks apply among retained candidates. Up to three matches are shown. Simple patterns flag possible updates and offers. Counts of exclusions cover candidates inspected before the cap. These heuristics can miss copies and mistake unrelated incidents for supporting reports.
* A logistic reranker uses the current margin, match and exclusion counts, specificity, wording, recency and earlier model scores. Five-fold out-of-fold development predictions set its threshold. Retrieval never consumes labels. Only 179 of 1,203 posts with related reports had a specific place match. The remainder shared a broader area. No author IDs, independently verified witnesses, agency records or claim-level truth labels are available.
* Select a local storm packet and expand a match to read the earlier post. Pseudonymous archival text can still contain personal information. Keep the ignored data folder local. The dashboard contains no raw archive text. Review decisions remain in memory and never trigger an external action.

## Reproduce

Run the commands in [README](../README.md). Generated metrics live in data/context/results.json and joint.json. Use python crisis.py predict_context with a local JSON array on standard input. Every object needs event, tweet_id (a unique Twitter snowflake ID) and tweet_text. The expanded offline model returns input offsets, threshold margins and candidate links. It has trained on eligible records from the three storms, so use the held-out report for generalization. The script reads locally cached weights only.
