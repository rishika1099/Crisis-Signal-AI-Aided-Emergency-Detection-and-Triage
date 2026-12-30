# Fine-tuning MiniLM for urgent requests

The strongest matched-workload result came from additional data with a frozen encoder. No candidate beat the previous model on both metrics at its own development threshold. Keep the existing queue default for the original archive. The findings are exploratory and do not establish suitability for dispatch.

## Data

The pinned [HumAID event collection](https://huggingface.co/datasets/QCRI/HumAID-events) contains English tweets labeled for humanitarian topics. Positive means requests or urgent needs. These are historical disaster posts, with no validation for everyday emergencies. The added collections were filtered using a US place and territory lexicon plus exclusions for other affected countries. Exact IDs and normalized text were deduplicated. US references do not verify location. The filter may omit genuine reports and include mislocated posts.

| Additional event | Retained | Requests |
| --- | ---: | ---: |
| Matthew | 16 | 0 |
| Dorian | 1,899 | 55 |
| Irma | 2,077 | 29 |
| Maria | 3,865 | 376 |

Matthew was used only as supplementary data. Each other new storm was independently excluded from training, development and threshold selection when scored. For a separate original-test comparison, the expanded model used all four additional events. Additional event train and test partitions were pooled for learning when the event was eligible for training. Additional development rows stayed in development. This custom event split is separate from the official HumAID benchmark. The five original test sets never enter training. The expanded training pool contains 24,831 tweets including 773 positives, with 3,372 development examples.

## Results on 7,841 tweets from unseen storms

For each storm we matched the number of reviews triggered by the old model's threshold. This retrospective ranking uses 32 slots for Dorian, 39 for Irma and 333 for Maria. The comparison is pooled across folds. This secondary analysis was added after inspecting the quota and threshold results. It requires a full batch.

| Model | Found | False alerts | Missed | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous frozen MiniLM + words | 236 | 168 | 224 | 58.4% | 51.3% |
| Expanded frozen MiniLM + words | 241 | 163 | 219 | 59.7% | 52.4% |
| Fine-tuned MiniLM | 228 | 176 | 232 | 56.4% | 49.6% |
| Fine-tuned + words and cues | 237 | 167 | 223 | 58.7% | 51.5% |

Maria supplied 376 of 460 requests. Matched-workload true positives for Dorian, Irma and Maria respectively were 10, 15, 211 for the previous model, 10, 17, 214 for the expanded frozen model, 11, 14, 203 for fine-tuning alone and 13, 16, 208 for the combined model. The small pooled gains are sensitive to event mix. These are point estimates across three events, without evidence of statistical significance.

| Review policy | Previous | Expanded frozen | Fine-tuned | Combined |
| --- | ---: | ---: | ---: | ---: |
| Development thresholds, precision / recall | 58.4% / 51.3% | 57.6% / 57.8% | 41.6% / 68.3% | 55.3% / 62.0% |
| Original 1.47% quota, precision / recall | 56.9% / 14.3% | 59.5% / 15.0% | 52.6% / 13.3% | 57.8% / 14.6% |

On the original 5,028 test posts at exactly 74 reviews the previous model found 36 requests (48.6% precision, 35.3% recall). Expanded frozen found 34, fine-tuned found 29, and combined found 30. New-storm scores cannot be directly compared to 48.6% because event mix and prevalence differ.

## Reproduction and model details

Follow the [README](../README.md). The last of six MiniLM transformer blocks and a layer-normalized binary head were updated with AdamW for three epochs. Earlier hidden states were cached locally in half precision. Training uses normalized text, up to 64 tokens, five randomly sampled negatives per positive each epoch, batch size 64, seed 42, learning rates 0.00005 and 0.0008 respectively. The development search chooses an epoch and threshold by a precision lower bound subject to at least 45% development recall. This does not guarantee test recall. The combined model uses a regularized logistic classifier over transformer scores, TF-IDF SVM scores and nine phrasing cues. Its cutoff uses five-fold out-of-fold development predictions. Development data also informed epoch selection. The frozen comparisons use the prior 128-token hybrid procedure. Comparisons measure pipelines, not isolated causal effects.

Local checkpoints and evaluation artifacts live under data/us/tuning. No tweet content is exported into the benchmark panel. The offline scoring command loads the expanded checkpoint. Use the event-specific held-out report for generalization claims.
