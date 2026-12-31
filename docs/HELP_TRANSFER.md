# Immediate help, BGE and historical reply networks

## Reproduce locally

Install `requirements-study.txt` and run the following commands from the repository root. The first three commands prepare public historical archives and model files. Existing caches are reused. No X account, institution registration, live feed or messaging is involved.

```sh
python3 crisis.py help-benchmark --fetch
python3 crisis.py fetch_context
python3 crisis.py ferguson --fetch
python3 crisis.py help_tune
python3 crisis.py help_transfer
python3 crisis.py help --guarded < posts.json
python3 crisis.py help --tuned < posts.json
```

See the [input schema](IMMEDIATE_HELP.md). An optional `parent_id` identifies the post being replied to. `reply_to` identifies its author. The reply graph requires an earlier parent in the batch and rejects conflicting author IDs. A reply chain counts as one source for corroboration. Cards show parent and subsequent reply row numbers. Later replies never enter the text classifier. The network adds review context and prevents double counting. It does not verify identity or determine priority.

Both flags preserve the original cards. Compare `priorityReview` for the priority queue. Guarded rules downrank generic advice, fundraising, animal assistance and other common distractions while retaining personal danger cues. Tuned mode also considers distress and emergency cue candidates and can promote additional posts. Do not interpret the priority count as the size of the entire review queue. Keep posts, caches, checkpoints and local review files private.

## What the labels mean

* [HumAID](https://crisisnlp.qcri.org/humaid_dataset) supplies human humanitarian labels. We used 484 requests or urgent needs and 968 sampled negatives. The separate immediate-help target uses 296 provisional examples, including ten positives. The two tasks can share texts. The narrow positives in fitting are all from Harvey.
* [TREC-IS](https://www.dcs.gla.ac.uk/~richardm/TREC_IS/2020/data.html) provides human search and rescue tags. They include updates on searches. Its assessments lack author and parent identifiers. The separate full stream check on 10,988 posts found one of 37 search and rescue tags with the hybrid and zero with either rule variant.
* [PHEME](https://figshare.com/articles/dataset/PHEME_dataset_of_rumours_and_non-rumours/4010619) supplies author IDs, replies and human rumor labels for Ferguson. The local reader selects only Ferguson from the multi-event archive. We resolved 21,743 replies between earlier and later posts across 23,403 distinct posts and 10,834 authors. Of 35 hybrid priority flags, 33 had a parent and 12 had a subsequent reply. None was provisionally labeled an immediate request. The graph cannot establish whether independent support improves recall for real requests.

No single archive we verified provided human immediate-help labels together with usable author and reply IDs. Human rumor labels were never used as help labels.

## Training and evaluation

We fine-tuned BGE-small-en-v1.5's final attention and feed-forward block and two classification outputs for four epochs, oversampling narrow positives. The first eleven blocks were frozen. The mean of the two logits was thresholded at the minimum score of the three eligible positive calibration examples from four reserved events (Maria, Florence, STEM and Saugus). This threshold is unstable. The training script saves local weights and configuration in `data/requests`.

The previous eight events were reused for comparison. After seeing the standalone model's aggregate recall decline there, we revised the combination using development errors. The additional events stayed outside fitting and calibration. They cover Ferguson, Gilroy, the San Diego area synagogue shooting, Texas A&M Commerce, the San Francisco pier fire, Tennessee tornadoes, Baltimore and Maryland floods, and the Kincade and Woolsey fires. Some TREC collections appeared in older project studies. Archive event names define US scope. Individual posts may be unrelated.

We removed duplicate IDs and normalized text across pools before scoring. We preserved the complete Ferguson network for structural analysis. The additional sample includes every candidate and TREC search and rescue match among 32,496 eligible posts. Of 231 sampled messages, 15 were uncertain and excluded. Some streams produced no reviewable examples. I assigned provisional labels using redacted, sometimes truncated text after model development and after seeing aggregate proxy results. These are not independent human judgments. Active appeals to locate missing people count as requests. Reports of danger alone stay separate. Unreviewed messages may contain further misses.

| Sample | Method | Found | False flags | Precision | Recall |
| --- | --- | ---: | ---: | ---: | ---: |
| Additional, 216 scored | Original rules | 2/9 | 65 | 3.0% | 22.2% |
| | BGE after screening | 1/9 | 28 | 3.4% | 11.1% |
| | Guarded rules | 2/9 | 49 | 3.9% | 22.2% |
| | Hybrid | 2/9 | 54 | 3.6% | 22.2% |
| Repeat, 284 scored | Original rules | 8/13 | 66 | 10.8% | 61.5% |
| | BGE after screening | 7/13 | 54 | 11.5% | 53.8% |
| | Guarded rules | 8/13 | 32 | 20.0% | 61.5% |
| | Hybrid | 9/13 | 43 | 17.3% | 69.2% |

The strongest precision at the original recall came from the revised rules. Most additional misses involved missing-person searches. Shooting recall remains unknown because there were no labeled requests in those scored samples. See the [per-event results](../results/help_transfer.json). Undefined metrics use -1. These small selected samples cannot establish operational precision or guarantee recall on future events.
