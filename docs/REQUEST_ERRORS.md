# Request ranking and missed requests

The batch ranker found 57 of 131 labeled requests in the same 150 reviews as the previous model, which found 44. Most of that evidence comes from a wildfire and a windstorm. On shootings and explosions the ranker still missed six of seven labels. This is offline research only.

## Error analysis

We replayed the previous model on the same deduplicated TREC-IS rows and checked all eleven event confusion matrices against the archived results. The analysis retains the original labels. Human tags overlap, so category counts can add to more than the total.

* Of the 106 false positives in the earlier three-event check, 54 had the Irrelevant tag, 21 ServiceAvailable and 13 Volunteer. Of 87 misses, 74 had GoodsServices and 15 SearchAndRescue. Thirty missed posts included the word power.
* Across six shooting and explosion collections, 69 of 84 false alerts carried Irrelevant. Forty used the word need and 33 used help. The model confused generic appeals and commentary with actionable requests.
* A review of the seven missed shooting labels found one report requesting ambulances, two transit timing questions, two safety warnings, one casualty news report and one account of someone reaching safety. This is a qualitative reading of the texts. Keeping all seven avoids changing the target after seeing the errors. The labels cannot measure verified dispatch need.
* Matching CrisisBench IDs to TREC-IS added a label check on 489 previously scored posts about the LAX shooting, Boston bombings and West Texas explosion. Neither system found any true positives because the matched subset has no labeled requests. Both flagged two posts at their standalone cutoffs. The NYC commuter rail collection lacks comparable labels. Subway and ordinary day-to-day emergency performance remains unknown.

## Fixed review budgets

Each row is a separate offline batch. Take the count of the previous model's nonnegative margins, then select that many top scores from the new ranking. Budget selection never reads test labels. The budget is shared across events within each row. The shooting and explosion row overlaps the first two batches.

| Batch | Posts | Reviews | Found before and after | False alerts before and after | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Eight development events, nested event holdout | 14,253 | 285 | 30 to 52 | 255 to 233 | 10.5% to 18.2% | 25.6% to 44.4% |
| Previous three-event check | 6,041 | 150 | 44 to 57 | 106 to 93 | 29.3% to 38.0% | 33.6% to 43.5% |
| Three newly scored events | 4,971 | 67 | 8 to 16 | 59 to 51 | 11.9% to 23.9% | 34.8% to 69.6% |
| Six shootings and explosions | 7,662 | 84 | 0 to 1 | 84 to 83 | 0% to 1.2% | 0% to 14.3% |

The previous three-event batch gained 15 requests and lost two. The new batch gained eight and lost none. It includes the Saddleridge Fire, the Alabama tornado collection and Tropical Storm Cristobal. Of 23 positives, 20 were in the fire and three in the tornado collection. With separate per-event quotas the new model found 15 fire requests and zero tornado requests. With separate quotas on the earlier three events it found 54 requests versus 44. An event with zero previous flags receives no slots if processed alone. That occurred for Brooklyn, so the pooled public incident gain does not carry over to separate event budgets.

## Model and limits

The earlier TREC-IS model remains frozen. The new logistic regression uses its four intent margins, the previous request margin, BGE and E5 embeddings and text cues for responders, entrapment, specific resources, service interruptions, offers, commentary and questions. Tags, post IDs and event names are excluded from model features. The first eight evaluation events became development data. Within those events, leave-one-event-out predictions select the embedding scale and blend requiring the fewest reviews at the previous training hit count. An outer event loop refits the entire ranking stage for the diagnostic predictions. The final fit uses all eight events, with no training or cutoff selection on either three-event batch.

The earlier check informed error analysis. The new events were selected from the available archive before computing model predictions. They are new to this benchmark, but we inspected their label availability. The decision to retain only the batch ranking followed comparison of both policies. Further independent evaluation is needed. The standalone candidate cutoff found only 31 of 131 on the previous check (43 reviews). We rejected it because it lost recall. The CLI preserves the previous per-post decisions.

Run the [README build steps](REPRODUCE.md#reproduce), then pass an array of historical texts to `python crisis.py predict_incident --rank-batch`. Lower batchRank means earlier review. batchReview selects the fixed queue, requestReview preserves the earlier individual flag, and incidentReview is a separate report classifier. Scores do not establish that a person needs emergency services. See the [aggregate error report](../results/errors.json) for per-event counts. Each event's matched field uses its own quota, while group fields use the pooled quota.
