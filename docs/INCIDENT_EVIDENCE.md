# Incident evidence and request screening

The experimental screen removed two false alerts in three new US collections while retaining the two requests the earlier queue detected. Three requests still went undetected. Grouping messages supplied context for review. Boosting scores for repeated reports did not improve development results, so the selected ranking gives that signal zero weight.

## Offline replay

| Batch | Prior precision | Screened precision | Prior and screened hits | Prior and screened recall | False alerts before and after |
| --- | ---: | ---: | ---: | ---: | --- |
| Three new collections, 3,287 posts | 10.0% | 11.1% | 2 of 5 | 40.0% | 18 to 16 |
| Four previously scored events, 5,789 posts | 14.3% | 15.5% | 15 of 24 | 62.5% | 90 to 82 |
| Six shooting and explosion collections, 7,662 posts | 1.19% | 1.20% | 1 of 7 | 14.3% | 83 to 82 |

Prior means the previous context queue before optional screening. The new events comprise the April 20 to 25, 2020 tornado outbreak (3,010 posts), Colorado wildfires in 2012 (114) and Colorado floods in 2013 (163). The tornado outbreak is separate from the earlier Easter event. The Colorado subsets join [CrisisBench](https://huggingface.co/datasets/timhigins/crisisbench) to [TREC-IS](https://www.dcs.gla.ac.uk/~richardm/TREC_IS/2020/data.html) by exact tweet ID. We excluded previously used IDs and normalized texts. We checked label availability before selection. Only the tornado collection had positive labels. The screen was explored after observing the initial ranking tie. This is an exploratory result, with no claim of reliable future recall.

The earlier three-event development queue found 63 requests out of 131 in 150 reviews (42.0% precision), versus 62 with context alone and 57 with the older ranker. Screening retained 63 in 140 reviews (45.0% precision and 48.1% recall). The development improvement includes tuning. In the six-event diagnostic we refit both ranking stages without the evaluated shooting and explosion events, using the same frozen upstream classifiers. These collections have influenced development. Another 5,209 posts from previously seen Brooklyn and Houston events had no positive labels and yielded 94 flags before screening and 84 after. Recall is undefined there.

## Rescue forms

[The List-wise research archive](https://github.com/jshang2/List-wise) provides the Houston Master Rescue Doc. We used only timestamped rows of the Harvey SOS form sheet. Of 1,296 forms, 1,006 had comments, 650 matched at least one predefined cue family, and 258 repeated a normalized street address and ZIP combination. Repetition can reflect separate people or units. This is a request collection with no representative negative class. It cannot estimate tweet precision. Raw forms include sensitive details. Keep them private and local.

The model sums square roots of aggregate cue frequencies among forms with comments for matched families in active appeals. Categories cover entrapment, rescue, medical needs, vulnerable people, flooding and isolation. No form text, name, contact or address enters the exported statistics. Development selected a 0.5 multiplier for this cue score. An optional screen uses the previous auxiliary models for irrelevant posts, offers of service and volunteering. Each upper limit is the highest corresponding score among detected development positives. The screen leaves removed slots empty.

## How the evidence graph works

Posts are sorted by timestamp from tweet IDs. A first post anchors each candidate group. Later posts must share an event, place and topic with the anchor. Specific locations use a 90-minute window and cosine similarity of at least 0.73. Broader locations use 30 minutes and 0.83. City blocking uses [GeoNames](https://www.geonames.org/) through geonamescache. Names may be ambiguous. Matching requires a strictly earlier timestamp. The evidence list excludes detected repeats, known same authors, near-identical text and resolved or offer updates. Up to three earlier row references are returned. Group membership alone does not establish independent support.

On the new batch, 82 posts had earlier related text. The archive lacks author IDs, so no independent sources could be established. A fixed 0.5 support bonus trial lost one development hit. We kept the links for review. The 20 unscreened flags formed 19 groups. Group counts are not verified incident labels. Review every retained message. Ranking uses a finite batch budget, while links use only earlier information. The tool does not monitor, contact responders or verify events.

## Independent NYC shooting linkage task

We used [NYPD historical calls for service](https://data.cityofnewyork.us/Public-Safety/NYPD-Calls-for-Service-Historic-/d6zx-ckhd) and [historical shooting incidents](https://data.cityofnewyork.us/Public-Safety/ARCHIVED_NYPD-Shooting-Incident-Data-Historic-/833y-fsy8). Call records include officer-initiated entries and automated alerts. They are separate from the tweet evaluation. No direct linkage between tweets and calls was attempted.

We selected shot-related codes and deduplicated call IDs. Each group uses a fixed five-minute window and 150-meter radius from its first entry. A greedy one-to-one match links group anchors to unique documented incidents within 20 minutes and 200 meters using normalized time and distance. Coordinates use a local planar approximation. This proxy can miss actual matches and produce coincidental matches. An unmatched alert may describe a real emergency. The two datasets share an agency and do not establish independent verification.

The 2023 training year contained 23,529 raw entries. In the unseen 2024 year 17,491 entries became 16,178 distinct calls and 16,081 groups, only 92 of which contained multiple calls. Both first-code and grouped classifiers matched 532 of 869 geolocated shooting incidents at 2,483 reviews (21.4% precision and 61.2% recall). Cutoffs set on 2023 retained 532 at 2,481 and 2,480 reviews respectively. The tiny difference does not establish a benefit from grouping. Public records can be revised and do not establish when final call codes became available.

## Run locally

After the [build steps](REPRODUCE.md#reproduce), pipe a JSON array of archived posts to `python crisis.py review_incidents`. Each entry requires text, an event collection name and a unique decimal tweet_id. Optional author_id values may be pseudonyms. Output uses zero-based input rows, group anchor indices and earlierRows. Rank is one-based. The review flag preserves the initial queue size. screenedReview applies the optional screen. Both are offline research signals.

See the aggregate [rescue profile](../results/forms.json), [tweet benchmark](../results/evidence_eval.json) and [NYC linkage results](../results/linkage.json).
