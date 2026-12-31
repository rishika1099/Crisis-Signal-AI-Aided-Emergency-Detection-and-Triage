# Reviewing immediate requests for help

The unit of review is a message asking for urgent personal assistance, including a relay on behalf of someone else. A news story about a shooting cannot establish that anyone in the conversation is asking for help. The earlier incident dashboard measures a separate task.

## Local replay

Run `python3 crisis.py help < posts.json` with a private JSON array of archived US posts. Scope the input to US emergencies before replay. The command does no geographic filtering. Each object needs `text` and a unique decimal Twitter snowflake `tweet_id` as a string. Optional fields improve the evidence graph.

* `author_id` and `reply_to` identify the writer and the account receiving the reply. Use consistent account identifiers. Mention matching requires handles in that same namespace.
* `subject_id` identifies the specific affected person or household. `site_id` identifies a precise location scoped to its locality. Use only identifiers supported by the record. Never substitute a city, event label or shared hotline.

The rules tag likely first-person appeals as `direct` and other appeals as `relay`. Pronouns are imperfect, particularly in quotations. A separate `distress` category captures some reports of immediate danger without a clear request. Offers, advice and resolved cases have exclusion rules. There is no model training or veracity prediction in this workflow.

Output uses zero-based input row numbers. Compare each candidate with its source locally. Every candidate stays visible, even with no evidence. No action is taken.

## How social evidence works

Posts are replayed by snowflake time. Edges connect relevant posts within one hour by specific shared details or an account interaction with overlapping descriptive words. Conflicting hazard categories or explicit site identifiers block a link. A shared recipient alone contributes only to `sharedRecipientCount`. Equal timestamps cannot support one another.

* `priorRows` gives context at posting. `laterRows` shows subsequent context. The final `contextGroup` joins connected rows for navigation. One group can involve multiple people. A named street or landmark can be ambiguous.
* `additionalSourceGroups` requires known authors, a shared subject or scoped site and compatible hazards. Directly interacting pairs and marked reposts are excluded. Connected components collapse repeated authors, common URLs and similar wording (token Jaccard at least 0.65). The component containing the plea adds no vote. `supportRows` lists representatives.
* `firstSupportDelayMs` records the first qualifying support, zero for existing support and null when absent. Later evidence can merge source groups. Distinct groups are a heuristic for source diversity. They cannot prove independence or verify an emergency.

## Reproduce the benchmark

Install `requirements.txt`. Run `python3 crisis.py help-benchmark --fetch` to obtain historical [HumAID](https://huggingface.co/datasets/QCRI/HumAID-events) and [TREC-IS](https://www.dcs.gla.ac.uk/~richardm/TREC_IS/2020/data.html) files. With cached archives, run `python3 crisis.py help-benchmark` offline. Compare `data/requests/help_eval.json` with [saved results](../results/help_eval.json). No X account or API is needed.

The development pool has 36,391 posts across seven disaster collections and six shooting collections. The review packet samples up to 35 high-cue, four secondary and two background posts per event, then adds extra urgent matches. Of 488 provisional labels, 18 are uncertain. The separate evaluation replays 16,638 posts from Pittsburgh's synagogue shooting, the Durham and Houston explosions, the Thomas, Saddle Ridge and Lilac fires, and two tornado outbreaks. These events were held out from development of these rules. Earlier project experiments used some of these archives. This is not a fresh project-wide blind test.

The evaluator removes repeated IDs and normalized texts across pools. It passes only text and post ID to triage. The frozen holdout sample includes detector candidates, TREC search and rescue or goods and services tags, and additional emergency cues. The public CSVs index the development packet and the holdout sorted by normalized text hash, respectively. Packet fingerprints guard against misalignment.

Labels are provisional AI assessments of redacted, sometimes abbreviated text. They lack independent human validation. A request needs an active appeal for immediate help for a person. Implicit distress is separate. Animal rescue, general warnings, donations, offers and institutional needs fall outside the target. Of 307 reviewed posts, 23 uncertain cases were excluded. Unreviewed posts may contain missed requests. Recall describes the 284 scored messages only. A value of -1 indicates an undefined metric.

| Review policy | Flags | Requests found | Other flags | Recall |
| --- | ---: | ---: | ---: | ---: |
| Keep explicit candidates | 74 | 8 | 66 | 61.5% |
| Require prior context | 1 | 1 | 0 | 7.7% |
| Allow prior or later context, require either | 4 | 3 | 1 | 23.1% |
| Require distinct source groups | 0 | 0 | 0 | 0% |

All four linked flags came from three context groups in the Thomas Fire. Only one had prior evidence. Of 16,638 posts, 3,929 contained mentions and none had author IDs in the replay. Location links cannot establish independent social corroboration. The shooting and explosion samples had five false flags combined and no labeled positive requests, so recall for those emergencies is unknown. The next useful test needs independently labeled requests with preserved reply and author relationships from new US events.
