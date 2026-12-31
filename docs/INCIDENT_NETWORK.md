# Detecting incidents from social reports

CrisisSignal now groups archived posts without receiving incident IDs. Direct danger can enter review on the first message, including a person hiding from someone with a gun. A separate model estimates whether a post describes an event. No component confirms a person's safety, authenticity or need for dispatch.

## Run locally

From the repository root, install [research dependencies](REPRODUCE.md#reproduce) and run these commands.

```sh
python crisis.py incidents --fetch
python crisis.py incidents
python crisis.py cluster < posts.json
```

The first command caches historical NYC records, TREC-IS assessments, CrisisBench files, BGE/E5 checkpoints and the city index. The second trains the incident model, evaluates it and generates data/requests/incidents.html. Open that file locally. The third processes your own archived batch. Each JSON array item needs text and a unique decimal tweet_id from the Twitter snowflake era. Optional author_id and reply_to must use the same pseudonym space. Mention links to authors require identifiers matching the mention handles. Output uses zero-based input row references and Unix seconds. No event field is required. Keep the files private. Pseudonymized identifiers may be linkable.

The dashboard includes the full review queue, a watch filter, role estimates, report timelines, a post graph and an account graph. The first 50 reports and up to 120 links are shown in the post graph. The account view displays up to 30 accounts by weighted degree. Node size encodes PageRank and color indicates Louvain community. Selecting a node shows betweenness. A high rank measures structural prominence only.

## Sparse reports and localities

Run the fetch command again to cache the smaller US locality index, historical tweets, traffic sample and 2020 city records. The dashboard opens with the merged queue plus sparse shooting reports. Select **Include all sparse reports** for other hazards. The displayed graphs cover the original eleven-event stream. Expand **Compare detection methods** for the separate replays.

The new tier supplements the existing classifier. It considers smaller US places down to a GeoNames population threshold of 1,000, joined place tags, selected campus aliases and nearby hazard phrases. For example, an earlier city in a list should not override a shooting explicitly located at a campus. Missing coordinates, ambiguous names across states, incomplete neighborhood coverage and abbreviations can still lead to errors.

A specific report with local context can trigger provisional review alone. Weaker reports need two posts in 30 minutes with a common detail and no observed author, reply, mention, duplicate or URL link between them. The rule excludes common repost, correction, discussion and historical cues. It retains up to 50 recent candidates per location and hazard. Source independence is uncertain, especially when accounts are missing or posts quote another source. The sparse tier has no probability estimate. Batch cards carry tier `sparse`, a null score and the input row indices supporting review.

A prior review at the same normalized place and hazard blocks an additional sparse alert for 24 hours. This may obscure a second weak incident in the same city. Existing alerts and direct danger cues remain available at their original times. A later baseline alert can repeat a provisional one. The two policies below use the same input, six-hour matching and one credit per reference.

| Replay | Merged matches | Expanded matches | Reviews | Expanded matches within 1 hour |
| --- | ---: | ---: | ---: | ---: |
| Original 11, development | 11/11 | 11/11 | 104 to 117 | 8 |
| Prior six, development | 1/6 | 5/6 | 26 to 56 | 2 |
| New TREC cases | 0/5 | 2/5 | 31 to 50 | 1 |
| Congressional shooting days | 3/6 | 6/6 | 70 to 74 | 1 |

The original eleven had five earlier first matches. Both development shootings in Massachusetts were recovered. Kincade had no posts in the window. Adding only sparse shootings gave 3/6 on the earlier six with 29 reviews. The broader option added 25 fire and two crash cards beyond that. The dashboard defaults to the shooting option to limit extra work. All expanded results include every sparse category. The model fitting set stayed fixed. The prior six informed the new rules, including the MIT alias.

### New US incident tests

The five-case TREC replay used 9,026 posts after excluding normalized overlaps with earlier splits. The [Parkland](https://www.fdle.state.fl.us/MSDHS/MSD-Report-2-Public-Version.pdf#page=224) collection supplied 1,118 IDs with no usable text. We counted it as a miss in this replay. The detector matched [Lilac](https://www.fire.ca.gov/incidents/2017/12/7/lilac-fire/) and [Saddle Ridge](https://www.fire.ca.gov/incidents/2019/10/10/saddle-ridge-fire), missing [Holy](https://www.fire.ca.gov/incidents/2018/8/6/holy-fire/) and [Klamathon](https://www.fire.ca.gov/incidents/2018/7/5/klamathon-fire). Small unincorporated places can be absent from the index.

We kept the detector fixed and tested [Tweets of Congress](https://github.com/alexlitel/congresstweets) on six shooting dates and the same weekdays one week earlier. We excluded 191 posts matching prior normalized text and retained 27,974 posts. Public accounts often share quotes and reactions. The day files contain unrelated topics. We used account metadata for network links and ID-derived publication times. No timeline lookup or live connection is needed.

| Reference | Merged delay in minutes | Expanded delay in minutes |
| --- | ---: | ---: |
| Parkland | Miss | 53.6 |
| Santa Fe | 168.1 | 168.1 |
| Annapolis | Miss | 66.4 |
| Jacksonville | 187.9 | 187.9 |
| Cincinnati | Miss | 64.9 |
| Virginia Beach | 127.1 | 74.8 |

Three new matches and one earlier repeat came from three single reports and one pair. No sparse reviews were added on the comparison days (13,041 posts, 23 baseline reviews). Overall, 68 of 74 reviews were unmatched, including many unlocated cues. Six events are too few for a reliable generalization estimate. Parkland appears in two sources and must not be counted twice. These are retrospective place, hazard and time matches to known events. They do not measure eyewitness detection, authenticity or individual requests for assistance.

Approximate start times use the [2018 FBI study](https://www.fbi.gov/file-repository/reports-and-publications/active-shooter-incidents-in-the-us-2018-041019.pdf#page=10), [Parkland commission](https://www.fdle.state.fl.us/msdhs/commissionreport.pdf#page=127), [Annapolis reporting](https://pressfreedomtracker.us/all-incidents/reporter-hid-from-capital-gazette-newsroom-gunman/) for the June 28 date, and [Virginia Beach investigation](https://s3.us-east-1.amazonaws.com/virginia-beach-departments-docs/communications/May-31/VBPD-final-report.pdf#page=3).

### Everyday emergencies

We evaluated the [archived traffic sample](https://gist.github.com/davidedup/b2545e4d10112094730eaa73a6cfda92) one post at a time, after a US place-name screen and normalized deduplication. The screen cannot verify the country of every post. Source category 1 indicates traffic relevance and includes updates. Of 327 such posts, 31 reached review, up from zero. One of 185 category 0 posts reached review under both policies. These labels cannot establish crash-level recall. Medical and assault examples are covered by unit tests only.

A separate 2020 NYC linkage check found 24,006 of 24,279 shooting-related record groups and 13,770 of 13,836 June crash groups contained only one entry. Requiring three entries yielded zero shooting and one crash match. Tight grouping retained 1,085 of 1,531 shooting and 4,054 of 7,031 crash references, the same matches as individual entries. These are dispatch system records. A single record can represent multiple callers. This check does not evaluate the social detector.

## Social replay

[Aggregate results](../results/incidents.json) cover 15,225 posts pooled across eleven reference incidents. Development used 9,246 posts from Dallas, Pittsburgh, Poway, Gilroy and Houston. The [TREC-IS](https://www.dcs.gla.ac.uk/~richardm/TREC_IS/2020/data.html) and [CrisisBench](https://huggingface.co/datasets/timhigins/crisisbench) evaluation incidents are excluded from fitting. Some appeared in prior request experiments. The place rules include targeted US names and aliases. This is a retrospective event-held-out benchmark with incomplete ground truth.

| Review policy | Alerts | Incidents matched | Within 30 min | Within 60 min | Extra reviews |
| --- | ---: | ---: | ---: | ---: | ---: |
| Individual qualifying posts | 3,540 | 11 | 6 | 9 | 3,529 |
| First qualifying post per cluster | 520 | 11 | 6 | 9 | 509 |
| Three posts or direct danger | 253 | 11 | 5 | 7 | 242 |
| Link likely updates | 104 | 11 | 5 | 7 | 93 |
| Three distinct reports or direct danger | 210 | 9 | 4 | 6 | 201 |
| Three separate network groups or direct danger | 209 | 9 | 4 | 6 | 200 |

The original queue included 253 cards, including 44 with limited support. Network filtering alone would miss the Metro-North derailment and West explosion. Most of the reduction from 253 to 209 came from duplicate filtering. Account connections removed one further card. All seven shooting references matched both policies. Keeping the limited tier after observing those misses is a review design decision. It needs a fresh evaluation.

Median first match for the full queue was 35.4 minutes after the approximate reference time. The archive is sampled and delays include missing posts. Reference matches per card were 4.35% for the full queue and 4.31% for the strict queue. These ratios cannot establish feed precision. A six-hour window, matching hazard and matching place are required. The earliest eligible card wins. Later matches count as extras, including 56 repeat cards in the full queue. Other unmatched cards may be real events outside the small reference list. We cannot infer a false alarm rate per day from event-selected streams.

## Linking follow-ups

The 253-card replay informed this change. The comparison uses the original trigger rules, fitted model and six-hour evaluation window. The merged queue retained all first match times, including seven shootings. Reference matches per review rose from 4.35% to 10.58%. There is no complete label set for either unrelated incidents or duplicate pairs. A wrong merge could conceal a separate incident.

| Unmatched review category | Original | Merged |
| --- | ---: | ---: |
| Additional match inside six hours | 56 | 21 |
| Same place and hazard after six hours | 108 | 28 |
| No identified place | 23 | 23 |
| Other | 55 | 21 |
| Total | 242 | 93 |

The detector compares the first three qualifying reports at trigger time against earlier original cards for the same place (including aliases) and hazard. Conflicting detected venue names block a link. Within 24 hours, matching text or URL linked 20 cards. Two shared details and embedding cosine of at least 0.84 linked 114. Within six hours, one shared detail and cosine of at least 0.91 linked 15. A shared account allows 0.80 in that shorter window, but contributed no additional links here. Updates cannot extend the original window. A direct danger trigger or missing location prevents folding. A later direct cue reopens an update at the cue time.

The original merged queue remains available in the filter. Select linked updates to inspect their original graphs or use All original alerts. The batch command preserves every cluster. Filter on non-null `reviewTime` to get all reviewable cards including sparse reports. Each `card` has zero-based `updates` indices. Linked cards include `parent` and `mergeReason`.

## Six-event development replay

For the previous merge experiment we froze the linking criteria before scoring 12,837 additional posts from four event collections, excluding one normalized candidate duplicate. These cases were held out of incident fitting and the original replay. Earlier request experiments used some of these archives. Six reference incidents include three related Massachusetts events, so the cases are not independent. Both policies found the marathon bombing at 1,799 seconds and missed the other five. Reviews fell from 28 to 26 (3.57% to 3.85% matches per review). Fifteen lacked a place.

| Reference | Posts in six hours | Candidates assigned the place and hazard |
| --- | ---: | ---: |
| Boston Marathon bombing | 583 | 53 |
| MIT officer shooting | 272 | 1 |
| Watertown firefight | 192 | 0 |
| Thomas Fire | 303 | 18 |
| Woolsey Fire | 57 | 1 |
| Kincade Fire | 0 | 0 |

Post counts include all topics and overlapping time windows. The Thomas Fire candidates split across seven clusters with at most one qualifying report in each. Kincade had no timely coverage. Neither shooting reached the initial review threshold. Preserving the baseline's recall here still leaves large gaps in detection.

Times and places use the [Massachusetts response review](https://www.mass.gov/doc/after-action-report-for-the-response-to-the-2013-boston-marathon-bombings/download), [federal indictment](https://www.justice.gov/iso/opa/resources/378201362714364690711.pdf) and CAL FIRE records for [Thomas](https://www.fire.ca.gov/incidents/2017/12/4/thomas-fire), [Woolsey](https://www.fire.ca.gov/incidents/2018/11/8/woolsey-fire) and [Kincade](https://www.fire.ca.gov/incidents/2019/10/23/kincade-fire).

## What the network changes

- A balanced logistic regression over frozen BGE and E5 embeddings learns report relevance from 6,204 candidate posts in the development stream. Positive tags include original event, news, emerging threats, first or third party observations and search and rescue. Irrelevant overrides those tags. Training and test candidate texts have no exact normalized overlap. Heuristics distinguish danger, witness, offer and discussion cues. Reports need a score of at least 0.5 unless direct danger overrides it.
- The detector orders posts by ID-derived time, blocks by place and hazard and compares each post with fixed anchors for at most two hours. It uses cosine similarity, word overlap, account or URL ties, or a short ten-minute window. City-level collisions and missed aliases remain possible. Without a location, ordinary reports generally go unlinked. Direct danger stays visible. An explicit reply may inherit a unique recent context.
- Retweets, repeated authors, shared URLs and similar text cannot each add a new supporting report. The remaining reports form connected components via account, reply and mention ties. The strict policy triggers at three components or an immediate danger cue. A later bridge cannot rewrite the first decision. Sparse metadata can split related reporters, and a common recipient can merge unrelated witnesses. Components are proxies for distinct sources.
- Full-cluster summaries are computed after replay. A post contributes one total unit across its co-mention pairs. The graph records 9,277 within-cluster pairs summed across clusters, ten mass tags and 94 rapid pairs sharing an account and either text or a link. These patterns can indicate repetition. They do not establish coordination. The social archive provided no usable author IDs, so directed interaction counts are zero. The batch tool can construct directed edges with author metadata.

## Independent NYC check

We separately compared [historical 911 system entries](https://data.cityofnewyork.us/resource/d6zx-ckhd) to [shooting records](https://data.cityofnewyork.us/resource/833y-fsy8) and [crash records](https://data.cityofnewyork.us/resource/h9gi-nx95). The year 2022 was outside all earlier linkage runs. Traffic uses June and 53-series accident codes. The checks share no data joins with Twitter. They evaluate geographic grouping in a denser stream. Calls can include automated or officer-originated entries.

| Held-out records | Geolocated incidents | Individual call matches | Grouped matches | Grouped alerts |
| --- | ---: | ---: | ---: | ---: |
| NYC shootings, 2022 | 1,285 | 895 | 894 | 22,357 |
| NYC crashes, June 2022 | 8,431 | 5,042 | 5,042 | 21,684 |

Calls within 150 meters and five minutes of the first call are grouped. Greedy one-to-one evaluation permits 200 meters and 20 minutes in either direction, sorting by normalized distance plus time difference. These are approximate matches. Grouping lost one shooting match and preserved the total crash match count. There is no independent verification of caller identity or ground-truth linkage.

For a separate 2021 holdout, the same broad grouping lost one crash match. A tighter rule groups identical coordinates and radio codes within 60 seconds of the first entry. It retained every previously matched ID in both years but saved few reviews. This comparison tests call grouping separately from social detection.

| 2021 records | Reference | Raw reviews | Tight reviews | Matches in both |
| --- | ---: | ---: | ---: | ---: |
| NYC shootings | 1,562 | 25,787 | 25,773 | 1,083 |
| NYC crashes in June | 9,759 | 22,741 | 22,736 | 5,839 |

## Social reference times

Times in the [evaluation catalog](../crisissignal/evaluation/incidents_eval.py) use approximate event or first emergency report times with explicit UTC offsets. Sources are the [FBI active shooter review](https://www.cisa.gov/sites/default/files/publications/FBI%2520AS%2520Study%25202019.pdf), [Dayton FBI briefing](https://vault.fbi.gov/presentation-made-to-the-fbi-citizens-academy-on-dayton-ohio-mass-shooting-2019/Presentation%20Made%20to%20the%20FBI%20Citizens%20Academy%20on%20Dayton%2C%20Ohio%20Mass%20shooting%202019%20Part%2001%20%28Final%29/at_download/file), [El Paso police timeline](https://abcnews.go.com/US/police-el-paso-issue-report-active-shooter/story?id=64753896), [STEM school response](https://wp-cpr.s3.amazonaws.com/uploads/2019/06/stem_school_highlands_ranch_emergency_response_procedures_2019.06.17_.pdf), [Commerce campus report](https://www.foxnews.com/us/texas-am-university-shooting), [Brooklyn DA](https://www.brooklynda.org/2019/11/18/brooklyn-man-indicted-for-mass-shooting-during-old-timers-day-celebration-in-brownsville-park/), [LAX response review](https://npstc.org/download.jsp?column=217&file=20140318_LAWA_LAX_Shooting_AAR.pdf&id=2983&tableId=37), [Durham report](https://www.ncuc.gov/reports/Durhamreport.pdf), [San Francisco pier fire](https://time.com/5841872/fire-fishermans-wharf-pier-45-san-francisco/), [Metro-North investigation](https://www.ntsb.gov/investigations/Pages/DCA14SS005.aspx) and [West investigation](https://www.csb.gov/file.aspx?DocumentId=5983).
