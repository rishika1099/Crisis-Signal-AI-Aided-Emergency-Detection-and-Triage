# CrisisSignal | AI-aided emergency detection and triage

Offline research on requests for help, available services, discussion and incident reports in historical US tweets. The project combines contextual text models with a separate co-mention network study. No live monitoring, outbound messages or dispatch.

**Latest [US request dataset and benchmark](US_REQUESTS.md)**

A conservative filter increased precision from 11.1% to 12.5% on the previous replay, retaining two of five requests. The new 672-post dataset has provisional AI labels. On a separate 14,226-post human-labeled check the standalone high-recall model reached only 1.28% precision. The filter is optional and offline.

**Earlier [incident evidence benchmark](INCIDENT_EVIDENCE.md)**

An experimental screen reduced 18 false alerts to 16 on three new US collections. Both methods detected two of five labeled requests. Related posts are grouped for human review. Independent authorship could not be verified. The default is unchanged.

**Earlier [context ranking benchmark](CONTEXT_RANKING.md)**

At 150 reviews, experimental ranking raised development precision from 38.0% to 41.3%. On four new events both systems found 15 of 24 requests at 105 reviews. The default remains unchanged. The optional `--context-rank` and `--screen-irrelevant` flags are for offline experiments.

**Previous [request error analysis](REQUEST_ERRORS.md)** Fixed-budget ranking found 57 of 131 requests in 150 reviews, up from 44. Across shootings and explosions it still missed six of seven. See the [previous multi-incident benchmark](INCIDENTS.md) for data sources and labels. Keep this offline.

### Quick check without research data

Run `python3 -m unittest test_incident.BenchmarkTests` with the Python standard library. The [results](results) include counts by event and policy.

### Score local text after training

```sh
printf '%s' '["Is anyone able to bring water?", "We have spare water.", "Reports say the platform has closed."]' | python predict_incident.py --rank-batch
```

Use batchRank and batchReview to prioritize an offline batch at the previous workload. The JSON output separates intent, request review and incident report review. Margins are decision scores. Empty text returns null. Raw data, generated dashboards and weights stay local. Follow [Reproduce](#reproduce) to build them. The browser dashboard covers the earlier HumAID experiments. The new TREC models run through the Python CLI.

## Earlier dashboard

After building, open `index.html` locally. Select an event to explore its account network. Test English text in the classifier or load an event test file under **Review archived tweets**. The model runs in your browser. It has no outbound posting, dispatch, or background monitoring integration. Treat this as a research prototype. It misses many requests and cannot determine whether someone is safe.

## Requests, offers and discussion

See [the intent benchmark](INTENT.md). Archived hurricane packets use the intent blend at a fixed review budget. Filter by predicted intent and compare the two intent models against the mined mix. For contextual offline scoring, pipe a JSON array of strings into `python predict_intent.py`. The browser text field uses a smaller lexical intent classifier.

## False-positive analysis and hard-negative mining

See [the error analysis and retraining report](HARD_NEGATIVES.md). The review queue lets you compare the mined pair, mined mix and random mix. The four change filters identify removed and new false alerts, plus requests gained and lost relative to the frozen pair. Use a storm packet from data/context/review. For local inference with the expanded mined mix, pass a JSON array of English strings to `python predict_hard.py`. It returns margins and review flags without writing the inputs.

## Contextual benchmark

See [the BGE, E5 and corroboration report](CONTEXT.md) for results and caveats. The original five test files default to the frozen BGE and E5 ensemble. Both show earlier posts as optional evidence. Open one of the three generated JSON files in data/context/review to inspect held-out reports. Use the **With earlier matches** filter. The offline batch runner is predict_context.py.

## Fine-tuning and unseen hurricanes

See [the benchmark report](FINE_TUNING.md). The archived review queue now includes fine-tuned and combined rankings for the original five test files. The quick text box still uses the portable SVM. For offline scoring with the new models, pipe a JSON array of strings into `python predict.py`. It returns separate model margins and review flags, with null for empty input. No network request or referral is performed.

## Transformer and network benchmark

Open a downloaded test file in **Review archived tweets**. MiniLM plus words is also available for those exact files. Switch to network ranking to inspect the effect of adding historical evidence. The browser identifies unmodified test files by SHA-256 and matches locally precomputed scores in file order. Arbitrary typed text and other archives use the earlier portable SVM. Human decisions are temporary. Switching files or clearing the review discards them. No outbound action exists.

We compared the first 74 reviews in each ranking because the previous detector flagged 74 of 5,028 test tweets. This is an exploratory, whole-batch workload comparison. It is not a streaming threshold or a fresh blind test. There are 102 labeled requests.

| Method | Found | False alerts | Missed | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous portable model | 32 | 42 | 70 | 43.2% | 31.4% |
| MiniLM | 28 | 46 | 74 | 37.8% | 27.5% |
| MiniLM plus words | 36 | 38 | 66 | 48.6% | 35.3% |
| MiniLM plus words and network | 35 | 39 | 67 | 47.3% | 34.3% |
| Network model with each event held out | 29 | 45 | 73 | 39.2% | 28.4% |

The hybrid gained six labeled requests and lost two compared with the previous queue. The network model gained six and lost three. The network model improved on the previous queue but lost one hit relative to the new text hybrid. The small differences are inconclusive. Do not interpret them as proven improvement on a new event. At development-selected thresholds without the 74-item limit the network model found 45 and flagged 82 negatives. With each event excluded from training and development it found 39 with 88 false alerts. The pooled fixed-budget transfer ranking compares margins from separate models and is exploratory.

A frozen all-MiniLM-L6-v2 encoder runs locally on normalized words with a 128-token limit. A linear SVM learns from unit-normalized pooled vectors. The hybrid adds training-only TF-IDF, with scales 0.5 and 1.5 tested. Network variants add contextual features scaled by 0.12. For each architecture the development search compares C of 0.1 and 1 and maximizes the lower Wilson precision bound subject to at least 45% development recall. No recall floor is guaranteed on unseen data.

### Evidence limitations

* Twitter IDs provide approximate UTC posting times. Features use strictly earlier posts in the same event and split. Equal timestamps cannot corroborate each other. Archive sampling leaves substantial gaps.
* The mention graph records preceding co-mentions, distinct partners and mention frequency. These are measures of attention. There are no verified identities or credibility labels.
* An hour of earlier MiniLM vectors provides potential near duplicates (cosine at least 0.90) and nonduplicate related reports (0.72 to below 0.90) naming the same listed city or county. A small hand-built place list flags possible out-of-event mentions. There are no coordinates. The thresholds are heuristics.
* A recent near duplicate with an overlapping mention in ten minutes flags a possible burst. Among the 5,028 test items four had near duplicates, 38 had related local reports, and none met the burst rule. The archive lacks author IDs. Separate witnesses, intentional coordination and misinformation cannot be verified. A separate-author count is available in evidence.py for records with author IDs, and distinct accounts still do not prove independence.
* Human review is the only disposition. No prediction triggers a referral or dispatch.

## Data

Firoj Alam, Umair Qazi, Muhammad Imran and Ferda Ofli, [HumAID](https://huggingface.co/datasets/QCRI/HumAID-events), ICWSM 2021. The downloader pins the revision. The repository metadata lists CC BY-NC-SA 4.0 and the card body lists CC BY-NC 4.0. Keep this for noncommercial research and check the source terms before redistribution. The raw files are ignored by Git. Review masks some URLs, handles and long numbers. It does not guarantee anonymity.

US event selection includes Harvey (2017), Florence (2018), California wildfires (2018), Maryland floods (2018) and Midwestern US floods (2019). Selection is by event, not geolocation. The data cannot establish that every author or incident was in the US. Neither the archived Nepal analysis nor synthetic simulation enters any US model.

## Analysis

Each pair of distinct handles in the same tweet adds one unit to an undirected edge. Multiple mentions of a handle count once per tweet. This represents shared attention. It cannot establish retweets, followers or verified rescue. Event views include all splits for descriptive analysis and use local account numbers. A large mention list can produce a dense clique.

The detector classifies requests_or_urgent_needs against the other nine labels. Offers of aid, casualty reports and evacuation news can be negative. The dataset does not validate ordinary medical, fire, crime or other non-disaster emergencies.

Published splits contain 17,760 training, 2,586 development and 5,028 test tweets. Normalized duplicates are removed in split order. Hashed word unigrams and bigrams use sublinear TF-IDF. The network baseline uses unique mention count, maximum training-graph degree and summed training-graph PageRank with log scaling. The combined model concatenates these features. Each balanced baseline linear SVM selects C from 0.1, 1 and 5 and a threshold by development F1. Training accounts can reappear in test. Test metrics are exploratory because baseline results were inspected during development. The event transfer study below reuses these records and remains exploratory.

The original text baseline found 36 of 102 test requests and made 62 false alerts. The combined model found 37 with 64 false alerts. Network features alone flagged 5,023 of 5,028 examples. The small combined gain does not establish useful predictive improvement. The interactive classifier uses the revised text model below.

## Precision benchmark

The revision compares balanced and unweighted linear SVMs at the same three C values. For each candidate, the development threshold maximizes the lower endpoint of the 95% Wilson interval for precision, requiring at least 10 flags and 20% recall. These are exploratory design choices. The development bound is a selection heuristic and gives no guarantee after model selection. The winning unweighted C=5 model selected 38 development reviews.

| Evaluation | Found | False alerts | Missed | Precision | Recall | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original text | 36 | 62 | 66 | 36.7% | 35.3% | 97.45% |
| Revised text | 32 | 42 | 70 | 43.2% | 31.4% | 97.77% |
| Revised, event held out | 29 | 54 | 73 | 34.9% | 28.4% | 97.47% |

The revised precision interval is approximately 32.6% to 54.6% under a simple independent observation assumption. Shared accounts and correlated reports limit that interpretation. For the last row each test event is excluded from training and tuning, then counts are pooled. Always predicting no request would be 97.97% accurate while missing all 102 positives. A false alert means a mismatch with a dataset label, not proof of deception. The application only queues local reviews.

## Other text signals

These independent linear SVMs use hashed unigram and bigram TF-IDF. The feature vocabulary requires four training documents per bin except for the small claims experiment. No signal suppresses an urgent request. The historical panels show benchmarks, and the browser only surfaces topic and sentiment per post. The models cannot verify facts.

* [CrowdFlower US airline sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment) achieved 78.6% accuracy on 2,835 stratified test tweets after normalization and deduplication. Transfer to disasters is unmeasured.
* HumAID ten-way topic achieved 72.6% accuracy on 5,028 test tweets.
* [LIAR](https://www.cs.ucsb.edu/~william/data/liar_dataset.zip) supplied 116 Twitter-context claim statements with US state or DC speaker metadata. False and pants-fire were pooled against true. Intermediate labels were omitted. We combined the published splits and used the first stratified speaker-grouped fold of four, seed 42. Only 19 of 30 held-out statements were correct, one more than guessing false. Statements can be paraphrased by fact-checkers.
* [MediaEval 2015](https://github.com/MKLab-ITI/image-verification-corpus) supplied Sandy and Boston image posts. After deduplication and excluding humor, training on 7,647 Sandy captions and evaluating 478 Boston captions gave 53.8% accuracy. Always choosing real on Boston would give 62.3%. Image labels do not establish the factuality of the text. No images are downloaded.

## Reproduce

Use Python 3.11, curl and Node.js for browser score parity tests.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-study.txt
python fetch_us.py
python fetch_more.py
python fetch_context.py
python train_signals.py
# On a fresh machine, cache the pinned encoder once before offline analysis.
python -c "from huggingface_hub import snapshot_download; from encoder import MODEL, REV; snapshot_download(MODEL, revision=REV, allow_patterns=['*.json','vocab.txt','model.safetensors'])"
python study.py
python tune.py
python fusion.py
python compare.py
python compare.py --report
python context_vectors.py
python context_study.py
python joint_check.py
python hard_cache.py
python mine.py
python hard_train.py
python hard_train.py --random
python hard_eval.py
python intent_vectors.py
python intent_train.py
python intent_blend.py
python intent_publish.py
python build.py
python trec_data.py
python trec_data.py --background
python trec_scores.py
python trec_scores.py --background
python urban.py
python incident_train.py
python incident_reports.py
python incident_confirm.py
python audit_data.py
python request_rank.py
python rank_holdout.py
python context_rank.py
python rank_benchmark.py
# Historical sources include sensitive personal details. Keep data/ local.
python rescue_forms.py
python city_index.py
python unseen_requests.py
python colorado.py
python evidence_benchmark.py
python fetch_calls.py
python call_linkage.py
python -m unittest -v
```

For error analysis select data/us/hurricane_harvey_2017/test.json and switch between missed requests and false alerts. Files are scored in memory. Clear review to discard the queue.
