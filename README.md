# CrisisSignal

CrisisSignal looks for people asking for immediate help in archived US emergency posts. It connects each plea to related reports, groups repeated sources and keeps isolated pleas visible for human review. There is no live monitoring, messaging or dispatch.

## Combined system

[Run the offline dashboard and compare three versions](docs/COMBINED.md). The reconstructed NLTK and GRU baseline, fine-tuned BGE, and BGE with social evidence share an archive replay. The dashboard shows a US city map, conversation graph, candidate groups and local response previews. No transport is connected.

Across ten new US collections, each version caught one of two provisionally labeled requests. BGE reduced false priority flags from 76 to 23. The network version matched BGE there. On a separate Ferguson replay, conversation context deferred four false priority flags. That sample had no labeled requests.

## Lightweight request review

Install the dependencies in `requirements.txt`. See the [request review guide](docs/IMMEDIATE_HELP.md) for the input format and limits of the evidence.

```sh
python3 crisis.py help --guarded < posts.json
python3 crisis.py help-benchmark --fetch
python3 crisis.py help-benchmark
```

The [transformer and reply network study](docs/HELP_TRANSFER.md) compares the original rules, revised priority flags and fine-tuned BGE. On the additional event sample, revised rules reduced false priority flags from 65 to 49 while finding the same two of nine provisionally labeled requests. Precision remains low. The Ferguson archive has real reply links but no human request labels. This is an offline research prototype.

### Earlier incident detection experiments

Read the [incident benchmark and dashboard guide](docs/INCIDENT_NETWORK.md). On the original six congressional shooting days, unmatched reviews fell from 68 to 25 with all six matches preserved. On 11 additional US incidents, six-hour matches rose from 5 to 8 and unlocated cards fell from 102 to 49. No new incident matched in the first hour. Congressional posts include reactions and news. Reference matches cannot establish operational precision or a need for dispatch.

After installing dependencies from requirements-study.txt, use `python crisis.py incidents --fetch` to cache historical inputs and models and `python crisis.py incidents` to build the local dashboard at `data/requests/incidents.html`. Use `python crisis.py cluster < posts.json` to analyze a separate archived batch without event IDs.

### Earlier request classification

For training, complete the [archive setup](docs/REPRODUCE.md#reproduce) through `evidence_benchmark`, then run `python crisis.py intent_dataset` and `python crisis.py intent_retrain`. Keep the local archives private.

| Command | Purpose |
| --- | --- |
| `python crisis.py benchmark` | Fit the latest classifier, compare held-out events and replay the earlier queue |
| `python crisis.py score < texts.json` | Score an array of strings with the latest classifier |
| `python crisis.py review < posts.json` | Group an [archived batch](docs/INCIDENT_EVIDENCE.md#run-locally) and compare optional screens |
| `python -m unittest -q` | Run the full suite with research dependencies installed |

Earlier scripts now run through the launcher. For example, use `python crisis.py predict_incident --rank-batch`. Script names with a .py suffix also work through the launcher.

## Earlier request findings

The latest [dispatch experiment](docs/TRANSFER.md#dispatch-experiment-and-stopping-rule) reduced shooting false alerts but lost three requests overall. We rejected that model. The results below describe the retained model.

On seven event groups held out of training, request cues raised precision from 7.5% to 9.8% and recall from 28.8% to 31.8%. The model found only one of eight shooting requests. An optional advice filter reached 22.2% precision at 40% recall on a small, previously inspected replay. This is insufficient for operational use. Read the [evaluation and limitations](docs/TRANSFER.md).

## Project map

| Directory | Contents |
| --- | --- |
| [Archives](crisissignal/archives) | Data sources, normalization, event selection and labeling packets |
| [Models](crisissignal/models) | Embeddings, training, intent classification and hard negatives |
| [Network](crisissignal/network) | Corroboration, incident grouping and shooting linkage |
| [Triage](crisissignal/triage) | Offline prediction, ranking and review |
| [Evaluation](crisissignal/evaluation) | Benchmarks, held-out splits and error analysis |
| [Dashboard](crisissignal/dashboard) | Local visualization template and report builders |
| [Tests](tests) | Regression tests and data checks |
| [Docs](docs) | Research reports, [labeling guide](docs/US_REQUESTS.md) and reproduction steps |
| [Results](results) | Aggregate metrics without raw posts |
| [Annotations](annotations) | Provisional AI labels keyed by normalized text hashes |
