# TriageIQ

Agentic IT service desk. Classify, retrieve, resolve, escalate.

TriageIQ reads an IT support ticket and does three things:
1. Predicts its **type**, **queue** and **priority**.
2. Retrieves the most relevant **knowledge base articles** for the fix.
3. Decides whether the ticket can be routed automatically or must be **escalated to a human** when the model is not confident.

## How a ticket flows

```mermaid
flowchart TD
  A["Ticket text"] --> B["classify: predict labels and find closest articles"]
  B -->|"closest article beyond the distance limit"| X["escalate: no close knowledge base article"]
  B -->|"confident Problem type"| X2["escalate: problem ticket needs investigation"]
  B -->|"otherwise"| R["resolve: draft fix from top article, suggest queue"]
  R -->|"confident Incident or Request"| F["finish: auto_resolved"]
  R -->|"Change type or unsure type"| P["approval: pause for a human"]
  P -->|"approved"| D1["status: approved"]
  P -->|"rejected"| D2["status: rejected_by_human"]
```

Thresholds live in `configs/thresholds.yaml`: the article distance limit and one
confidence threshold per label. Priority is never automated. Change numbers in the
yaml, not in code.

## Run the tests

```powershell
python -m pytest
```

## Run the evaluations

```powershell
python scripts/eval_retrieval.py     # right article for 15 tickets
python scripts/eval_workflow.py      # where each ticket ends up, and article accuracy for formal tickets
python scripts/measure_margins.py    # gap between the top two articles
```

## Known limitation

Formal tickets can retrieve a close but wrong article. The locked-out ticket gets
kb002 (forgotten password) instead of kb003 (locked account). The distance limit does
not catch this. Planned fix: better retrieval and a human check when two articles are close.

## Status

| Component | Status |
|---|---|
| Ticket classifier (type, queue, priority) | Done |
| Comparison: TF-IDF vs sentence embeddings | Done |
| Knowledge base retrieval (ChromaDB) | Done |
| Per-label confidence thresholds for escalation | Done |
| Thresholds in a config file, with tests | Done |
| FastAPI endpoint (`/triage`) | Done |
| LangGraph workflow with human approval | Done |
| Package structure and tests (pytest) | Done |
| ServiceNow REST API integration | Planned |

## Results

All classifier numbers are 5-fold stratified cross-validation (`shuffle=True`, `random_state=42`) on 719 cleaned English tickets. The majority baseline is the score you get by always guessing the most common class.

### Classifier: TF-IDF + Logistic Regression

| Task | Classes | CV accuracy | CV macro F1 | Majority baseline |
|---|---|---|---|---|
| Type (Incident, Request, Problem, Change) | 4 | 81.5% (+/- 4.3) | 0.804 (+/- 0.049) | 43.8% |
| Queue (routing team) | 10 | 59.3% (+/- 2.0) | 0.624 (+/- 0.025) | 31.3% |
| Priority (high, medium, low) | 3 | 61.9% (+/- 2.6) | 0.602 (+/- 0.035) | 41.5% |

Setup: TF-IDF (20,000 features, 1 to 2 grams, English stop words) with Logistic Regression (`class_weight="balanced"`). Classes with fewer than 10 tickets are dropped for each label. An initial single 80/20 split gave similar numbers (queue accuracy 56.9%, priority 62.5%), so the cross-validated results are not a lucky split.

### TF-IDF vs sentence embeddings (same folds)

| Task | TF-IDF acc / macro F1 | MiniLM embeddings acc / macro F1 |
|---|---|---|
| Type | 81.5% / 0.804 | 73.3% / 0.731 |
| Queue | 59.3% / 0.624 | 47.1% / 0.493 |
| Priority | 61.9% / 0.602 | 47.6% / 0.467 |

TF-IDF won on all three tasks by 8 to 14 points, so the classifier uses TF-IDF. Sentence embeddings are used for knowledge base retrieval, where meaning matters more than exact keywords.

Possible reasons for the embedding result (hypotheses, not tested): `all-MiniLM-L6-v2` reads only about 256 word pieces, so long formal emails are truncated; the labels depend on dataset-specific keywords that TF-IDF picks up; and about 575 training rows is little data for 384 dimensions.

### Where the classifier makes mistakes

**Type.** Request is almost perfect (98.5% recall) and Change is good (82.3%). The weak spot is Problem vs Incident: 48 incidents were predicted as problems and 54 problems as incidents.

![Type confusion matrix](docs/confusion_type.png)

**Queue.** Billing and Payments is clean (59 of 60) and Service Outages is good (29 of 35). Most errors are in the group Technical Support, IT Support and Product Support, which overlap in meaning. IT Support is the weakest large class (29 of 78 correct, 28 sent to Technical Support). Customer Service acts as a catch-all that absorbs errors from almost every other class.

![Queue confusion matrix](docs/confusion_queue.png)

**Priority.** Most errors are high vs medium (74 and 75 tickets). High vs low is rarer, which fits priority being an ordered scale based on urgency and tone, not topic.

![Priority confusion matrix](docs/confusion_priority.png)

### Retrieval (ChromaDB + all-MiniLM-L6-v2)

15 synthetic knowledge base articles. On 15 hand-written test tickets, the correct article was ranked first for 15 of 15 and in the top 3 for 15 of 15.

Read this number with care:
- The test set is small (15 tickets, one per article).
- The tickets and articles were written together, so the set is probably easier than real traffic.
- Every test ticket has a matching article, so the set does not test what happens when nothing fits.
- Random guessing already reaches 20% at top 3 with 15 articles.

A harder test set (more tickets, little shared vocabulary, some with no matching article) is planned.

### Confidence-based escalation

The classifier outputs a probability for each class. The highest one is the model's confidence. If it is above a threshold, the ticket is handled automatically; otherwise it goes to a human. Thresholds are **per label**, because a confident prediction looks different with 10 queue classes than with 4 type classes.

| Label | Threshold | Auto-handled (held-out half) | Accuracy on auto-handled | Accuracy if everything were handled |
|---|---|---|---|---|
| Queue | 0.22 | 20.6% (74 tickets) | 93.2% (about 85% to 97%) | 59.3% |
| Type | 0.48 | 51.9% (187 tickets) | 92.5% (about 89% to 96%) | 81.5% |
| Priority | none | not automated | not applicable | 61.9% |

How the thresholds were chosen: the cross-validated predictions were split in two. On the first half, each threshold was set to the lowest value that reached 90% accuracy on the tickets it handles. The numbers above come from the other half. The ranges reflect the small number of tickets.

Priority is **suggestion only**. No threshold reached 90% accuracy with useful coverage (the only rows above 90% covered about 5.6% of tickets), so a human always confirms priority.

`needs_human` is driven by the queue confidence, because routing is the main action.

Example (short ticket, real output):

```
I forgot my password and need it reset
queue: Technical Support (confidence 0.146, below 0.22) -> needs_human: True
suggested article: kb002 "Reset a forgotten password" (distance 0.3236)
```

The model is unsure about short tickets and escalates them, but retrieval still suggests the right article, so the human reviewer gets a head start.

## API

Start the server from the project root (run `python src/train_final.py` first so the models exist):

```
python -m uvicorn triageiq.api.main:app --reload
```

Then open http://127.0.0.1:8000/docs, or call it from PowerShell:

```
Invoke-RestMethod -Uri http://127.0.0.1:8000/triage -Method Post -ContentType "application/json" -Body '{"text": "I was charged twice for my subscription this month"}'
```

The response contains `queue`, `type` and `priority` with confidences, the `queue_auto` and `type_auto` flags, `needs_human`, and the top 3 `suggested_articles`.

<!-- Add the /docs screenshot here once taken: ![API docs](docs/api_docs.png) -->

## Tests

```
python -m pytest -v
```

27 tests cover the triage function and API, the retrieval cutoffs, every workflow path
(auto-resolve, approval, rejection, escalation), the config loader and the paths module.

## Key findings

1. A simple TF-IDF model beat sentence embeddings on every classification task here. A more complex method is not automatically better on a small dataset.
2. Ticket type is the easiest label (81.5%). Queue and priority are harder because the queues overlap and priority depends on tone.
3. Confidence works as a signal: accuracy rises steeply on the tickets the model is sure about, which is what makes escalation possible. On the short example tickets tried, the model was unsure and escalated.

## Limitations

- Small dataset: 719 tickets after cleaning, and some classes have only 14 to 22 tickets.
- The training emails are long and formal. Short tickets get low-confidence predictions and mostly escalate.
- Queue automation covers only about a fifth of tickets, because the queues Technical Support, IT Support and Product Support overlap.
- Priority is not automated: the model is too weak on it.
- The thresholds were chosen on cross-validated predictions from the same dataset, so real-world rates may differ.
- The knowledge base is synthetic (written for this project), not real documentation.
- Known data issue: the ticket text contains literal `\n` sequences (backslash and n) instead of line breaks, which creates a few junk tokens. Not fixed yet.
- Results come from one dataset, so they say little about other companies' tickets.

## Project structure

```
configs/
  thresholds.yaml        confidence thresholds and the article distance limit
scripts/
  inspect_data.py        download the dataset and print class counts
  prepare_data.py        keep English tickets, remove duplicates and short tickets
  train_baseline.py      first baseline on one 80/20 split, saves models
  evaluate.py            5-fold cross-validation and confusion matrices
  compare_embeddings.py  TF-IDF vs sentence embeddings
  build_kb.py            build the ChromaDB collection
  eval_retrieval.py      hit rate on hand-written test tickets
  eval_workflow.py       where each ticket ends up, plus article accuracy
  measure_distances.py   article distances for matching and non-matching tickets
  measure_margins.py     gap between the top two articles
  threshold_curve.py     confidence thresholds and held-out check
  train_final.py         train the final TF-IDF models on all data
  predict_test.py        try the saved models on example tickets
src/triageiq/
  paths.py               project folder locations
  config.py              loads and checks configs/thresholds.yaml
  triage.py              labels, confidence, escalation flags, suggested articles
  api/main.py            FastAPI app with the /triage endpoint
  retrieval/             knowledge base articles and retrieve()
  workflow/graph.py      LangGraph workflow with human approval
  evaluation/            sample tickets used by the evals and tests
tests/                   pytest tests
docs/                    confusion matrix images
DECISIONS.md             why each design choice was made
results.txt              log of measured results
```

## Setup and run

Developed and tested on Python 3.14 on Windows, using [uv](https://docs.astral.sh/uv/).

```
uv venv
.venv\Scripts\Activate.ps1
uv pip install -e .
uv pip install -r requirements.txt
```

Run in this order:

```
python scripts/inspect_data.py
python scripts/prepare_data.py
python scripts/train_baseline.py
python scripts/evaluate.py
python scripts/compare_embeddings.py
python scripts/build_kb.py
python scripts/eval_retrieval.py
python scripts/threshold_curve.py
python scripts/train_final.py
python -m triageiq.triage
python -m pytest -v
python -m uvicorn triageiq.api.main:app --reload
```

The first run downloads the dataset and the embedding model (about 90 MB). The `data/`, `models/` and `chroma_db/` folders are created locally and are not stored in the repo, so `train_final.py` must be run before the API or the tests.

## Data

Dataset: lvogelFH/de-en-support-tickets
(https://huggingface.co/datasets/lvogelFH/de-en-support-tickets) on Hugging Face,
licensed CC-BY-4.0.
Changes: kept English tickets only (language detected with langdetect), removed
duplicates and very short tickets, 719 tickets used.

## Roadmap

- [x] Data cleaning and baseline classifier
- [x] Cross-validation, ticket type, confusion matrices
- [x] TF-IDF vs embeddings comparison
- [x] Knowledge base and retrieval
- [x] Per-label confidence thresholds (auto-route vs escalate)
- [x] FastAPI endpoint and pytest tests
- [ ] Harder retrieval test set, including tickets with no matching article
- [ ] Merge or rework the overlapping queues to raise queue coverage
- [ ] LangGraph workflow with triage, resolver and escalation agents and human approval
- [ ] ServiceNow REST API integration