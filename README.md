# TriageIQ

Agentic IT service desk. Classify, retrieve, resolve, escalate.

TriageIQ reads an IT support ticket and does three things:
1. Predicts its **type**, **queue** and **priority**.
2. Retrieves the most relevant **knowledge base articles** for the fix.
3. Aims to decide whether the ticket can be routed automatically or must be **escalated to a human** when the model is not confident.

## How a ticket flows

```mermaid
flowchart TD
  A["Ticket text"] --> B["classify: predict labels and find closest articles"]
  B -->|"closest article beyond the distance limit"| X["escalate: no close knowledge base article"]
  B -->|"unsure type"| X1["escalate: unsure ticket type"]
  B -->|"confident Problem type"| X2["escalate: problem ticket needs investigation"]
  B -->|"otherwise"| R["resolve: draft fix from top article, suggest queue"]
  R --> P["approval: pause for a human"]
  P -->|"approved"| D1["status: approved"]
  P -->|"rejected"| D2["status: rejected_by_human"]
```

Thresholds live in `configs/thresholds.yaml`: the article distance limit and one
confidence threshold per label. A `null` threshold means that label is never trusted
automatically. Change numbers in the yaml, not in code.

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

Classifier scores are on 74 validation tickets from a frozen split (stratified on queue, seed 42). Training uses 503 tickets. Reworded copies of training tickets were removed from validation and test. The test set has not been used.

### Classifier: TF-IDF + Logistic Regression

| Task | Classes | Accuracy | Macro F1 | Majority baseline |
|---|---|---|---|---|
| Type (Incident, Request, Problem, Change) | 4 | 70.3% | 0.691 | 33.8% |
| Queue (routing team) | 10 | 33.8% | 0.342 | 33.8% |
| Priority (high, medium, low) | 3 | 47.3% | 0.441 | 32.4% |

Setup: TF-IDF (20,000 features, 1 to 2 grams, English stop words) with Logistic Regression (`class_weight="balanced"`). Classes with fewer than 10 tickets are dropped for each label.

The same models score 94.1% (type), 88.2% (queue) and 97.1% (priority) on 34 removed validation copies, which shows how much copies inflate results.

### TF-IDF vs sentence embeddings (same folds)

These numbers come from 5-fold cross-validation before the copies were removed, so they are inflated and only a rough comparison.

| Task | TF-IDF acc / macro F1 | MiniLM embeddings acc / macro F1 |
|---|---|---|
| Type | 81.5% / 0.804 | 73.3% / 0.731 |
| Queue | 59.3% / 0.624 | 47.1% / 0.493 |
| Priority | 61.9% / 0.602 | 47.6% / 0.467 |

TF-IDF scored higher on all three tasks, so the classifier uses TF-IDF. Sentence embeddings are used for knowledge base retrieval, where meaning matters more than exact keywords.

Possible reasons for the embedding result (hypotheses, not tested): `all-MiniLM-L6-v2` reads only about 256 word pieces, so long formal emails are truncated; the labels depend on dataset-specific keywords that TF-IDF picks up; and the training set is small for 384 dimensions.

### Confusion matrices (validation)

![Type confusion matrix](docs/confusion_type.png)
![Queue confusion matrix](docs/confusion_queue.png)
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

The highest class probability is the model's confidence. Thresholds are **per label** and were chosen on 74 validation tickets, with a target of 90% accuracy on at least 20 tickets.

| Label | Threshold | Tickets above it | Accuracy above it | Accuracy on all 74 |
|---|---|---|---|---|
| Type | 0.49 | 25 of 74 | 92.0% (95% lower bound 75.0%) | 70.3% |
| Queue | none | not automated | not applicable | 33.8% |
| Priority | none | not automated | not applicable | 47.3% |

The type threshold is provisional: the sample is small, and it was chosen and measured on the same tickets. Probabilities are not calibrated yet, and the test set has not been used.

Queue and priority are suggestions only. Because queue is never trusted automatically, `needs_human` is always true.

## API

Start the server from the project root (run `python scripts/train_final.py` first so the models exist):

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

38 tests cover the triage function and API, the retrieval cutoffs, the workflow paths (approval, rejection, escalation), the config loader, the frozen split and the paths module.

## Key findings

1. Near-duplicate tickets inflated scores heavily, so they are removed before evaluation.
2. Type is the only label with a confidence threshold. Queue only matches the majority baseline.
3. Every drafted reply needs human approval.

## Limitations

- Small dataset: 719 tickets after cleaning, and some classes have only 14 to 22 tickets.
- The training emails are long and formal. Short tickets get low-confidence predictions and mostly escalate.
- Queue and priority are not accurate enough to automate.
- Validation is small (74 tickets), so the scores and the type threshold are uncertain.
- The knowledge base is synthetic (written for this project), not real documentation.
- Known data issue: the ticket text contains literal `\n` sequences (backslash and n) instead of line breaks, which creates a few junk tokens. Not fixed yet.
- Results come from one dataset, so they say little about other companies' tickets.

## Project structure

```
configs/
  thresholds.yaml        confidence thresholds and the article distance limit
  splits.csv             frozen train, validation and test split
scripts/
  inspect_data.py        download the dataset and print class counts
  prepare_data.py        keep English tickets, remove duplicates and short tickets
  make_splits.py         create the frozen split
  train_baseline.py      first baseline on one 80/20 split, saves models
  train_final.py         train the TF-IDF models on the train split
  evaluate.py            validation scores and confusion matrices
  compare_embeddings.py  TF-IDF vs sentence embeddings
  build_kb.py            build the ChromaDB collection
  eval_retrieval.py      hit rate on hand-written test tickets
  eval_workflow.py       where each ticket ends up, plus article accuracy
  measure_distances.py   article distances for matching and non-matching tickets
  measure_margins.py     gap between the top two articles
  threshold_curve.py     confidence thresholds from validation data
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
python scripts/train_final.py
python scripts/evaluate.py
python scripts/compare_embeddings.py
python scripts/build_kb.py
python scripts/eval_retrieval.py
python scripts/threshold_curve.py type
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
- [x] LangGraph workflow with human approval
- [ ] ServiceNow REST API integration