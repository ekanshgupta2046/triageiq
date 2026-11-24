# TriageIQ

Agentic IT service desk. Classify, retrieve, resolve, escalate.

TriageIQ reads an IT support ticket and does three things:
1. Predicts its **type**, **queue** and **priority**.
2. Retrieves the most relevant **knowledge base articles** for the fix.
3. (In progress) Decides whether to resolve the ticket automatically or **escalate it to a human** when the model is not confident.

## Status

| Component | Status |
|---|---|
| Ticket classifier (type, queue, priority) | Done |
| Comparison: TF-IDF vs sentence embeddings | Done |
| Knowledge base retrieval (ChromaDB) | Done |
| Confidence threshold for escalation | In progress |
| FastAPI endpoint | In progress |
| LangGraph agent workflow (triage, resolver, escalation) | Planned |
| ServiceNow REST API integration | Planned |

## Results

All classifier numbers are 5-fold stratified cross-validation (`shuffle=True`, `random_state=42`) on 719 cleaned English tickets. The majority baseline is the score you get by always guessing the most common class.

### Classifier: TF-IDF + Logistic Regression

| Task | Classes | CV accuracy | CV macro F1 | Majority baseline |
|---|---|---|---|---|
| Type (Incident, Request, Problem, Change) | 4 | 81.5% (+/- 4.3) | 0.804 (+/- 0.049) | 43.8% |
| Queue (routing team) | 10 | 59.3% (+/- 2.0) | 0.624 (+/- 0.025) | 31.3% |
| Priority (high, medium, low) | 3 | 61.9% (+/- 2.6) | 0.602 (+/- 0.035) | 41.5% |

Setup: TF-IDF (20,000 features, 1 to 2 grams, English stop words) with Logistic Regression (`class_weight="balanced"`). Classes with fewer than 10 tickets are dropped for each label. A single 80/20 split on Day 1 gave similar numbers (queue accuracy 56.9%, priority 62.5%), so the cross-validated results are not a lucky split.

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

## Key findings

1. A simple TF-IDF model beat sentence embeddings on every classification task here. A more complex method is not automatically better on a small dataset.
2. Ticket type is the easiest label (81.5%). Queue and priority are harder because the queues overlap and priority depends on tone.
3. The model is confident on long, formal tickets and unsure on short, informal ones. This is why escalation to a human when confidence is low is part of the design.

## Limitations

- Small dataset: 719 tickets after cleaning, and some classes have only 14 to 22 tickets.
- The training emails are long and formal. Short tickets get low-confidence predictions.
- The queues Technical Support, IT Support and Product Support overlap, which caps queue accuracy.
- The knowledge base is synthetic (written for this project), not real documentation.
- Results come from cross-validation on one dataset, so they say little about other companies' tickets.

## Project structure

```
src/
  inspect_data.py        download the dataset and print class counts
  prepare_data.py        keep English tickets, remove duplicates and short tickets
  train_baseline.py      first baseline on one 80/20 split, saves models
  evaluate.py            5-fold cross-validation and confusion matrices
  compare_embeddings.py  TF-IDF vs sentence embeddings
  kb_articles.py         the 15 synthetic knowledge base articles
  build_kb.py            build the ChromaDB collection
  retrieve.py            retrieve the top k articles for a ticket
  eval_retrieval.py      hit rate on hand-written test tickets
  predict_test.py        try the saved models on example tickets
docs/                    confusion matrix images
results.txt              log of measured results
```

## Setup and run

Requires Python 3.10 to 3.12 and [uv](https://docs.astral.sh/uv/).

```
uv venv
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

Run in this order:

```
python src/inspect_data.py
python src/prepare_data.py
python src/train_baseline.py
python src/evaluate.py
python src/compare_embeddings.py
python src/build_kb.py
python src/eval_retrieval.py
```

The first run downloads the dataset and the embedding model (about 90 MB). The `data/`, `models/` and `chroma_db/` folders are created locally and are not stored in the repo.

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
- [ ] Confidence threshold (auto-route vs escalate)
- [ ] FastAPI endpoint and pytest tests
- [ ] LangGraph workflow with triage, resolver and escalation agents and human approval
- [ ] ServiceNow REST API integration
- [ ] Harder retrieval test set, including tickets with no matching article
