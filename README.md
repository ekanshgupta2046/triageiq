# TriageIQ

Agentic IT service desk. Classify, retrieve, resolve, escalate.

TriageIQ reads an IT support ticket and does three things:
1. Predicts its **type**, **queue** and **priority**.
2. Retrieves the most relevant **knowledge base articles** for the fix.
3. Escalates to a **human** whenever the model is not confident or no article fits. Queue and priority are always left to a human.

TriageIQ assists a service desk agent. It was measured for how far its predictions can be trusted, and it does not automate the service desk.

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
python scripts/eval_golden.py        # 125 golden tickets: labels, articles and workflow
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
| Golden set evaluation (125 tickets) | Done |
| Second dataset evaluation | Done, not used for training |
| PostgreSQL storage with Alembic migrations | Done |
| Approval endpoint with approver tokens and audit log | Done |

## Results

Classifier scores are on 74 validation tickets from a frozen split (stratified on queue, seed 42). Training uses 503 tickets. Reworded copies of training tickets were removed from validation and test. The test set was used once at the end (see Final test set result below).
Learning curve: more tickets of the same kind would not help queue or priority (both flat). Type shows shrinking returns (+0.018 from the last 100 tickets). See DECISIONS.md.

### Classifier: TF-IDF + Logistic Regression

| Task | Classes | Accuracy | Macro F1 | Majority baseline |
|---|---|---|---|---|
| Type (Incident, Request, Problem, Change) | 4 | 70.3% | 0.691 | 33.8% |
| Queue (routing team) | 10 | 33.8% | 0.342 | 33.8% |
| Priority (high, medium, low) | 3 | 47.3% | 0.441 | 32.4% |

Setup: TF-IDF (20,000 features, 1 to 2 grams, English stop words) with Logistic Regression (`class_weight="balanced"`). Classes with fewer than 10 tickets are dropped for each label.

The same models score 94.1% (type), 88.2% (queue) and 97.1% (priority) on 34 removed validation copies, which shows how much copies inflate results.

### Final test set result (64 tickets)

The test set was scored once, at the end, with the same models and no changes made after seeing the result. The script (`scripts/eval_test.py`) was committed before it ran.

| Task | Accuracy | Macro F1 | Majority baseline |
|---|---|---|---|
| Type | 78.1% | 0.724 | 43.8% |
| Queue | 35.9% | 0.373 | 34.4% |
| Priority | 57.8% | 0.553 | 40.6% |

Type is useful, queue is at chance (one ticket above the majority guess), and priority is above its baseline here but was not on val or golden, so it is not trusted. At the 0.49 type threshold, 28 of 64 tickets were handled and all 28 were right (95% lower bound 87.9%). One ticket moves a score by 1.6 points, copies inside the test set were not removed, and golden tickets, which are written differently, did not confirm the threshold, so treat these as results on tickets like the training data. Results are saved in `results_test.txt`.

### Golden set (125 tickets)

The golden set is 125 synthetic tickets, drafted with AI and labelled with a written guide (`tests/golden/label_guide.md`). It was used to choose data, so its scores are somewhat optimistic. It checks behaviour that validation cannot show, such as wrong articles and wrong drafts.

| Task | Accuracy | Macro F1 | Majority baseline |
|---|---|---|---|
| Type | 46.4% | 0.231 | 56.8% |
| Queue | 28.0% (33.6% lenient) | 0.254 | 13.6% |
| Priority | 28.0% | 0.247 | 41.6% |

Here the majority baseline is always predicting the most common golden class (Request for type, General Inquiry for queue, low for priority). On this set, type and priority score below that constant guess, and Request recall for type is only 0.21. This is why queue and priority always go to a human, and type goes to a human unless the model is confident.

With these models the workflow wrote no drafts on the golden set: all 125 tickets were escalated. Only 1 golden ticket cleared the 0.49 type threshold, and it was wrong, so the golden set does not confirm that threshold. Results are saved in `results_golden.txt`.

### TF-IDF vs sentence embeddings (grouped cross-validation)

5-fold cross-validation on the 503 training tickets, repeated with 3 seeds. Tickets with MiniLM cosine similarity of 0.92 or more are kept in the same group, so reworded copies never sit in both a training and a test fold. Both feature types use the same Logistic Regression and the same C grid, chosen inside the training folds.

| Task | TF-IDF acc / macro F1 | MiniLM embeddings acc / macro F1 |
|---|---|---|
| Type | 73.5% / 0.692 | 67.1% / 0.644 |
| Queue | 45.5% / 0.383 | 40.3% / 0.363 |
| Priority | 42.1% / 0.390 | 43.1% / 0.412 |

The rule was fixed before running: switch to embeddings only if macro F1 rises by at least 0.05 and validation does not get worse. No label met it, so the classifier keeps TF-IDF. The fold-to-fold spread (about 0.04 to 0.06 F1) is as large as the differences, so read this as no detectable difference. On the 74 validation tickets, embeddings scored higher for type (0.751 against 0.593) and lower for priority, and both are small samples. Sentence embeddings are still used for knowledge base retrieval, where meaning matters more than exact keywords.

The earlier comparison (TF-IDF ahead by 8 to 14 points) used cross-validation before copies were grouped. The gap is now much smaller, which fits the idea that reworded copies helped TF-IDF, though the setup also changed. Full numbers are in `results.txt`.

Possible reasons TF-IDF is not behind (hypotheses, not tested): `all-MiniLM-L6-v2` reads only about 256 word pieces, so long formal emails are truncated; the labels depend on dataset-specific keywords that TF-IDF picks up; and the training set is small for 384 dimensions.

### Confusion matrices (validation)

![Type confusion matrix](docs/confusion_type.png)
![Queue confusion matrix](docs/confusion_queue.png)
![Priority confusion matrix](docs/confusion_priority.png)

### Retrieval (ChromaDB + all-MiniLM-L6-v2)

15 synthetic knowledge base articles. On 15 hand-written test tickets, the correct article was ranked first for 15 of 15 and in the top 3 for 15 of 15.

Read this number with care:
- The test set is small (15 tickets, one per article).
- The tickets and articles were written together, so the set is probably easier than real traffic.
- Every test ticket has a matching article, so this set does not test what happens when nothing fits.
- Random guessing already reaches 20% at top 3 with 15 articles.

The golden set is a harder test. 27 of its tickets have a matching article: the correct article was ranked first for 24 of 27 and in the top 3 for 26 of 27. The other 98 have no matching article, and 87 of them were correctly rejected by the distance limit. The golden tickets are also synthetic and were drafted with AI, so this is still easier than real traffic.

### Confidence-based escalation

The highest class probability is the model's confidence. Thresholds are **per label** and were chosen on 74 validation tickets, with a target of 90% accuracy on at least 20 tickets.

| Label | Threshold | Tickets above it | Accuracy above it | Accuracy on all 74 |
|---|---|---|---|---|
| Type | 0.49 | 25 of 74 | 92.0% (95% lower bound 75.0%) | 70.3% |
| Queue | none | not automated | not applicable | 33.8% |
| Priority | none | not automated | not applicable | 47.3% |

The type threshold was chosen and measured on the same val tickets. On the test set, 28 of 64 tickets cleared it and all 28 were right (lower bound 87.9%), but the sample is small and golden did not confirm it. Probabilities are not calibrated yet.

Queue and priority are suggestions only. Because queue is never trusted automatically, `needs_human` is always true.

## PostgreSQL

PostgreSQL stores every `/triage` result (table `tickets`) and the workflow's paused tickets (the `checkpoint` tables). You need Docker Desktop running.

Run these once, from the project root, after installing the packages:

```powershell
Copy-Item .env.example .env
# edit .env and replace change-me with your own password (letters and digits only)
docker compose up -d --wait
docker compose exec db createdb -U triageiq triageiq_test
python scripts/init_db.py
```

If your database already has a `tickets` table from before migrations were added, run `alembic stamp 0001` once before `python scripts/init_db.py`.

`.env` is ignored by Git. `/triage` returns a `status`: `waiting_for_approval` (with a `proposed_resolution`) or `escalated` (with a `reason`). If the database is down it still returns the predictions and logs the error, but `status` is empty because nothing can be approved.

A waiting ticket is decided with `POST /tickets/{record_id}/approval` and the body `{"approved": true}` or `{"approved": false}`. Repeating the same decision is safe. It returns 404 for an unknown ticket, 409 if the ticket is not waiting or has the opposite decision, and 503 if the database is down.

The approval request needs `Authorization: Bearer <token>`. Set `APPROVER_TOKENS=name:token` in `.env` (several pairs are separated by commas). Each decision is recorded in `approval_audit` with the approver's name. The audit row and the workflow state are saved on separate connections, so a failure at the final commit can leave a decision without an audit row. Run `python scripts/init_db.py` after pulling to apply new migrations.

The workflow demo (`python -m triageiq.workflow.graph`) keeps its state in PostgreSQL. It needs the models and the knowledge base to be built first.

## API

Start the server from the project root (run `python scripts/train_final.py` first so the models exist):

```
python -m uvicorn triageiq.api.main:app --reload
```

Then open http://127.0.0.1:8000/docs, or call it from PowerShell:

```
Invoke-RestMethod -Uri http://127.0.0.1:8000/triage -Method Post -ContentType "application/json" -Body '{"text": "I was charged twice for my subscription this month"}'
```

The response contains `queue`, `type` and `priority` with confidences, the `queue_auto` and `type_auto` flags, `needs_human`, the top 3 `suggested_articles`, and `record_id`, the id of the saved row.

It also returns `status`, `reason` and `proposed_resolution`.

<!-- Add the /docs screenshot here once taken: ![API docs](docs/api_docs.png) -->

## Tests

```
python -m pytest -v
```

98 tests cover the triage function and API, the retrieval cutoffs, the workflow paths (approval, rejection, escalation), the config loader, the frozen split, the paths module, and saving to PostgreSQL. The database tests use `triageiq_test` and are skipped if it is not set up or not reachable.

## Key findings

1. Near-duplicate tickets inflated scores heavily, so they are removed before evaluation.
2. Type is the only label with a confidence threshold. Queue only matches the majority baseline.
3. Every drafted reply needs human approval.
4. A second dataset (11,894 synthetic tickets) was tested and rejected: its labels failed a label audit, and the one part that passed did not improve results. See `docs/dataset2_report.md`.
5. On the golden set, type and priority score below a constant guess. The system is built around that: a human decides queue and priority, and type is automated only when the model is confident.

## Limitations

- Small dataset: 719 tickets after cleaning, and some classes have only 14 to 22 tickets.
- The training emails are long and formal. Short tickets get low-confidence predictions and mostly escalate.
- Queue and priority are not accurate enough to automate.
- Validation (74 tickets) and test (64 tickets) are small, so the scores and the type threshold are uncertain.
- The knowledge base and the golden set are synthetic (written for this project, the golden set with AI help), not real tickets or documentation.
- The label audits of the second dataset were AI-assisted, so they are not independent human checks.
- Known data issue: the ticket text contains literal `\n` sequences (backslash and n) instead of line breaks, which creates a few junk tokens. Not fixed yet.
- Results come from one dataset, so they say little about other companies' tickets.

## Project structure

```
configs/
  thresholds.yaml        confidence thresholds, article distance limit, human review queue name
  labels.yaml            allowed label values
  splits.csv             frozen train, validation and test split
migrations/              Alembic schema revisions
scripts/
  inspect_data.py        download the dataset and print class counts
  prepare_data.py        keep English tickets, remove duplicates and short tickets
  make_splits.py         create the frozen split
  train_baseline.py      first baseline on one 80/20 split, saves models
  train_final.py         train the TF-IDF models on the train split
  evaluate.py            validation scores and confusion matrices
  compare_embeddings.py  TF-IDF vs sentence embeddings
  compare_dataset2.py    compare training on the original data with Dataset2 mixes
  create_blind_audit.py  sample tickets for a blind label audit
  create_priority_audit.py  sample tickets for the priority audit
  audit_labels.py        score an LLM blind audit against the existing labels
  build_kb.py            build the ChromaDB collection
  eval_retrieval.py      hit rate on hand-written test tickets
  eval_workflow.py       where each ticket ends up, plus article accuracy
  eval_golden.py         scores on the golden set, writes results_golden.txt
  eval_test.py           one-time scores on the test set, writes results_test.txt
  measure_distances.py   article distances for matching and non-matching tickets
  measure_margins.py     gap between the top two articles
  threshold_curve.py     confidence thresholds from validation data
  predict_test.py        try the saved models on example tickets
  init_db.py             run the migrations and create the checkpoint tables
src/triageiq/
  paths.py               project folder locations
  config.py              loads and checks configs/thresholds.yaml
  triage.py              labels, confidence, escalation flags, suggested articles
  api/main.py            FastAPI app with the /triage endpoint
  api/auth.py            approver tokens for the approval endpoint
  data/                  loading the frozen split, near-copy check, label checks
  retrieval/             knowledge base articles and retrieve()
  workflow/graph.py      LangGraph workflow with human approval
  evaluation/            sample tickets used by the evals and tests
  db/                    database connection, ticket table, saving, checkpointer
tests/                   pytest tests
tests/golden/            golden tickets and the label guide
docs/                    confusion matrix images and the Dataset2 evaluation report
DECISIONS.md             why each design choice was made
results.txt              log of measured results
results_golden.txt       latest golden set results (replaced on every run)
results_test.txt         final test set result (written once)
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
python scripts/eval_golden.py
python scripts/threshold_curve.py type
python -m triageiq.triage
python -m pytest -v
python -m uvicorn triageiq.api.main:app --reload
```

The first run downloads the dataset and the embedding model (about 90 MB). The `data/`, `models/` and `chroma_db/` folders are created locally and are not stored in the repo, so `train_final.py` must be run before the API or the tests.

Then follow the PostgreSQL section above.

## Data

Dataset: lvogelFH/de-en-support-tickets
(https://huggingface.co/datasets/lvogelFH/de-en-support-tickets) on Hugging Face,
licensed CC-BY-4.0.
Changes: kept English tickets only (language detected with langdetect), removed
duplicates and very short tickets, 719 tickets used.

A second dataset, Tobi-Bueck/customer-support-tickets (CC BY-NC 4.0, synthetic), was evaluated and is not used. Models train on the original data only. The evaluation is in `docs/dataset2_report.md`.

## Roadmap

- [x] Data cleaning and baseline classifier
- [x] Cross-validation, ticket type, confusion matrices
- [x] TF-IDF vs embeddings comparison
- [x] Knowledge base and retrieval
- [x] Per-label confidence thresholds (auto-route vs escalate)
- [x] FastAPI endpoint and pytest tests
- [x] Harder retrieval test set, including tickets with no matching article (golden set)
- [x] Second dataset evaluated (not used)
- [ ] Merge or rework the overlapping queues to raise queue coverage
- [x] LangGraph workflow with human approval
- [x] Final evaluation on the test set (run once)