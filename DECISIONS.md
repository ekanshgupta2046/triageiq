# Design decisions

TriageIQ is built to assist a service desk agent, and it was measured for how far its predictions can be trusted. It does not automate the service desk. Each entry below gives what was chosen, what was rejected, and the evidence. Full numbers for the Dataset2 evaluation are in `docs/dataset2_report.md`.

## Current behaviour

| Step | Who decides |
|---|---|
| Queue | A human, always |
| Priority | A human, always |
| Type | The model if its confidence is at least 0.49, otherwise a human |
| Draft reply | Written only when a matching article is found and the type is confident. A human approves every draft. |

On the 125 golden tickets this configuration wrote no drafts, and all 125 tickets went to a human. The models are not accurate enough yet to take work off the agent, and the system is built so that it never pretends otherwise.

## Data

### Original data and reproducible cleaning

Source: `lvogelFH/de-en-support-tickets` (CC BY 4.0), 1,000 tickets. Cleaning keeps English tickets: 280 German and 1 French ticket are removed, giving 719 rows. The duplicate and length filters remove none. `langdetect` is seeded (`DetectorFactory.seed = 0`), and running `scripts/prepare_data.py` twice gives an identical `clean.csv`.

The raw data has no missing type, queue or priority values, so no tickets are lost to label filtering. A per-label loader was therefore not built.

### Frozen split with near-duplicates removed

- Stratified on queue, seed 42, 70/15/15: train 503, val 108, test 108.
- Many tickets are reworded copies of each other. A copy in val or test of a training ticket leaks the answer and inflates scores.
- Val tickets with MiniLM cosine similarity of 0.92 or more to a train ticket were removed. Test tickets with the same similarity to a train or kept val ticket were removed too.
- Result: train 503, val 74 (34 removed), test 64 (44 removed). The split is frozen in `configs/splits.csv`.
- Six matched pairs, from 0.925 to 0.993, were read by hand. All were the same ticket reworded. The threshold was chosen on the text, not on model scores.
- Limits: MiniLM reads only about the first 256 tokens, so copies below 0.92 may remain, and copies within the same split are not removed. Val and test are small, so one ticket moves a score by about 1.5 points.
- The test set was used once, at the end, after all choices were final. The script was committed before it ran, and nothing was changed after seeing the result. See "Final test set result" below.

### Golden set

125 synthetic tickets, drafted with AI and labelled with a written guide (`tests/golden/label_guide.md`), including 27 tickets with a matching knowledge-base article and 98 without. It was used to choose data, so its scores are somewhat optimistic. It is used to catch behaviour that val cannot show, such as wrong drafts and wrong articles.

### Second dataset: not used

`Tobi-Bueck/customer-support-tickets` (CC BY-NC 4.0, synthetic, 11,894 English rows after cleaning and removing near-copies) was evaluated for queue, type and priority. None of it is used for training. All three models train on the original 503 tickets.

| Label | Audit result | Decision |
|---|---|---|
| Queue | 100 tickets, 10 per queue, no queue reached 8/10 (best 6/10) | Not used |
| Priority | 50 tickets, 15 matched (about chance for three classes) | Not used |
| Type: Change, Problem | 9/20 and 2/20 | Not used |
| Type: Incident, Request | 20/20 each | Not used. Adding them lowered val macro F1 from 0.691 to 0.616 and did not improve golden. |

Some mixes that included failed labels scored higher on golden, for example queue accuracy of 38.4% against 28.0%. They were still rejected, because a gain from labels that fail an audit cannot be trusted. The CC BY-NC licence is a further limit for any product use.

Limits of the audits: an LLM labelled sampled tickets without seeing the existing labels. A second AI then filled in the check labels and the author reviewed them, so these are not independent human checks, and the priority adjudication step was not blind. The original dataset's labels were not audited to the same standard: only 9 original tickets were reviewed.

## Models

### Classifier: TF-IDF + Logistic Regression

Rejected: MiniLM embeddings with a linear classifier.
Evidence: grouped 5-fold cross-validation on the 503 training tickets (3 seeds, 15 folds). Tickets with MiniLM cosine similarity of 0.92 or more were kept in the same group, so no reworded copy sat in both a training and a test fold. Both feature types got the same C grid (0.1, 1, 10, 100), chosen inside the training folds only. The rule was fixed before running: switch a label to embeddings only if macro F1 rises by at least 0.05 and val is not worse.
Result (macro F1, TF-IDF / embeddings): queue 0.383 / 0.363, type 0.692 / 0.644, priority 0.390 / 0.412. No label reached the 0.05 gain, so TF-IDF stays for all three.
Val (74 tickets) disagreed on type: embeddings 0.751, TF-IDF 0.593. It was not used. It is a difference of about 7 tickets, it points the other way from the 503-ticket cross-validation, and the rule needed both conditions.
Limits: the fold spread (about 0.04 to 0.06) is as large as the gains, and the 15 folds are reshuffles of the same 503 tickets, so they are not independent. The honest reading is no detectable difference, with TF-IDF slightly ahead on type. The gap is much smaller than in the earlier comparison (8 to 14 points). That fits the explanation that reworded copies inflated TF-IDF, but the setup also changed (training tickets only, tuned C), so this is not proven. About 30% of training tickets (149 of 503) have a near-copy.
Kept TF-IDF because it is not worse, and it is faster and easier to explain. The TF-IDF plus embeddings combination was not tried, because embeddings were not ahead on any label.
Re-check when a larger dataset is added.

### Results on the frozen split

TF-IDF + Logistic Regression, trained on 503 tickets, scored on the 74 val tickets.

| Label | Accuracy | Macro F1 | Majority baseline |
|---|---|---|---|
| Queue | 0.338 | 0.342 | 0.338 |
| Priority | 0.473 | 0.441 | 0.324 |
| Type | 0.703 | 0.691 | 0.338 |

Earlier cross-validation scores (queue 0.593, priority 0.619, type 0.815) included reworded copies and overstated performance on unseen tickets. The same models scored much higher on the 34 removed val copies (queue 0.882, priority 0.971, type 0.941), which shows how much the copies inflated them. Queue accuracy equals the majority baseline, so queue is not accurate enough for any automatic routing.

### Results on the golden set

| Label | Accuracy | Macro F1 | Majority baseline |
|---|---|---|---|
| Queue | 0.280 (lenient 0.336) | 0.254 | 0.136 |
| Type | 0.464 | 0.231 | 0.568 |
| Priority | 0.280 | 0.247 | 0.416 |

The majority baseline is the score of always predicting the most common golden class: General Inquiry for queue, Request for type and low for priority. Queue is above its baseline. Type and priority are below theirs, and type macro F1 is only 0.23 with Request recall of 0.21. On golden, these models do not beat a constant guess for type or priority.

## Thresholds and automation

### Thresholds live in `configs/thresholds.yaml`

Rejected: constants inside the code.
Reason: a threshold fits only one model, one dataset and one embedding model. When any of them changes, the number must be chosen again, so it must be easy to edit. Tests check that the code reads the yaml, so a hardcoded number cannot sneak back in.

### Type 0.49. Queue and priority are never automated.

Chosen on the 74 val tickets. Target: 90% accuracy on at least 20 tickets.

- Type at 0.49 covers 25 tickets with 92.0% accuracy. The 95% lower bound is 75.0%.
- Queue and priority did not reach the target, so they are `null` in the yaml and never trusted automatically.
- The earlier values (queue 0.22, type 0.48) were chosen on data that contained reworded copies.

Limits: the threshold was chosen and measured on the same val tickets, so 92.0% is likely optimistic. Only 1 golden ticket cleared 0.49 and it was wrong, so golden gives no confirmation either way. The test set (below) did confirm it on tickets written like the training data.
Re-check after probability calibration is added, and whenever the model or training data changes.

### Final test set result

The 64 test tickets were scored once with the final TF-IDF models trained on the 503 training tickets. Nothing was tuned on them.

| Label | Accuracy | Macro F1 | Majority baseline |
|---|---|---|---|
| Type | 78.1% | 0.724 | 43.8% |
| Queue | 35.9% | 0.373 | 34.4% |
| Priority | 57.8% | 0.553 | 40.6% |

- Type at 0.49: 28 of 64 tickets cleared the threshold and all 28 were right. The 95% lower bound is 87.9%. Val gave 92.0% on 25 tickets (lower bound 75.0%), so the threshold held up on new tickets of the same kind.
- Queue is at chance. 23 of 64 right against 22 of 64 for the majority guess. This matches val and golden, and it is why queue always goes to a human.
- Priority is above its baseline here, but it was 47.3% on val and below a constant guess on golden. With 64 tickets one ticket is 1.6 points, so the swing is within noise. Priority stays human always.

Limits: test tickets come from the same dataset as training, with near-copies of train and val removed. Copies inside the test set were not removed, so type may be slightly flattering. Golden tickets are written differently, and on golden only 1 ticket cleared 0.49 (wrong), so these results do not show that the model transfers to other writing styles. Test is small and the numbers are uncertain.
Decision: no change to any model or threshold. The test result is reported as it is and is not used for further tuning.

## Retrieval

### MiniLM for retrieval

Retrieval uses `all-MiniLM-L6-v2` with ChromaDB over a 15-article knowledge base. It passed 15 of 15 on hand-written tickets, which is too easy a test to tell embedding models apart. On the golden set, the correct article was ranked first for 24 of 27 tickets and in the top 3 for 26 of 27.
Re-check against larger models once the knowledge base is larger and a labelled retrieval test set exists.

### Article distance limit 0.60

Measured on matching, unrelated and hard-negative tickets. The hard negatives (IT tickets with no dedicated article) sat between 0.716 and 0.890, above the limit. Formal-style tickets with no article sat between 0.651 and 0.796, so the limit was lowered from 0.65 to 0.60. On the golden set, 87 of 98 tickets with no matching article were correctly rejected, so 11 still fell under the limit.
Re-check whenever the embedding model or the knowledge base changes, because distances shift with both.

### Wrong but close articles

The distance limit does not catch an article that is close but wrong. The formal locked-out ticket gets kb002 (distance 0.303) instead of kb003 (0.352), a gap of 0.049. A top-two margin rule did not separate cases cleanly on 19 tickets, and with only one wrong example any cut-off would be a guess. Showing both candidates to the approver when the gap is small, and adding hybrid search or reranking, are the planned mitigations. A margin rule should be chosen last, using a larger labelled set.

## Workflow

Every ticket is classified, then either drafted from a knowledge base article or escalated to a human.

A ticket is escalated when any of these is true:

- the ticket type is not confident
- retrieval found no article, or the best article is farther than the distance limit in `configs/thresholds.yaml`
- the best article id is not in the knowledge base file
- the ticket is a confident Problem ticket

Otherwise a draft is written from the best article and the workflow pauses for a human. Every draft needs approval. There is no auto-resolve.

Approval accepts only `True` or `False`. Any other value raises an error and the ticket keeps waiting. A value like "no" must never count as approval.

Rejected drafts and escalated tickets are assigned to the "human review" queue. The model's queue guess is kept only as a hint, because queue accuracy on the test set was at chance.

The route and the escalation reason come from one function, so they cannot disagree.

Known limits:

- Paused tickets are held in memory and are lost when the server restarts.
- The approval step does not check who approves. This needs the database and authentication.
- A wrong but close article is not detected automatically. The approver sees the article and decides.
- The article index and the article file are two copies of the same knowledge base. A guard escalates on a mismatch, but nothing prevents the copies from drifting apart.

### Approval rules

Every drafted reply needs human approval. Tickets with an unsure type escalate with a reason. Confident Problem tickets escalate. A rejection ends the ticket as `rejected_by_human`.

## Known limitations

- The models are weak: queue and priority are at or near chance on val, and type is only moderate. On golden, type and priority score below a constant guess. The design reflects that, with a human deciding queue and priority.
- All training data is synthetic or of unknown origin, and the golden set and the audits involved AI assistance. Results show how the system behaves on this kind of data, not on real service desk tickets.
- Val and test are small, and some classes have only 3 or 4 tickets.
- The 0.49 type threshold rests on val and a small test set (28 tickets above it), both from the same dataset. It was not confirmed on golden.
- A rejected ticket is not yet routed to a human queue.
- Approval decisions are read by truthiness, so any non-empty value counts as approval. The value must be validated before approvals are accepted over an API.
- The distance check appears in both the router and the escalate step, so the reason text could drift from the rule if one changes.

## Learning curve (training tickets only, test set not used)

- Question: does more data help, or are the labels the limit?
- Method: TF-IDF + Logistic Regression trained on 25%, 50%, 75% and 100% of the training tickets inside each cross-validation fold (about 101, 202, 302 and 402 tickets). Nested subsets, same grouped cross-validation as the embeddings comparison (near-copies at cosine 0.92 kept together, 3 seeds, C chosen inside the training folds only, classes under 10 tickets dropped). The 100% point reproduces the earlier TF-IDF grouped CV numbers exactly.
- Rule, fixed before the run: still rising if the mean macro F1 gain from 75% to 100% is at least +0.03 and larger than the spread between the seed-level gains.
- Result (mean macro F1 at 25 / 50 / 75 / 100%): queue 0.299 / 0.357 / 0.386 / 0.383 (gain -0.003), type 0.542 / 0.625 / 0.675 / 0.692 (gain +0.018), priority 0.353 / 0.369 / 0.382 / 0.390 (gain +0.008). All three are flat under the rule.
- Reading: queue and priority stay at a low level and do not respond to more tickets of this kind. Type is not flat from the start, but its gains shrink with each step (+0.083, +0.050, +0.017 per about 100 tickets), so another 100 tickets would likely add under 0.02 (extrapolation).
- Decision: do not collect more tickets of this kind now. Queue and priority stay human only. Type keeps its 0.49 threshold. The queue audits (about 6 in 10 agreement) point to label design as the limit for queue; this curve alone does not prove it.
- Not covered: the curve uses tickets from the same source. It cannot show whether differently written, more realistic tickets would help type on golden (46.4% accuracy, 1 of 125 tickets above 0.49).
- Limits: synthetic or unknown-origin data, small subsets (25% is about 100 tickets), noisy early points, warnings about classes with 2 members at small subsets, no claim about real service desk tickets.