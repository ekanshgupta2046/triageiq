# Decisions

Each entry: what was chosen, what was rejected, and the evidence.

## Classifier: TF-IDF + Logistic Regression
Rejected: MiniLM embeddings with a linear classifier.
Evidence: on 719 tickets, TF-IDF scored higher on all three labels, and it is faster and easier to explain.
Caveat: this comparison used cross-validation before near-duplicates were removed, so it has not been confirmed on the frozen split.
Revisit: when a larger ticket dataset is added, since embedding and transformer models often gain more from extra data.

## Thresholds live in configs/thresholds.yaml
Rejected: constants inside the code.
Reason: a threshold only fits one model, one dataset and one embedding model. When any of them change, the number must be re-chosen, so it must be easy to edit. Tests check that the code reads the yaml, so a hardcoded number cannot sneak back in.

## Type 0.49, queue and priority never automated
Chosen on the 74 val tickets of the frozen split. Target: 90% accuracy on at least 20 tickets.
Type at 0.49 covers 25 tickets with 92.0% accuracy. The 95% lower bound is 75.0%, so the value is provisional.
Queue and priority did not reach the target, so they are null in the yaml and never trusted automatically.
The earlier values (queue 0.22, type 0.48) were chosen on data that contained reworded copies.
The threshold was chosen and measured on the same val tickets, so 92.0% is likely optimistic. The test set is unused.
Revisit: after probability calibration is added, and whenever the model or training data changes.

## Article distance limit 0.60
Measured on matching, unrelated and hard-negative tickets. The hard negatives sat between 0.716 and 0.890, above the limit.
Revisit: whenever the embedding model or the knowledge base changes, because distances shift with both.

## MiniLM kept for retrieval, for now
Retrieval passed 15 of 15 on a 15-article knowledge base, so that test cannot tell embedding models apart.
Revisit: once the knowledge base is larger and a labelled retrieval test set exists, compare MiniLM against larger models on hit rate, ranking quality and speed.

## Missing labels were checked, none found
The raw data has no missing values in type, queue or priority, so no tickets are lost to label filtering. The tickets removed during cleaning (1,000 down to 719) come from the language, duplicate and length filters. Revisit when a second dataset is added, since it may have missing labels.

## Distance limit does not catch wrong-but-close articles
The formal locked-out ticket gets kb002 (distance 0.303) instead of kb003 (0.352), a gap of 0.049.
A top-two margin rule did not separate cases cleanly on 19 tickets: one correct ticket had a gap of 0.011. With only one wrong example, any cut-off would be a guess.
Next steps: check whether kb002 and kb003 overlap in wording, add hybrid search and reranking, show both candidates to the approver when the gap is small, and choose a margin rule last using a larger labelled set.

## Approval rules
Every drafted reply needs human approval, because the queue prediction cannot be trusted yet. Tickets with an unsure type escalate with a reason. Confident Problem tickets escalate. A rejection ends the ticket as rejected_by_human and is not escalated yet.
Revisit: once real approval and override data exists.

## Open questions
- A rejected ticket goes nowhere. It should probably be routed to a human queue.
- Approval decisions are read as true or false by truthiness, so any non-empty value counts as approval. Validate the decision value before approvals are accepted over an API.
- The distance check appears in both the router and the escalate step, so the reason text can drift from the rule if one changes. Consider one shared check.

## Reproducible cleaning

`langdetect` is seeded (`DetectorFactory.seed = 0`). Re-running `scripts/prepare_data.py` twice gave a `clean.csv` identical to the previous one. It has 719 rows: 280 German and 1 French tickets are removed from 1,000, and the duplicate and length filters remove none.

## Frozen split with near-duplicates removed

- Stratified on queue, seed 42, 70/15/15: train 503, val 108, test 108.
- Many tickets are reworded copies of each other. A copy in val or test of a training ticket leaks the answer and inflates scores.
- Removed val tickets with MiniLM cosine similarity of 0.92 or more to a train ticket, and test tickets with the same similarity to a train or kept val ticket.
- Result: train 503, val 74 (34 removed), test 64 (44 removed).
- Checked six matched pairs by reading them, spread from 0.925 to 0.993. All were the same ticket reworded. The threshold was chosen on the text, not on model scores.
- Limits: MiniLM reads only about the first 256 tokens. Copies scoring below 0.92 may remain. Copies within the same split are not removed.
- Val and test are small, so one ticket moves a score by about 1.5 points.

## Baseline on the frozen split

- TF-IDF and logistic regression, trained on 503 tickets, scored on 74 val tickets.
- queue: accuracy 0.338, macro F1 0.342 (majority baseline 0.338).
- priority: accuracy 0.473, macro F1 0.441 (majority baseline 0.324).
- type: accuracy 0.703, macro F1 0.691 (majority baseline 0.338).
- The same models on the 34 removed val copies: queue 0.882, priority 0.971, type 0.941.
- Earlier cross-validation scores (queue 0.593, priority 0.619, type 0.815) included copies and overstated performance on unseen tickets.
- Queue is not accurate enough for automatic routing yet.

## Second dataset

`Tobi-Bueck/customer-support-tickets`, licence CC BY-NC 4.0 (non-commercial). 11,894 English rows after cleaning and removing near-copies of val, test and golden tickets. Only labels that pass an audit are used for training. All three audits are rough screens on small samples. The original dataset's labels have not been audited in the same way.

## Dataset2 type: Incident and Request only

80 tickets, 20 per type. An LLM labelled them without seeing the existing labels. 38 were checked: 28 disagreements and 10 random agreements (9 of 10 matched). A type is kept at 80% agreement or more.

- Incident 20/20, keep
- Request 20/20, keep
- Change 9/20, drop
- Problem 2/20, drop

AI help in the checks: a second AI filled the check labels and I reviewed them. This is not an independent human check, so treat the results as AI-assisted.


## Dataset2 queue: not used

100 tickets, 10 per original queue, labelled blind by an LLM using the label guide. Checked all 80 disagreements and 10 random agreements (9 of 10 matched). A queue passes at 8/10. None passed.

- Billing and Payments 6, Technical Support 6
- IT Support 3
- General Inquiry 2, Service Outages and Maintenance 2
- Human Resources 1, Product Support 1
- Customer Service 0, Returns and Exchanges 0, Sales and Pre-Sales 0

Adding Dataset2 queue labels had raised golden accuracy from 28.0% to 38.4% (val fell from 33.8% to 31.1%). The labels are still excluded because they failed the audit.

AI help in the checks: a second AI filled the check labels and I reviewed them. This is not an independent human check, so treat the results as AI-assisted.


## Dataset2 priority: not used

50 tickets audited. 15 matched the final decisions, about chance level for three classes. Limit: the adjudication step was not blind.