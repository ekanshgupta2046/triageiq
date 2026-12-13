# Decisions

Each entry: what was chosen, what was rejected, and the evidence.

## Classifier: TF-IDF + Logistic Regression
Rejected: MiniLM embeddings with a linear classifier.
Evidence: on 719 tickets, TF-IDF scored higher on all three labels, and it is faster and easier to explain.
Revisit: when a larger ticket dataset is added, since embedding and transformer models often gain more from extra data.

## Thresholds live in configs/thresholds.yaml
Rejected: constants inside the code.
Reason: a threshold only fits one model, one dataset and one embedding model. When any of them change, the number must be re-chosen, so it must be easy to edit. Tests check that the code reads the yaml, so a hardcoded number cannot sneak back in.

## Queue 0.22, type 0.48, priority never automated
Chosen on held-out data from a threshold table, one threshold per label because the labels have different numbers of classes.
Priority accuracy never reached the safe level, so a human always reviews it.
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
Confident Incident or Request tickets finish automatically. Confident Problem tickets escalate. Change tickets and tickets with an unsure type pause for human approval. A rejection ends the ticket as rejected_by_human and is not escalated yet.
Revisit: once real approval and override data exists.

## Open questions
- A rejected ticket goes nowhere. It should probably be routed to a human queue.
- A ticket can finish as auto_resolved while its queue still says "needs human review", because the type check and the queue check are separate. Decide whether auto-resolve should also require a confident queue.
- Approval decisions are read as true or false by truthiness, so any non-empty value counts as approval. Validate the decision value before approvals are accepted over an API.
- The distance check appears in both the router and the escalate step, so the reason text can drift from the rule if one changes. Consider one shared check.