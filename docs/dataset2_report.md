# Dataset2 evaluation: why it was not used for training

## Summary

TriageIQ trains on the original 503 tickets. A second dataset (Dataset2, 11,894 cleaned English tickets) was tested to see whether more data would improve the queue, type and priority models. It was not adopted.

- Its queue and priority labels did not pass a label audit.
- Its Change and Problem type labels did not pass either.
- Its Incident and Request type labels passed, but adding them lowered validation macro F1 and did not improve the golden set.

## Dataset

- Source: `Tobi-Bueck/customer-support-tickets` on Hugging Face
- Licence: CC BY-NC 4.0 (non-commercial), which is a further limit for any product use
- Synthetic data. Label names match `configs/labels.yaml`.

| Step | Rows |
|---|---|
| Downloaded | 20,000 |
| English | 11,923 |
| After cleaning | 11,895 |
| After removing near-copies of val, test and golden | 11,894 |

## How it was evaluated

- **Model:** TF-IDF + Logistic Regression. "Old" means the original 503 training tickets. "All" means the original plus all of Dataset2 (12,397 tickets).
- **Val:** 74 original tickets from the frozen split.
- **Golden:** 125 synthetic tickets drafted with AI and labelled with a written label guide. It was used to choose data, so its scores are a bit optimistic.
- **Test:** 64 tickets. Not used.

## Training comparison

### Queue

| Training data | Val accuracy | Val macro F1 | Golden accuracy | Golden macro F1 |
|---|---|---|---|---|
| Old | 33.8% | 0.342 | 28.0% | 0.254 |
| All | 31.1% | 0.342 | 38.4% | 0.324 |

The majority baseline is 33.8% on val and 13.6% on golden (always predicting General Inquiry, 17 of 125 tickets).

### Type

| Training data | Train size | Val accuracy | Val macro F1 | Golden accuracy | Golden macro F1 |
|---|---|---|---|---|---|
| Old | 503 | 70.3% | 0.691 | 46.4% | 0.231 |
| All | 12,397 | 74.3% | 0.732 | 36.0% | 0.299 |
| Old + Incident and Request | 8,626 | 63.5% | 0.616 | 48.0% | 0.225 |

A run of "all without Problem" gave 70.3% val accuracy and 51.2% golden accuracy.

Recall per class:

| Set | Class (tickets) | Old | All | Old + Incident and Request |
|---|---|---|---|---|
| Val | Change (4) | 1.00 | 1.00 | 0.75 |
| Val | Incident (25) | 0.96 | 0.84 | 0.64 |
| Val | Problem (24) | 0.21 | 0.50 | 0.54 |
| Val | Request (21) | 0.90 | 0.86 | 0.71 |
| Golden | Change (4) | 0.00 | 0.50 | 0.00 |
| Golden | Incident (47) | 0.91 | 0.62 | 1.00 |
| Golden | Problem (3) | 0.00 | 0.33 | 0.00 |
| Golden | Request (71) | 0.21 | 0.18 | 0.18 |

How to read the golden type numbers: the most common golden type is Request (71 of 125 tickets), so always predicting Request would score 56.8%. The original-data model scores 46.4%, which is below that. Macro F1 is only 0.231 and Request recall is 0.21: the model finds most Incident tickets (recall 0.91) but misses most Request tickets.

### Priority

| Training data | Val accuracy | Val macro F1 | Golden accuracy | Golden macro F1 |
|---|---|---|---|---|
| Old | 47.3% | 0.441 | 28.0% | 0.247 |
| All | 44.6% | 0.430 | 32.0% | 0.322 |

On golden, the most common priority is low (52 of 125 tickets), so always predicting low would score 41.6%. Both rows are below that.
## Label audits

### Method

Tickets were sampled from Dataset2. An LLM labelled each one without seeing the existing label. The disagreements, plus a random sample of the agreements, were then checked. A second AI filled in the check labels and the author reviewed them, so these are not independent human checks. The priority adjudication step was not blind. All audits are small screens. The audit files are kept locally and are not committed. The scripts that made them are in `scripts/`.

### Type: 80 tickets, 20 per type

The LLM agreed with the existing label on 52 of 80 and disagreed on 28. All 28 disagreements and 10 random agreements were checked (9 of 10 matched the LLM). The table counts agreement after review. The 42 unchecked agreements are assumed correct, and the 9 of 10 sample suggests a few may be wrong, so the Incident and Request results could be slightly optimistic. A type passes at 80%.

| Type | Agreement | Result |
|---|---|---|
| Incident | 20/20 | pass |
| Request | 20/20 | pass |
| Change | 9/20 | fail |
| Problem | 2/20 | fail |

### Queue: 100 tickets, 10 per original queue

The LLM agreed with the existing label on 20 of 100 and disagreed on 80. Of the 80 disagreements, 79 were checked, plus 10 of the 20 agreements (9 of 10 matched the LLM). The table counts agreement after review. A queue passes at 8/10.

| Queue | Agreement |
|---|---|
| Billing and Payments | 6/10 |
| Technical Support | 6/10 |
| IT Support | 3/10 |
| General Inquiry | 2/10 |
| Service Outages and Maintenance | 2/10 |
| Human Resources | 1/10 |
| Product Support | 1/10 |
| Customer Service | 0/10 |
| Returns and Exchanges | 0/10 |
| Sales and Pre-Sales | 0/10 |

No queue passed.

### Priority: 50 tickets

15 of 50 matched the final decisions, which is about chance for three classes.

### Original labels

The original dataset's labels were not audited to the same standard. A first audit of 30 tickets included only 9 original tickets. On those, reviewed type matched the existing type for 8 of 9 original tickets and 20 of 21 Dataset2 tickets, and reviewed priority matched for 6 of 9 original and 4 of 21 Dataset2 tickets. Nine tickets is too few to judge the original labels, so the priority comparison is only a hint.

## Decision for each label

| Label | Decision | Reason |
|---|---|---|
| Queue | Not used | All 10 queues failed the audit |
| Priority | Not used | Failed the audit |
| Type: Change, Problem | Not used | Failed the audit |
| Type: Incident, Request | Not used | Passed the audit, but val macro F1 fell (0.691 to 0.616) and golden did not improve |

Some mixes that included unaudited or failed labels scored higher than the original data on golden (for example macro F1 for all three labels with all of Dataset2). They were still rejected, because the labels did not pass the audit.

## Effect on the workflow

A trial retraining with Dataset2 (all queue rows, type without Problem, original priority) produced 22 drafted replies on golden, 11 of them with the wrong article. Models trained on the original data drafted no replies on golden, and all 125 tickets went to a human. The trial models were dropped.

## Other data considered

- Florianópolis IT support tickets: 2,229 real tickets, several languages, seven categories, CC BY 4.0
- Kaggle IT Service Ticket Classification: 47,837 tickets, topic label only, CC0

Neither has type, priority and queue labels together, so neither can simply be added. Either could be used later as a separate experiment with its own split, duplicate check and label check.

## Limitations

- Val and golden are small, and some classes have only 3 or 4 tickets.
- Queue accuracy on val with the original data equals the majority baseline, so queue stays under human control.
- Both the audits and the golden set involved AI assistance, and the training data is synthetic. Results show how the system behaves on this kind of data, not on real service desk tickets.