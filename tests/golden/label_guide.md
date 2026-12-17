# TriageIQ Label Guide: Golden Set v1

This guide defines how tickets are labelled in `tickets.csv`. Apply the rules consistently and use the ticket text as the primary evidence. Do not infer impact, urgency, ownership, or technical details that the ticket does not state.

## Dataset schema

`tickets.csv` uses these seven columns, in this order:

`id,text,queue,queue_alt,type,priority,article_id`

- `id`: stable ticket identifier.
- `text`: original ticket wording.
- `queue`: primary team responsible for handling the ticket.
- `queue_alt`: optional second plausible queue; leave empty when there is no genuine ambiguity.
- `type`: Incident, Request, Problem, or Change.
- `priority`: low, medium, or high.
- `article_id`: relevant knowledge-base article ID, or `none`.

## 1. Ticket type

| Label | Apply when | Example reasoning |
|---|---|---|
| **Incident** | Something that was working or available is now broken, degraded, or inaccessible. | A user cannot log in; an API returns errors. |
| **Request** | The person asks for access, information, an item, an account action, or a standard service. | Asking for a password reset, a quote, or a copy of an invoice. |
| **Problem** | The main request is to investigate the underlying cause of a recurring or wider pattern of incidents. | The same sync failure has recurred for several nights and the cause is requested. |
| **Change** | The ticket proposes or requests a planned modification to a system or service. | A scheduled upgrade, migration, configuration change, or maintenance window. |

**Type tie-breakers**
- If service restoration is the immediate need, use **Incident**, even if multiple users are affected.
- Use **Problem** when the central ask is root-cause investigation of a recurring issue, rather than simply restoring service.
- Use **Change** for planned modifications, not for an unexpected failure that happened after a release. The failure itself is an Incident; investigating a recurring pattern may be a Problem.
- Use **Request** for routine information or fulfilment when nothing is reported broken.

## 2. Priority

Priority reflects the impact described in the ticket, not the emotional wording or the presence of words such as “urgent”, “ASAP”, or multiple exclamation marks.

| Label | Apply when |
|---|---|
| **high** | Work or a critical service is blocked; many users/customers are affected; or there is a credible security, financial, privacy, or data-integrity risk requiring prompt attention. |
| **medium** | Work is degraded or delayed, but a workaround exists, the impact is limited, or the issue is not a complete blocker. |
| **low** | General questions, routine requests, or non-urgent changes with no stated immediate operational impact. |

**Priority tie-breakers**
- Use the impact explicitly described. Do not assume a whole team or business is blocked from one person's problem.
- A security or possible data-exposure report is high when the ticket describes a credible risk, even if no damage is confirmed.
- A financial discrepancy involving an actual duplicate charge can be high when money is at risk; a general billing question is usually low.
- If impact is unclear, choose the lower defensible priority rather than inventing severity.

## 3. Queue (primary ownership)

Choose the team that should own the next action, based on the affected service and the person reporting the issue.

| Queue | Route here for |
|---|---|
| **IT Support** | Employees' own accounts, passwords, devices, office network/Wi-Fi, printers, internal tools, shared drives, and staff access. |
| **Technical Support** | Customer-facing technical failures in the company's hosted service or platform, including API errors, integrations, and technical connectivity to the service. |
| **Product Support** | Product usage questions, feature explanations, configuration guidance, and product behaviour/bugs where the issue is specifically about a product feature. |
| **Customer Service** | Non-technical customer account/service questions, order-status follow-ups, complaints, and general service administration. |
| **Billing and Payments** | Charges, duplicate transactions, invoices, payment methods, subscription billing, and refunds for incorrect charges. |
| **Returns and Exchanges** | Returning, replacing, or exchanging a purchased item, including refunds resulting from a returned item. |
| **Sales and Pre-Sales** | Prospective customers asking about pricing, quotes, licensing, plan features, or purchase decisions. |
| **Service Outages and Maintenance** | A company-wide or multi-customer service outage, service-wide degradation, status updates, and planned platform maintenance. |
| **Human Resources** | Employee payroll, leave, hiring, benefits, employment records, and other HR processes. |
| **General Inquiry** | General company information or requests that do not fit another defined queue. |

**Queue decision rules**
1. For an employee's own device, login, office network, printer, or internal access issue, choose **IT Support**.
2. For a customer-facing technical failure in the company's service (for example, API errors or broken integrations), choose **Technical Support**.
3. For a product feature/how-to question or feature-specific product bug, choose **Product Support**.
4. If the same service is unavailable for many customers or across the platform, choose **Service Outages and Maintenance** rather than an individual technical queue.
5. A refund for an incorrect charge belongs to **Billing and Payments**. A refund because an item is being returned belongs to **Returns and Exchanges**.
6. Use **queue_alt** only when a second queue is genuinely defensible from the ticket text. It is not a list of teams that might be consulted later. Leave it blank otherwise.
7. A specialist handoff (for example, Security) does not automatically change the primary queue when that specialist is not one of the defined queues. Record the operational handoff in documentation/workflow rather than inventing a new label.

8. If the text does not say which system or what failed, use **General Inquiry** and `none`, and set priority from the impact the text states.

## 4. Knowledge-base article (`article_id`)

Assign an article only when its instructions are meaningfully useful for the specific ticket. A shared keyword or broad topic is not enough.

- Use the exact article ID (`kb001`–`kb015`) when the article provides relevant next steps.
- Use `none` when no supplied article gives actionable help, or when the match is too weak/uncertain.
- Do not choose an article merely because it belongs to the same queue.
- Article ownership and ticket routing are separate concepts: an article may be useful even if its listed owner queue differs from the ticket's primary queue. Keep the ticket queue based on the routing rules above; handle ownership/handoff mismatches separately.
- The locked-account scenario must map to **kb003** (account locked after failed logins), not **kb002** (forgotten password).

## 5. Consistency and review

- Label from the ticket text; do not use model predictions to decide the gold label.
- When a case is ambiguous, apply the tie-break rules and document any genuinely unresolved issue for review.
- If a new recurring ambiguity appears, add a rule here and re-check earlier tickets that could be affected.
- Keep synthetic/original provenance in a separate metadata file; do not add it as a model feature.
- Preserve the seven-column CSV schema. Any audit notes, provenance, or reviewer comments belong in separate files.

## 6. Golden Set v1 scope and limitations

This is a controlled development benchmark, not a representative production dataset. It contains 125 synthetic tickets: 12 per queue, except General Inquiry, which has 17 because it includes 5 vague tickets. None are real user tickets. The first 21 were AI-drafted and then reviewed.

Known gaps: most tickets have no matching article, so the set says little about retrieval, and it has only 5 vague tickets.

Before reporting final model performance:
- Keep training, validation, and test data separate.
- Do not evaluate on tickets used to train the model.
- Prevent near-duplicate or templated tickets from leaking across splits.
- Report that the tickets are synthetic whenever you report a score.
- Treat the labels and article mappings as reviewed development labels, not proof of production-level accuracy.