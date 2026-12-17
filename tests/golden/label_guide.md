# Label guide for the golden ticket set

Label from the ticket text only. Write the answer before running any model.

## Columns

`id,text,queue,queue_alt,type,priority,article_id`

## Type

| Type | Use when |
|---|---|
| Incident | Something that worked is now broken for someone |
| Request | Someone asks for something: access, information, refund, equipment |
| Problem | A repeating or wider fault where the cause needs investigation |
| Change | A planned change to a system: upgrade, migration, configuration |

Tie break: one failure is an Incident. "Keeps happening", "many users" or "find the cause" makes it a Problem.

## Priority

| Priority | Use when |
|---|---|
| high | Work is blocked, many users are affected, or there is a security, money or data risk |
| medium | Work is slowed or there is a workaround |
| low | A question or wish with no time pressure |

Judge by impact, not by words like "urgent".

## Queue

| Queue | Use for |
|---|---|
| IT Support | Staff accounts, passwords, network, devices, printers, internal access |
| Technical Support | Technical faults in the company's service or platform, as reported by a customer |
| Product Support | How a product or its features work, and product bugs |
| Customer Service | Account or service questions and complaints that are not technical |
| Billing and Payments | Charges, invoices, payment methods |
| Returns and Exchanges | Sending back or swapping a purchased item |
| Sales and Pre-Sales | Pricing, quotes and features before buying |
| Service Outages and Maintenance | A whole service down, or planned downtime |
| Human Resources | Payroll, leave, hiring, employee records |
| General Inquiry | Fits none of the above |

Tie breaks:
- A refund for a wrong charge is Billing and Payments. A refund for a returned item is Returns and Exchanges.
- One user who cannot connect is IT Support or Technical Support. Everyone affected is Service Outages and Maintenance.
- If two queues are both reasonable, put the better one in `queue` and the other in `queue_alt`. Otherwise leave `queue_alt` empty.

## Article

Give an article id only if following that article would really help. Otherwise write `none`.

## When unsure

Pick the best answer using the rules above. If the rules do not cover it, add a rule here, then recheck earlier tickets.

## Mix to aim for (about 120 tickets)

- At least 8 tickets for each queue.
- About 40 short and messy, about 30 long and formal, the rest in between.
- At least 20 with article `none`.
- Include the locked-out ticket whose correct article is kb003.
- Do not copy or reword tickets from the dataset.