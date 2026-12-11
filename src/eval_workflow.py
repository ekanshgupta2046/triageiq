from collections import Counter
import workflow
from eval_retrieval import tests
from sample_tickets import UNRELATED


def outcome(text, thread_id):
    result = workflow.run_ticket(text, thread_id)
    if "__interrupt__" in result:
        return "waiting_for_approval"
    return result["status"]


print("tickets that have a matching article:")
print(dict(Counter(outcome(text, "match-" + str(i)) for i, (text, expected) in enumerate(tests))))

print("tickets with no matching article:")
print(dict(Counter(outcome(text, "none-" + str(i)) for i, text in enumerate(UNRELATED))))