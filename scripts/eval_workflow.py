from collections import Counter
from triageiq.retrieval.retrieve import retrieve
from triageiq.workflow import graph as workflow
from eval_retrieval import tests
from triageiq.evaluation.sample_tickets import UNRELATED, FORMAL_MATCHING, FORMAL_EXPECTED

def outcome(text, thread_id):
    result = workflow.run_ticket(text, thread_id)
    if "__interrupt__" in result:
        return "waiting_for_approval"
    return result["status"]

print("tickets that have a matching article:")
print(dict(Counter(outcome(text, "match-" + str(i)) for i, (text, expected) in enumerate(tests))))
print("formal tickets that have a matching article:")
print(dict(Counter(outcome(text, "formal-" + str(i)) for i, text in enumerate(FORMAL_MATCHING))))

right = 0
for text, expected in zip(FORMAL_MATCHING, FORMAL_EXPECTED):
    got = retrieve(text, k=1)[0]["id"]
    if got == expected:
        right += 1
    else:
        print("   wrong article:", text[:60], "| expected", expected, "| got", got)
print("right article found:", right, "of", len(FORMAL_MATCHING))

print("tickets with no matching article:")
print(dict(Counter(outcome(text, "none-" + str(i)) for i, text in enumerate(UNRELATED))))