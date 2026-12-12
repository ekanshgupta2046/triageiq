from triageiq.retrieval.retrieve import retrieve
from eval_retrieval import tests
from triageiq.evaluation.sample_tickets import FORMAL_MATCHING, FORMAL_EXPECTED

rows = list(tests) + list(zip(FORMAL_MATCHING, FORMAL_EXPECTED))
results = []
for text, expected in rows:
    top = retrieve(text, k=2)
    gap = top[1]["distance"] - top[0]["distance"]
    verdict = "ok " if top[0]["id"] == expected else "BAD"
    results.append((gap, verdict, expected, top[0]["id"], text[:50]))

for gap, verdict, expected, got, text in sorted(results):
    print(verdict, round(gap, 3), "expected", expected, "got", got, "|", text)