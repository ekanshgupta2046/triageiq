from triageiq.retrieval.retrieve import retrieve
from eval_retrieval import tests
from triageiq.evaluation.sample_tickets import UNRELATED,HARD_NEGATIVES,FORMAL_MATCHING,FORMAL_NEGATIVES

matching = sorted(round(retrieve(text, k=1)[0]["distance"], 3) for text, expected in tests)
unrelated = sorted(round(retrieve(text, k=1)[0]["distance"], 3) for text in UNRELATED)

print("top distance for tickets WITH a matching article:")
print(matching)
print()
print("top distance for tickets WITHOUT a matching article:")
print(unrelated)
print()
print("IT tickets with no dedicated article (distance, closest article, ticket):")
for text in HARD_NEGATIVES:
    top = retrieve(text, k=1)[0]
    print(round(top["distance"], 3), top["id"], text)
print()
print("formal tickets WITH a matching article:")
for text in FORMAL_MATCHING:
    top = retrieve(text, k=1)[0]
    print(round(top["distance"], 3), top["id"], text[:60])

print()
print("formal tickets WITHOUT a matching article:")
for text in FORMAL_NEGATIVES:
    top = retrieve(text, k=1)[0]
    print(round(top["distance"], 3), top["id"], text[:60])