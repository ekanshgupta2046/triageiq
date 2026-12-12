import joblib
from triageiq.paths import DATA_DIR, MODELS_DIR, PROJECT_ROOT
queue_model = joblib.load(MODELS_DIR / "queue_model.joblib")
priority_model = joblib.load(MODELS_DIR / "priority_model.joblib")

print("queues:", list(queue_model.classes_))
print("priorities:", list(priority_model.classes_))

tickets = [
    "My VPN keeps disconnecting every few minutes and I cannot access the shared drive",
    "I was charged twice for my subscription this month",
    "I forgot my password and need it reset",
    "Dear Support Team, I am writing to report that our VPN connection keeps dropping every few minutes, and we are unable to reach the shared network drive. This is affecting our daily work. Please help us resolve this issue as soon as possible.",
"Dear Customer Support, I noticed that my credit card was charged twice for this month's subscription. Please review the billing records and issue a refund for the duplicate payment.",
]

for text in tickets:
    probs = queue_model.predict_proba([text])[0]
    top3 = sorted(zip(queue_model.classes_, probs), key=lambda x: -x[1])[:3]
    print("\nticket:", text)
    print("queue:", queue_model.predict([text])[0])
    print("top 3:", [(c, round(p, 2)) for c, p in top3])
    print("priority:", priority_model.predict([text])[0])