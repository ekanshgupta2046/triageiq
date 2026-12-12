import joblib
from triageiq.retrieval.retrieve import retrieve
from triageiq.config import load_thresholds

# Chosen in Block 7 on held-out data. Thresholds are per label because the
# models have different numbers of classes (queue 10, type 4), so a confident
# prediction looks different for each.
THRESHOLDS = load_thresholds()["thresholds"]

queue_model = joblib.load("models/queue_final.joblib")
priority_model = joblib.load("models/priority_final.joblib")
type_model = joblib.load("models/type_final.joblib")


def predict_label(model, text):
    probs = model.predict_proba([text])[0]
    best = probs.argmax()
    return str(model.classes_[best]), float(probs[best])


def triage_ticket(text):
    queue, queue_conf = predict_label(queue_model, text)
    priority, priority_conf = predict_label(priority_model, text)
    ticket_type, type_conf = predict_label(type_model, text)

    queue_auto = queue_conf >= THRESHOLDS["queue"]
    type_auto = type_conf >= THRESHOLDS["type"]

    return {
        "queue": queue,
        "queue_confidence": round(queue_conf, 3),
        "queue_auto": queue_auto,
        "type": ticket_type,
        "type_confidence": round(type_conf, 3),
        "type_auto": type_auto,
        "priority": priority,
        "priority_confidence": round(priority_conf, 3),
        "priority_note": "suggestion only, a human confirms priority",
        "needs_human": not queue_auto,
        "suggested_articles": retrieve(text, k=3),
    }


if __name__ == "__main__":
    for t in [
        "My VPN keeps disconnecting every few minutes",
        "I was charged twice for my subscription this month",
        "I forgot my password and need it reset",
    ]:
        print(t)
        print(triage_ticket(t))
        print()