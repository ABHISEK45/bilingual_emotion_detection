"""Load the fine-tuned model once and predict emotions for a list of texts."""

from functools import lru_cache

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data import LABELS, clean_text

MODEL_ID = "Abhisek2018/emotion-eng-hin"
MODEL_REVISION = "aeeb9bdb96637f957907418d93db9acfc4da2fcc"  # pinned so results/metrics.json stays reproducible
THRESHOLD = 0.5


@lru_cache(maxsize=1)
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, revision=MODEL_REVISION).eval()
    return tokenizer, model


def predict(texts, batch_size=32):
    """Return [{"emotions": {label: prob}, "top": label}] per text; "top" is "Neutral" if no prob passes 0.5."""
    if isinstance(texts, str):
        raise TypeError("predict() takes a list of texts")
    if not texts or not all(t.strip() for t in texts):
        raise ValueError("texts must be a non-empty list of non-empty strings")
    texts = [clean_text(t) for t in texts]
    tokenizer, model = load_model()
    results = []
    for i in range(0, len(texts), batch_size):
        batch = tokenizer(texts[i:i + batch_size], truncation=True, max_length=128, padding=True, return_tensors="pt")
        with torch.no_grad():
            probs = torch.sigmoid(model(**batch).logits).tolist()
        for row in probs:
            emotions = dict(zip(LABELS, row))
            top = max(emotions, key=emotions.get)
            results.append({"emotions": emotions, "top": top if emotions[top] >= THRESHOLD else "Neutral"})
    return results
