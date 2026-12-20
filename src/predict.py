"""Load the fine-tuned model once and predict emotions for a list of texts."""

from src.data import LABELS

THRESHOLD = 0.5


def predict(texts):
    """Return [{"emotions": {label: prob}, "top": label}] per text. Implemented in Phase 5."""
    raise NotImplementedError
