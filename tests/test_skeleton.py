from src.data import LABELS
from src.predict import THRESHOLD


def test_six_labels():
    assert LABELS == ["anger", "disgust", "fear", "joy", "sadness", "surprise"]


def test_threshold():
    assert 0 < THRESHOLD < 1
