"""Tests against the published model (downloaded from the Hugging Face Hub on first run)."""

import pytest

from src.data import LABELS
from src.predict import predict


def test_one_result_per_text():
    assert len(predict(["first text", "second text", "third text"])) == 3


def test_returns_all_six_labels():
    result = predict(["I love this!"])[0]
    assert list(result["emotions"]) == LABELS


def test_probabilities_between_0_and_1():
    for result in predict(["I am so happy today", "मुझे डर लग रहा है", "The train leaves at 6."]):
        assert all(0.0 <= p <= 1.0 for p in result["emotions"].values())


def test_top_is_a_label_or_neutral():
    for result in predict(["What a wonderful surprise!", "The meeting is at 5 pm."]):
        assert result["top"] in LABELS + ["Neutral"]


@pytest.mark.parametrize("bad_input", [[], [""], ["   "]])
def test_empty_input_raises(bad_input):
    with pytest.raises(ValueError):
        predict(bad_input)


def test_single_string_instead_of_list_raises():
    with pytest.raises(TypeError):
        predict("not a list")


@pytest.mark.parametrize("text, emotion", [
    ("I just got the job, I'm so happy!", "joy"),
    ("How dare you lie to me again!", "anger"),
    ("मैं आज बहुत खुश हूँ!", "joy"),
    ("मुझे तुम पर बहुत गुस्सा आ रहा है।", "anger"),
])
def test_clear_emotions_in_english_and_hindi(text, emotion):
    assert predict([text])[0]["top"] == emotion
