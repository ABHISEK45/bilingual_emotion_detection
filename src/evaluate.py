"""Evaluate the fine-tuned model and a TF-IDF + logistic regression baseline on the BRIGHTER test split.

    python -m src.evaluate

Writes results/metrics.json and prints a markdown table for the README. English has no "disgust"
annotations, so English scores use the 5 annotated labels.
"""

import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from src.data import DATASET_ID, DATASET_REVISION, LABELS, load_data
from src.predict import MODEL_ID, MODEL_REVISION, THRESHOLD, predict


def model_probs(texts):
    return np.array([[p["emotions"][label] for label in LABELS] for p in predict(texts)])


def baseline_probs(train, test):
    """TF-IDF character n-grams + one logistic regression per emotion (one-vs-rest)."""
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    x_train, x_test = vectorizer.fit_transform(train["text"]), vectorizer.transform(test["text"])
    probs = np.zeros((len(test), len(LABELS)))
    for i, label in enumerate(LABELS):
        known = train[label].notna().to_numpy()  # skip English rows for disgust
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        clf.fit(x_train[known], train.loc[known, label].astype(int))
        probs[:, i] = clf.predict_proba(x_test)[:, 1]
    return probs


def scores(df, probs):
    """Macro-, micro- and per-emotion F1 for one language, over the labels annotated for it."""
    labels = [label for label in LABELS if df[label].notna().all()]
    idx = [LABELS.index(label) for label in labels]
    y_true = df[labels].to_numpy().astype(int)
    y_pred = (probs[:, idx] >= THRESHOLD).astype(int)
    per_emotion = f1_score(y_true, y_pred, average=None, zero_division=0)
    return {
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "micro_f1": round(float(f1_score(y_true, y_pred, average="micro", zero_division=0)), 4),
        "per_emotion_f1": {label: round(float(f), 4) for label, f in zip(labels, per_emotion)},
    }


def markdown_table(results):
    rows = ["| Language | Model | Macro-F1 | Micro-F1 | " + " | ".join(LABELS) + " |",
            "|---|---|---|---|" + "---|" * len(LABELS)]
    for lang, name in [("eng", "English"), ("hin", "Hindi")]:
        for system in ["baseline", "model"]:
            r = results[system][lang]
            cells = [str(r["per_emotion_f1"].get(label, "–")) for label in LABELS]
            title = "TF-IDF + LogReg" if system == "baseline" else "XLM-R (fine-tuned)"
            rows.append(f"| {name} | {title} | {r['macro_f1']} | {r['micro_f1']} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def main():
    data = load_data()
    test = data["test"]
    probs = {"model": model_probs(test["text"].tolist()), "baseline": baseline_probs(data["train"], test)}
    results = {
        "dataset": {"id": DATASET_ID, "revision": DATASET_REVISION, "split": "test (Track A)",
                    "rows": test["lang"].value_counts().to_dict()},
        "model_info": {"id": MODEL_ID, "revision": MODEL_REVISION, "threshold": THRESHOLD},
    }
    for system, p in probs.items():
        results[system] = {}
        for lang in ["eng", "hin"]:
            mask = (test["lang"] == lang).to_numpy()
            results[system][lang] = scores(test[mask], p[mask])
    Path("results").mkdir(exist_ok=True)
    Path("results/metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(markdown_table(results))


if __name__ == "__main__":
    main()
