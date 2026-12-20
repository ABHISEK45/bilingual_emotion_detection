"""Load the BRIGHTER dataset (SemEval-2025 Task 11, Track A), English + Hindi, with light cleaning."""

import re

import pandas as pd
from datasets import load_dataset

DATASET_ID = "brighter-dataset/BRIGHTER-emotion-categories"
DATASET_REVISION = "419566ac8f46f951b51584be36c13e5363008144"  # pinned for reproducible results
LABELS = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
LANGUAGES = ["eng", "hin"]
SPLITS = ["train", "dev", "test"]

URL_RE = re.compile(r"https?://\S+|www\.\S+")
HANDLE_RE = re.compile(r"@\w+")


def clean_text(text):
    """Remove URLs, @handles and extra spaces. Keeps case, punctuation and emojis.

    A text that is only a URL or handle is kept as it is, so no row ends up empty.
    """
    cleaned = " ".join(HANDLE_RE.sub(" ", URL_RE.sub(" ", text)).split())
    return cleaned or " ".join(text.split())


def load_split(split):
    """Return one split for English + Hindi as a DataFrame: id, lang, text and one column per label.

    English has no "disgust" annotations, so that column is NaN for English rows.
    The Hub copy of dev/test also contains the Track C rows (same texts); only Track A is kept.
    """
    frames = []
    for lang in LANGUAGES:
        ds = load_dataset(DATASET_ID, lang, split=split, revision=DATASET_REVISION)
        df = ds.to_pandas()
        df = df[~df["id"].str.contains("track_c")]
        df["lang"] = lang
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["text"] = df["text"].map(clean_text)
    df[LABELS] = df[LABELS].astype("float32")
    return df[["id", "lang", "text"] + LABELS]


def load_data():
    """Return {"train": df, "dev": df, "test": df}."""
    return {split: load_split(split) for split in SPLITS}


if __name__ == "__main__":
    for split, df in load_data().items():
        for lang, part in df.groupby("lang"):
            counts = {label: int(part[label].sum()) for label in LABELS if part[label].notna().any()}
            print(f"{split:5} {lang}: {len(part):5} rows  {counts}")
