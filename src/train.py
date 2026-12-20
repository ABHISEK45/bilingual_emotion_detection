"""Fine-tune a multilingual transformer for multi-label emotion detection on English + Hindi.

    python -m src.train --model xlm-roberta-base --output models/xlmr

English has no "disgust" annotations, so those label cells are stored as -1 and left out
of the loss and the dev metrics instead of being treated as "no disgust".
"""

import argparse
import json

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments, set_seed)

from src.data import LABELS, load_data

THRESHOLD = 0.5
MISSING = -1.0


class MaskedBCETrainer(Trainer):
    """Trainer with a binary cross-entropy loss that ignores missing labels (-1)."""

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        mask = (labels != MISSING).float()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            outputs.logits, labels.clamp(min=0), weight=mask, reduction="sum") / mask.sum()
        return (loss, outputs) if return_outputs else loss


def to_dataset(df, tokenizer, max_length):
    labels = df[LABELS].fillna(MISSING).to_numpy(dtype=np.float32)
    ds = Dataset.from_dict({"text": df["text"].tolist(), "labels": labels.tolist()})
    return ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=max_length),
                  batched=True, remove_columns=["text"])


def compute_metrics(eval_pred):
    """Macro-F1 over the labels, using only the annotated cells of each label."""
    logits, labels = eval_pred
    preds = (1 / (1 + np.exp(-logits)) > THRESHOLD).astype(int)
    scores = []
    for i in range(len(LABELS)):
        known = labels[:, i] != MISSING
        scores.append(f1_score(labels[known, i], preds[known, i], zero_division=0))
    return {"macro_f1": float(np.mean(scores))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="xlm-roberta-base")
    parser.add_argument("--output", default="models/xlmr")
    parser.add_argument("--epochs", type=float, default=5)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    set_seed(args.seed)

    data = load_data()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(LABELS), problem_type="multi_label_classification",
        id2label=dict(enumerate(LABELS)), label2id={label: i for i, label in enumerate(LABELS)})

    training_args = TrainingArguments(
        output_dir=args.output, num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=64,
        warmup_steps=0.1, weight_decay=0.01, eval_strategy="epoch", save_strategy="epoch",
        save_total_limit=1, load_best_model_at_end=True, metric_for_best_model="macro_f1",
        fp16=torch.cuda.is_available(), seed=args.seed, report_to="none")
    trainer = MaskedBCETrainer(
        model=model, args=training_args, compute_metrics=compute_metrics,
        train_dataset=to_dataset(data["train"], tokenizer, args.max_length),
        eval_dataset=to_dataset(data["dev"], tokenizer, args.max_length),
        data_collator=DataCollatorWithPadding(tokenizer))
    trainer.train()

    dev_metrics = trainer.evaluate()
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    with open(f"{args.output}/dev_metrics.json", "w") as f:
        json.dump({"base_model": args.model, **dev_metrics}, f, indent=2)
    print(json.dumps(dev_metrics, indent=2))


if __name__ == "__main__":
    main()
