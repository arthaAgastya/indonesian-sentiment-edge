#!/usr/bin/env python3
"""
Fine-tune IndoBERT-base for Indonesian sentiment analysis.
Works with HuggingFace datasets or local CSV files (Kaggle/Mendeley).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset, DatasetDict, load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split


LABEL_MAP = {"negative": 0, "neutral": 1, "positive": 2, "negatif": 0, "netral": 1, "positif": 2}
ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}
LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}


def load_csv_dataset(csv_path: str, text_col: str, label_col: str, label_map: dict | None = None) -> Dataset:
    """Load a CSV file and convert to HF Dataset with numeric labels."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    df = df[[text_col, label_col]].dropna()

    # Normalize labels
    label_map = label_map or LABEL_MAP
    df[label_col] = df[label_col].astype(str).str.lower().map(label_map)
    df = df.dropna(subset=[label_col])
    df[label_col] = df[label_col].astype(int)

    dataset = Dataset.from_pandas(df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"}))
    return dataset


# Public Indonesian sentiment datasets on HuggingFace (no auth required)
HF_DATASETS = {
    "indonesian-sentiment": {
        "repo": "sepidmnorozy/Indonesian_sentiment",
        "text_col": "text",
        "label_col": "label",
        "label_map": {0: 0, 1: 2},
        "split": "train",
    },
    "carant-ai-indonesian-sentiment": {
        "repo": "carant-ai/indonesian_sentiment_dataset",
        "text_col": "text",
        "label_col": "label_text",
        "label_map": {"negative": 0, "neutral": 1, "positive": 2},
        "split": "train",
    },
}


def load_hf_dataset(repo_id: str, text_col: str, label_col: str, label_map: dict | None = None, split: str = "train") -> Dataset:
    """Load a HuggingFace dataset and convert labels to numeric."""
    ds = load_dataset(repo_id, split=split)
    if text_col not in ds.column_names or label_col not in ds.column_names:
        raise ValueError(f"Dataset columns: {ds.column_names}. Expected '{text_col}' and '{label_col}'.")

    label_map = label_map or LABEL_MAP

    def normalize_labels(example):
        raw = example[label_col]
        # Try direct lookup (for int labels) then string lookup (for text labels)
        mapped = label_map.get(raw, label_map.get(str(raw).lower(), -1))
        example["label"] = mapped
        example["text"] = example[text_col]
        return example

    # Remove all original columns except text_col (we add 'text' and 'label' back)
    remove_cols = [c for c in ds.column_names if c != text_col]
    ds = ds.map(normalize_labels, remove_columns=remove_cols)
    if text_col != "text":
        ds = ds.rename_column(text_col, "text")
    ds = ds.filter(lambda x: x["label"] != -1)
    return ds


def tokenize_dataset(dataset: Dataset, tokenizer, max_length: int = 128):
    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )

    return dataset.map(tokenize_fn, batched=True, remove_columns=["text"])


def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "f1_macro": float(f1_score(labels, predictions, average="macro")),
        "f1_weighted": float(f1_score(labels, predictions, average="weighted")),
    }


def train(
    train_csv: str | None = None,
    val_csv: str | None = None,
    test_csv: str | None = None,
    hf_dataset: str | None = None,
    hf_split: str = "train",
    max_samples: int | None = None,
    text_col: str = "text",
    label_col: str = "label",
    model_name: str = "indobenchmark/indobert-base-p1",
    output_dir: str = "./models/fine-tuned",
    epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    max_length: int = 128,
    push_to_hub: bool = False,
    hub_model_id: str | None = None,
    hf_token: str | None = None,
):
    # --- Load tokenizer ---
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # --- Load datasets ---
    if hf_dataset:
        # Resolve HF_DATASETS key to repo config, or use raw repo_id
        ds_cfg = HF_DATASETS.get(hf_dataset)
        if ds_cfg:
            repo_id = ds_cfg["repo"]
            text_col = ds_cfg.get("text_col", text_col)
            label_col = ds_cfg.get("label_col", label_col)
            label_map = ds_cfg.get("label_map")
            hf_split = ds_cfg.get("split", hf_split)
        else:
            repo_id = hf_dataset
            label_map = None
        ds = load_hf_dataset(repo_id, text_col=text_col, label_col=label_col, label_map=label_map, split=hf_split)
        if max_samples and len(ds) > max_samples:
            ds = ds.shuffle(seed=42).select(range(max_samples))
        # Split into train/val/test
        split = ds.train_test_split(test_size=0.2, seed=42)
        train_val = split["train"].train_test_split(test_size=0.125, seed=42)  # 0.125 of 0.8 = 0.1 val
        raw_ds = DatasetDict({
            "train": train_val["train"],
            "validation": train_val["test"],
            "test": split["test"],
        })
    else:
        data_files = {}
        if train_csv:
            data_files["train"] = train_csv
        if val_csv:
            data_files["validation"] = val_csv
        if test_csv:
            data_files["test"] = test_csv

        raw_ds = load_dataset("csv", data_files=data_files)

        # Normalize labels
        def normalize_labels(example):
            example["label"] = LABEL_MAP.get(str(example[label_col]).lower(), -1)
            example["text"] = example[text_col]
            return example

        remove_cols = [c for c in raw_ds["train"].column_names if c != text_col] if "train" in raw_ds else []
        raw_ds = raw_ds.map(normalize_labels, remove_columns=remove_cols)
        if text_col != "text":
            raw_ds = raw_ds.rename_column(text_col, "text")
        raw_ds = raw_ds.filter(lambda x: x["label"] != -1)

        # Split train/val if no val provided
        if "validation" not in raw_ds and "train" in raw_ds:
            split = raw_ds["train"].train_test_split(test_size=0.1, seed=42)
            raw_ds = DatasetDict({"train": split["train"], "validation": split["test"]})
            if "test" in data_files:
                raw_ds["test"] = raw_ds.pop("test") if "test" in raw_ds else None

    # --- Tokenize ---
    tokenized = raw_ds.map(
        lambda ex: tokenizer(ex["text"], truncation=True, padding="max_length", max_length=max_length),
        batched=True,
        remove_columns=["text"],
    )

    # --- Model ---
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    # --- Training args ---
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_steps=10,
        save_total_limit=3,
        seed=42,
        fp16=torch.cuda.is_available(),
        push_to_hub=push_to_hub,
        hub_model_id=hub_model_id,
        hub_token=hf_token,
        report_to="none",
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    # --- Train ---
    trainer.train()

    # --- Evaluate ---
    if "test" in tokenized:
        test_results = trainer.evaluate(tokenized["test"])
        print(f"\nTest results: {test_results}")

    # --- Save ---
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"\nModel saved to {output_dir}")

    # --- Classification report ---
    if "test" in tokenized:
        preds = trainer.predict(tokenized["test"])
        y_pred = np.argmax(preds.predictions, axis=1)
        y_true = preds.label_ids
        print("\nClassification Report:")
        print(classification_report(y_true, y_pred, target_names=["negative", "neutral", "positive"]))

    # --- Push to Hub ---
    if push_to_hub and hub_model_id:
        trainer.push_to_hub(commit_message="Fine-tuned IndoBERT for Indonesian sentiment")
        tokenizer.push_to_hub(hub_model_id)
        print(f"Pushed to HuggingFace: {hub_model_id}")

    return model, tokenizer


def export_to_onnx(model_dir: str, onnx_path: str, max_length: int = 128):
    """Export fine-tuned model to ONNX."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import torch

    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model.eval()

    dummy_text = "Produk ini sangat bagus"
    inputs = tokenizer(dummy_text, return_tensors="pt", padding=True, truncation=True, max_length=max_length)

    torch.onnx.export(
        model,
        (inputs["input_ids"], inputs["attention_mask"]),
        onnx_path,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
        },
        opset_version=14,
        dynamo=False,
    )
    print(f"ONNX model exported to {onnx_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune IndoBERT for Indonesian sentiment")
    parser.add_argument("--train-csv", help="Path to training CSV")
    parser.add_argument("--val-csv", help="Path to validation CSV")
    parser.add_argument("--test-csv", help="Path to test CSV")
    parser.add_argument("--hf-dataset", help="HuggingFace dataset repo_id (e.g. mhdidham/indonesian-sentiment)")
    parser.add_argument("--hf-split", default="train", help="HF dataset split to load")
    parser.add_argument("--text-col", default="text", help="Text column name")
    parser.add_argument("--label-col", default="label", help="Label column name")
    parser.add_argument("--model", default="indobenchmark/indobert-base-p1", help="Base model")
    parser.add_argument("--output-dir", default="./models/fine-tuned", help="Output directory")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--max-length", type=int, default=128, help="Max sequence length")
    parser.add_argument("--max-samples", type=int, default=None, help="Max training samples (subsample HF dataset)")
    parser.add_argument("--push-to-hub", action="store_true", help="Push to HuggingFace")
    parser.add_argument("--hub-model-id", help="HuggingFace model ID")
    parser.add_argument("--export-onnx", action="store_true", help="Export to ONNX after training")
    parser.add_argument("--onnx-path", default="./models/fine-tuned/model.onnx", help="ONNX output path")

    args = parser.parse_args()

    model, tokenizer = train(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        test_csv=args.test_csv,
        hf_dataset=args.hf_dataset,
        hf_split=args.hf_split,
        max_samples=args.max_samples,
        text_col=args.text_col,
        label_col=args.label_col,
        model_name=args.model,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_length=args.max_length,
        push_to_hub=args.push_to_hub,
        hub_model_id=args.hub_model_id,
    )

    if args.export_onnx:
        export_to_onnx(args.output_dir, args.onnx_path)
