"""NLP dataset registry + HuggingFace loader.

Adds a stable, project-wide ``DatasetSpec`` interface on top of HuggingFace
datasets, plus deterministic per-dataset training-set caps for heavy data
sources.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DatasetSpec:
    """A registry entry describing how to load one HuggingFace dataset."""

    path: str
    name: str | None
    text_cols: Sequence[str]
    label_col: str
    train_split: str = "train"
    validation_split: str | None = None
    test_split: str | None = "test"
    primary_metric: str = "accuracy"  # one of {"accuracy", "matthews", "f1_macro"}


NLP_REGISTRY: dict[str, DatasetSpec] = {
    "banking77": DatasetSpec(
        path="DeepPavlov/banking77", name=None,
        text_cols=["utterance"], label_col="label", test_split="test"),
    "hwu64": DatasetSpec(
        path="DeepPavlov/hwu64", name=None,
        text_cols=["utterance"], label_col="label", test_split="test"),
    "snips": DatasetSpec(
        path="DeepPavlov/snips", name=None,
        text_cols=["utterance"], label_col="label", test_split="test"),
    "cola": DatasetSpec(
        path="nyu-mll/glue", name="cola",
        text_cols=["sentence"], label_col="label",
        test_split="validation", primary_metric="matthews"),
    "clinc150": DatasetSpec(
        path="DeepPavlov/clinc150", name=None,
        text_cols=["utterance"], label_col="label",
        validation_split="validation", test_split="test"),
    "emotion": DatasetSpec(
        path="dair-ai/emotion", name="split",
        text_cols=["text"], label_col="label",
        validation_split="validation", test_split="test"),
    "imdb": DatasetSpec(
        path="stanfordnlp/imdb", name="plain_text",
        text_cols=["text"], label_col="label", test_split="test"),
    "rotten_tomatoes": DatasetSpec(
        path="cornell-movie-review-data/rotten_tomatoes", name=None,
        text_cols=["text"], label_col="label",
        validation_split="validation", test_split="test"),
    "20_newsgroups": DatasetSpec(
        path="SetFit/20_newsgroups", name=None,
        text_cols=["text"], label_col="label", test_split="test"),
    "ag_news": DatasetSpec(
        path="fancyzhx/ag_news", name=None,
        text_cols=["text"], label_col="label", test_split="test"),
    "yelp_polarity": DatasetSpec(
        path="yelp_polarity", name=None,
        text_cols=["text"], label_col="label", test_split="test"),
}


def _join_text_cols(record: dict[str, Any], cols: Sequence[str]) -> str:
    parts = [str(record[c]) for c in cols if c in record and record[c] is not None]
    return " ".join(parts).strip()


def load_nlp_dataset(
    name: str,
    max_train: int | str | None = "default",
    max_train_defaults: dict[str, int | None] | None = None,
) -> dict[str, Any]:
    """Load a registered NLP dataset and return train/test arrays.

    ``max_train`` semantics:

    * ``"default"`` — use ``max_train_defaults[name]`` (None means no cap).
    * ``None`` — no cap.
    * ``int`` — exact cap.

    Returns a dict with keys: ``name``, ``num_classes``, ``domain``,
    ``primary_metric``, ``train_texts``, ``train_labels``, ``test_texts``,
    ``test_labels``.
    """
    from datasets import load_dataset

    if name not in NLP_REGISTRY:
        raise KeyError(f"Unknown NLP dataset: {name}")
    spec = NLP_REGISTRY[name]

    if max_train == "default":
        max_train = (max_train_defaults or {}).get(name)

    ds = load_dataset(spec.path, spec.name) if spec.name else load_dataset(spec.path)
    train_split = spec.train_split
    if spec.test_split and spec.test_split in ds:
        test_split = spec.test_split
    elif spec.validation_split and spec.validation_split in ds:
        test_split = spec.validation_split
    elif "validation" in ds:
        test_split = "validation"
    else:
        ds = ds[train_split].train_test_split(test_size=0.1, seed=0)
        train_split, test_split = "train", "test"

    def _collect(split: str) -> tuple[list[str], np.ndarray]:
        rows = ds[split]
        texts = [_join_text_cols(rows[i], spec.text_cols) for i in range(len(rows))]
        labels = np.asarray(rows[spec.label_col], dtype=np.int64)
        return texts, labels

    train_texts, train_labels = _collect(train_split)
    test_texts, test_labels = _collect(test_split)

    if max_train is not None and len(train_texts) > max_train:
        idx = np.sort(np.random.RandomState(0).choice(len(train_texts), max_train, replace=False))
        train_texts = [train_texts[i] for i in idx]
        train_labels = train_labels[idx]

    num_classes = int(max(train_labels.max() + 1, test_labels.max() + 1))
    logger.info(
        "Loaded %s: train=%d test=%d classes=%d metric=%s",
        name, len(train_texts), len(test_texts), num_classes, spec.primary_metric,
    )
    return dict(
        name=name,
        num_classes=num_classes,
        domain="nlp",
        primary_metric=spec.primary_metric,
        train_texts=list(train_texts),
        train_labels=train_labels,
        test_texts=list(test_texts),
        test_labels=test_labels,
    )


class NLPClassificationDataset(Dataset):
    """Tokenized text-classification dataset that also returns the row index."""

    def __init__(
        self,
        texts: Sequence[str],
        labels: Sequence[int] | np.ndarray,
        tokenizer: Any,
        max_len: int = 64,
    ) -> None:
        self.enc = tokenizer(
            list(texts),
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.as_tensor(np.asarray(labels), dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return dict(
            input_ids=self.enc["input_ids"][idx],
            attention_mask=self.enc["attention_mask"][idx],
            labels=self.labels[idx],
            index=torch.tensor(idx, dtype=torch.long),
        )
