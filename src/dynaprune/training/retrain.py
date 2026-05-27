"""Retrain a model from scratch on a chosen subset and score it on test.

The returned scalar is the dataset's *primary metric*: accuracy for most,
Matthews correlation for CoLA, macro-F1 for severely imbalanced setups.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from ..config import Config
from ..data.cv import IndexedTensorDataset
from ..data.nlp import NLPClassificationDataset
from ..models.cv import build_cv_model
from ..models.nlp import build_nlp_model
from ..utils import set_seed


def score_predictions(y_true: np.ndarray, y_pred: np.ndarray, metric: str) -> float:
    if metric == "matthews":
        from sklearn.metrics import matthews_corrcoef
        return float(matthews_corrcoef(y_true, y_pred))
    if metric == "f1_macro":
        from sklearn.metrics import f1_score
        return float(f1_score(y_true, y_pred, average="macro"))
    return float((y_pred == y_true).mean())


def _make_loader(ds, batch_size: int, shuffle: bool, cfg: Config, device: torch.device):
    pin = bool(cfg.dataloader_pin_memory) and device.type == "cuda"
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=cfg.dataloader_num_workers, pin_memory=pin)


def train_eval_on_subset(
    d: dict,
    subset_idx: np.ndarray,
    cfg: Config,
    device: torch.device,
    epochs: int | None = None,
    seed: int = 0,
) -> float:
    """Train a fresh model on ``d[subset_idx]`` and return the test-set score."""
    set_seed(seed)
    metric = d.get("primary_metric", "accuracy")
    if epochs is None:
        epochs = cfg.t_final_nlp if d["domain"] == "nlp" else cfg.t_final_cv

    if d["domain"] == "nlp":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(cfg.nlp_tokenizer)
        sub_texts = [d["train_texts"][i] for i in subset_idx]
        sub_labels = d["train_labels"][subset_idx]
        train_ds = NLPClassificationDataset(sub_texts, sub_labels, tok, max_len=cfg.nlp_max_len)
        test_ds = NLPClassificationDataset(d["test_texts"], d["test_labels"], tok,
                                           max_len=cfg.nlp_max_len)
        ttr = _make_loader(train_ds, 32, True, cfg, device)
        tev = _make_loader(test_ds, 64, False, cfg, device)
        model = build_nlp_model(d["num_classes"], cfg.nlp_tokenizer, device=device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    else:
        idx_t = torch.as_tensor(subset_idx, dtype=torch.long)
        sub_x = d["train_x"][idx_t]
        sub_y = d["train_labels"][subset_idx]
        train_ds = IndexedTensorDataset(sub_x, sub_y)
        test_ds = IndexedTensorDataset(d["test_x"], d["test_labels"])
        ttr = _make_loader(train_ds, cfg.cv_batch_train, True, cfg, device)
        tev = _make_loader(test_ds, cfg.cv_batch_eval, False, cfg, device)
        model = build_cv_model(d["channels"], d["num_classes"], device=device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

    for _ in range(epochs):
        model.train()
        for batch in ttr:
            optimizer.zero_grad()
            inputs = {k: v.to(device) for k, v in batch.items() if k != "index"}
            out = model(**inputs)
            loss = out["loss"] if isinstance(out, dict) else out.loss
            loss.backward()
            optimizer.step()

    model.eval()
    ys: list[np.ndarray] = []
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for batch in tev:
            inputs = {k: v.to(device) for k, v in batch.items() if k not in ("index", "labels")}
            out = model(**inputs)
            logits = out["logits"] if isinstance(out, dict) else out.logits
            preds.append(logits.argmax(dim=1).cpu().numpy())
            ys.append(batch["labels"].numpy())

    score = score_predictions(np.concatenate(ys), np.concatenate(preds), metric)
    del model, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return score
