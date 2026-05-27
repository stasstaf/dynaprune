"""Train models while recording per-example trajectories of p_true(t).

Each trajectory is a length-T vector of probabilities of the *true* label
under successive checkpoints of an auxiliary model. These trajectories are
the raw material for every signal used by the project (forgetting count,
spectral features, cluster analysis, noise-detector).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ..config import Config
from ..data.cv import IndexedTensorDataset
from ..data.nlp import NLPClassificationDataset
from ..models.cv import build_cv_model
from ..models.nlp import build_nlp_model
from ..utils import set_seed

logger = logging.getLogger(__name__)


@dataclass
class Trajectories:
    """Per-example training-dynamics record."""

    p_true: np.ndarray         # (N, T) probability of the *true* label
    correct: np.ndarray        # (N, T) {0,1} indicator of correct prediction
    labels: np.ndarray         # (N,)   true labels
    domain: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def _make_loader(ds: Dataset, batch_size: int, shuffle: bool, cfg: Config,
                 device: torch.device) -> DataLoader:
    pin = bool(cfg.dataloader_pin_memory) and device.type == "cuda"
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=cfg.dataloader_num_workers, pin_memory=pin)


def _make_nlp_loaders(d: dict, cfg: Config, device: torch.device,
                      labels_override: np.ndarray | None = None,
                      batch_size: int = 32):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg.nlp_tokenizer)
    labels = d["train_labels"] if labels_override is None else labels_override
    train_ds = NLPClassificationDataset(d["train_texts"], labels, tok, max_len=cfg.nlp_max_len)
    test_ds = NLPClassificationDataset(d["test_texts"], d["test_labels"], tok, max_len=cfg.nlp_max_len)
    return (
        _make_loader(train_ds, batch_size, True, cfg, device),
        _make_loader(train_ds, batch_size, False, cfg, device),
        _make_loader(test_ds, batch_size, False, cfg, device),
    )


def _make_cv_loaders(d: dict, cfg: Config, device: torch.device,
                     labels_override: np.ndarray | None = None):
    train_ds = IndexedTensorDataset(d["train_x"], d["train_labels"], label_override=labels_override)
    test_ds = IndexedTensorDataset(d["test_x"], d["test_labels"])
    return (
        _make_loader(train_ds, cfg.cv_batch_train, True, cfg, device),
        _make_loader(train_ds, cfg.cv_batch_eval, False, cfg, device),
        _make_loader(test_ds, cfg.cv_batch_eval, False, cfg, device),
    )


def train_with_trajectory(
    model: torch.nn.Module,
    train_loader_train: DataLoader,
    train_loader_eval: DataLoader,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    labels: np.ndarray,
    device: torch.device,
) -> tuple[Trajectories, dict[str, Any]]:
    """Train *model* for ``epochs`` epochs and log p_true / correctness per epoch.

    ``train_loader_train`` is the shuffled loader used for SGD updates.
    ``train_loader_eval`` is the same dataset in *fixed order* and used only
    for inference between epochs — this is what makes the trajectory aligned
    by example index.
    """
    n = len(labels)
    p_true_list = np.zeros((n, epochs), dtype=np.float32)
    correct_list = np.zeros((n, epochs), dtype=np.int8)
    labels_t = torch.as_tensor(labels, dtype=torch.long, device=device)

    for ep in range(epochs):
        model.train()
        for batch in train_loader_train:
            optimizer.zero_grad()
            inputs = {k: v.to(device) for k, v in batch.items() if k != "index"}
            out = model(**inputs)
            loss = out["loss"] if isinstance(out, dict) else out.loss
            loss.backward()
            optimizer.step()

        # eval pass — fixed order, record p_true and correctness
        model.eval()
        with torch.no_grad():
            for batch in train_loader_eval:
                idx = batch["index"].to(device)
                inputs = {k: v.to(device) for k, v in batch.items()
                          if k not in ("index", "labels")}
                out = model(**inputs)
                logits = out["logits"] if isinstance(out, dict) else out.logits
                probs = F.softmax(logits, dim=-1)
                p_true = probs.gather(1, labels_t[idx].unsqueeze(1)).squeeze(1)
                preds = logits.argmax(dim=-1)
                p_true_list[idx.cpu().numpy(), ep] = p_true.cpu().numpy()
                correct_list[idx.cpu().numpy(), ep] = (preds == labels_t[idx]).cpu().numpy()

    return Trajectories(p_true=p_true_list, correct=correct_list, labels=labels), {}


def extract_trajectories(
    d: dict,
    cfg: Config,
    device: torch.device,
    labels_for_training: np.ndarray | None = None,
    epochs: int | None = None,
    seed: int = 0,
) -> Trajectories:
    """Train an auxiliary model on *d* and return the resulting trajectories.

    The auxiliary model is trained on ``labels_for_training`` (which may be
    noised), but ``p_true(t)`` is always measured against the *true* labels
    ``d['train_labels']``. This separation is essential when the noise mask
    is later used as supervision for the noise-detector.
    """
    set_seed(seed)
    if epochs is None:
        epochs = cfg.t_trajectory_nlp if d["domain"] == "nlp" else cfg.t_trajectory_cv
    labels = labels_for_training if labels_for_training is not None else d["train_labels"]

    if d["domain"] == "nlp":
        ttr, tev, _ = _make_nlp_loaders(d, cfg, device, labels_override=labels)
        model = build_nlp_model(d["num_classes"], cfg.nlp_tokenizer, device=device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    else:
        ttr, tev, _ = _make_cv_loaders(d, cfg, device, labels_override=labels)
        model = build_cv_model(d["channels"], d["num_classes"], device=device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

    traj, _ = train_with_trajectory(model, ttr, tev, optimizer, epochs,
                                    d["train_labels"], device)
    traj.domain = d["domain"]
    del model, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return traj
