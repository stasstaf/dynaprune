"""NLP classifier (DistilBERT for sequence classification)."""

from __future__ import annotations

import torch


def build_nlp_model(num_classes: int, tokenizer_name: str = "distilbert-base-uncased",
                    device: torch.device | None = None) -> torch.nn.Module:
    """Build a DistilBERT classifier head with *num_classes* outputs."""
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(
        tokenizer_name, num_labels=num_classes
    )
    if device is not None:
        model = model.to(device)
    return model
