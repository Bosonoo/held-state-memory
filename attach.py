"""Minimal backbone accessor for frozen LFM3-Omni-2B (zero base weights modified)."""
from __future__ import annotations


def language_model(model):
    """Return the LFM3 text backbone (`Lfm3Model`) inside `Lfm3OmniForConditionalGeneration`."""
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    if hasattr(model, "language_model"):
        return model.language_model
    if hasattr(model, "model"):
        return model.model
    return model
