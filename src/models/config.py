#!/usr/bin/env python3
"""Model configuration shared by training, the improvement loop and the audits."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from src.data.loader import BASE_DIR

ACTIVE_PATH = BASE_DIR / "config" / "model_config.json"


@dataclass(frozen=True)
class ModelConfig:
    max_iter: int = 300
    learning_rate: float = 0.05
    max_leaf_nodes: int = 24
    min_samples_leaf: int = 40
    l2_regularization: float = 1.0
    w15: float = 1.0          # training weight for rows whose TARGET stage is in [15, 29) ft
    w29: float = 1.0          # training weight for rows whose TARGET stage is >= 29 ft
    random_state: int = 0

    def hgb_params(self) -> dict:
        return dict(max_iter=self.max_iter, learning_rate=self.learning_rate, max_leaf_nodes=self.max_leaf_nodes,
                    min_samples_leaf=self.min_samples_leaf, l2_regularization=self.l2_regularization, random_state=self.random_state)

    def sample_weight(self, target_stage):
        """Weights from the training LABEL (allowed: it is only used to fit, never at prediction time)."""
        if self.w15 == 1.0 and self.w29 == 1.0:
            return None
        s = np.asarray(target_stage, float)
        return np.where(s >= 29, self.w29, np.where(s >= 15, self.w15, 1.0))

    def with_(self, **kw) -> "ModelConfig":
        return replace(self, **kw)

    def to_dict(self) -> dict:
        return asdict(self)

    def short(self) -> str:
        d, b = self.to_dict(), ModelConfig().to_dict()
        diff = {k: round(v, 4) if isinstance(v, float) else v for k, v in d.items() if v != b[k]}
        return ", ".join(f"{k}={v}" for k, v in diff.items()) or "baseline"


def load_active() -> ModelConfig:
    if ACTIVE_PATH.exists():
        return ModelConfig(**json.loads(ACTIVE_PATH.read_text()))
    return ModelConfig()
