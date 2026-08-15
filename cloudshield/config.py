"""Configuration loading and global run context."""
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


class Config(dict):
    """Dict with attribute access and dotted lookup."""

    def __getattr__(self, item: str) -> Any:
        try:
            value = self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc
        return Config(value) if isinstance(value, dict) else value

    def get_path(self, dotted: str, default: Any = None) -> Any:
        node: Any = self
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node


def load_config(path: str | Path | None = None, **overrides: Any) -> Config:
    path = Path(path or os.environ.get("CLOUDSHIELD_CONFIG", DEFAULT_CONFIG))
    with open(path) as fh:
        raw = yaml.safe_load(fh)
    cfg = Config(raw)
    for key, value in overrides.items():
        if value is not None:
            _set_dotted(cfg, key, value)
    _materialise_paths(cfg)
    return cfg


def _set_dotted(cfg: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = cfg
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def _materialise_paths(cfg: Config) -> None:
    for key, rel in list(cfg["paths"].items()):
        p = Path(rel)
        p = p if p.is_absolute() else ROOT / p
        p.mkdir(parents=True, exist_ok=True)
        cfg["paths"][key] = str(p)


def artifact(cfg: Config, kind: str, name: str) -> Path:
    return Path(cfg["paths"][kind]) / name


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(False)
    except ImportError:  # pragma: no cover - torch is a hard dep in practice
        pass
