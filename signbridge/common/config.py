"""Configuration models and YAML loader."""

from __future__ import annotations

from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class PathsConfig(BaseModel):
    data_root: Path = Path("data/raw")
    cache_root: Path = Path("data/cache")
    artifacts_root: Path = Path("artifacts")
    dictionary_root: Path = Path("data/dictionary")


class BaseConfig(BaseModel):
    paths: PathsConfig = PathsConfig()
    seed: int = 42


def load_config(path: str | Path, model_cls: type[T]) -> T:
    """Load a YAML file and validate it against the given Pydantic model."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return model_cls.model_validate(raw)