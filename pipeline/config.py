from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PipelineConfig:
    base_dir: Path
    values: dict[str, Any]

    def get(self, key: str, default: Any = None) -> Any:
        return self.values.get(key, default)

    def path(self, key: str, default: str | None = None) -> Path:
        raw = self.values.get(key, default)
        if raw is None:
            raise KeyError(key)
        path = Path(raw).expanduser()
        return path if path.is_absolute() else (self.base_dir / path).resolve()

    @property
    def projects_dir(self) -> Path:
        return self.path("projects_dir", "projects")


def load_pipeline_config(path: Path | None = None) -> PipelineConfig:
    base_dir = Path(__file__).resolve().parent.parent
    config_path = path or base_dir / "pipeline_config.json"
    with config_path.open("r", encoding="utf-8") as handle:
        values = json.load(handle)
    return PipelineConfig(base_dir=base_dir, values=values)
