"""Autonomous music-video production pipeline."""

from .config import PipelineConfig, load_pipeline_config
from .state import ProjectStore

__version__ = "0.1.0"

__all__ = ["PipelineConfig", "ProjectStore", "__version__", "load_pipeline_config"]
