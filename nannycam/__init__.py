"""Nannycam — edge-AI baby monitoring pipeline."""

from nannycam.config import ConfigError, PipelineConfig, load_config, load_config_or_exit

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ConfigError",
    "PipelineConfig",
    "load_config",
    "load_config_or_exit",
]
