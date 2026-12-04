"""AA583 spacecraft rendezvous project."""

import os
from pathlib import Path

# Keep plotting cache writes inside the project, including in restricted sessions.
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / ".cache" / "matplotlib"))

from .config import EnvironmentConfig
from .environment import SpacecraftEnv

__all__ = ["EnvironmentConfig", "SpacecraftEnv"]
