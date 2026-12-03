"""
RAGather — Shared Utilities

Common logging setup, file I/O, and helper functions used across agents.
"""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

# Ensure Windows stdout/stderr streams do not fail on non-ASCII characters
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def setup_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Create a consistently formatted logger for any agent."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(name)-12s | %(levelname)-7s | %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def save_json(data: BaseModel | dict | list, path: Path) -> Path:
    """Save a Pydantic model or dict/list to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, BaseModel):
        content = data.model_dump_json(indent=2)
    else:
        content = json.dumps(data, indent=2, default=str)
    path.write_text(content, encoding="utf-8")
    return path


def load_json(path: Path) -> dict | list:
    """Load JSON from a file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def timestamp_filename(prefix: str, ext: str = "json") -> str:
    """Generate a timestamped filename like 'scout_output_20260403_140900.json'."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{ts}.{ext}"
