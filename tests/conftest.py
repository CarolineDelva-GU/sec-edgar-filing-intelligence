"""Shared test helpers for numbered pipeline folders.

The project folders are intentionally numbered (``2_extraction``,
``5_retrieval``...) which makes them awkward to import as regular Python
packages. Tests load modules directly from file paths so they keep matching the
actual project layout.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_module_from_path(module_name: str, relative_path: str):
    path = ROOT / relative_path
    module_dir = str(path.parent)
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)

    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module
