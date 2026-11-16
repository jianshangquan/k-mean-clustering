"""Add ../src to sys.path.

Notebook layout is always:
  project/
    src/config.py
    jupyter-notebook/
      path_setup.py   <-- this file
      kmeans.ipynb

So project root = parent of this file's folder.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if not (SRC / "config.py").is_file():
    raise ModuleNotFoundError(
        f"Expected {SRC / 'config.py'}. Is this repo checked out completely?"
    )

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
