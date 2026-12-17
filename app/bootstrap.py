"""Put the dashboard sources on ``sys.path`` for Streamlit Community Cloud."""

from __future__ import annotations

import sys
from pathlib import Path


def install() -> None:
    """Add the app directory and ``src`` so the package imports."""
    app_dir = Path(__file__).resolve().parent
    for entry in (app_dir, app_dir.parent / "src"):
        text = str(entry)
        if text not in sys.path:
            sys.path.insert(0, text)
