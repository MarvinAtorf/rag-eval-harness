"""Path selection for the Streamlit app."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from load import select_database  # noqa: E402


def test_select_database_prefers_local_results(tmp_path: Path) -> None:
    results = tmp_path / "results.db"
    demo = tmp_path / "demo.db"
    results.write_bytes(b"local")
    demo.write_bytes(b"demo")
    assert select_database(results, demo) == results


def test_select_database_uses_demo_when_results_are_missing(tmp_path: Path) -> None:
    results = tmp_path / "results.db"
    demo = tmp_path / "demo.db"
    demo.write_bytes(b"demo")
    assert select_database(results, demo) == demo


def test_select_database_reports_results_when_both_are_missing(tmp_path: Path) -> None:
    results = tmp_path / "results.db"
    assert select_database(results, tmp_path / "demo.db") == results
    assert select_database(results, None) == results
