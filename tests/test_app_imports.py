"""The dashboard import graph stays free of the local ML and API stack."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_BLOCKED = frozenset({"torch", "chromadb", "sentence_transformers", "anthropic"})


class _Blocker:
    """Reject the packages Streamlit Community Cloud must not need."""

    def find_spec(
        self,
        fullname: str,
        path: object = None,
        target: object = None,
    ) -> None:
        del path, target
        root = fullname.split(".", 1)[0]
        if root in _BLOCKED:
            raise ImportError(f"blocked import: {fullname}")
        return None


def _exec_module(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    if tree.body:
        last = tree.body[-1]
        called = isinstance(last, ast.Expr) and isinstance(last.value, ast.Call)
        name = last.value.func if called and isinstance(last.value, ast.Call) else None
        if isinstance(name, ast.Name) and name.id == "_main":
            tree.body.pop()
    module = ast.Module(body=tree.body, type_ignores=[])
    ast.fix_missing_locations(module)
    code = compile(module, str(path), "exec")
    exec(code, {"__name__": path.stem, "__file__": str(path), "__package__": None})  # noqa: S102


def _import_under_blocker() -> None:
    sys.meta_path.insert(0, _Blocker())
    app = ROOT / "app"
    src = ROOT / "src"
    for entry in (app, src):
        text = str(entry)
        if text not in sys.path:
            sys.path.insert(0, text)
    files = sorted(app.glob("*.py")) + sorted((app / "pages").glob("*.py"))
    if len(files) < 8:
        raise SystemExit(f"expected the app modules, found {len(files)}")
    for path in files:
        _exec_module(path)
    try:
        import torch  # noqa: F401
    except ImportError:
        return
    raise SystemExit("blocker did not reject torch")


def test_dashboard_imports_without_the_ml_stack() -> None:
    completed = subprocess.run(
        [sys.executable, str(Path(__file__))],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


if __name__ == "__main__":
    _import_under_blocker()
