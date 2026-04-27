"""Enforce the runtime/bake split.

The marimo app notebook and the runtime-side packages it imports must not pull in
anything that would break a pyodide/WASM export. This test AST-parses the relevant
source files and fails if any forbidden module appears in an import statement.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
APP_NOTEBOOK = REPO / "notebooks" / "10_player_card.py"
BLOG_NOTEBOOK = REPO / "notebooks" / "20_blog_post.py"
RUNTIME_DIRS = [
    REPO / "src" / "fpcard" / "metrics",
    REPO / "src" / "fpcard" / "render",
]

FORBIDDEN_PREFIXES = (
    "statsbombpy",
    "socceraction",
    "factor_analyzer",
    "fpcard.bake",
)


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
    return mods


def _forbidden_hits(mods: set[str]) -> list[str]:
    return sorted(m for m in mods if any(m.startswith(p) for p in FORBIDDEN_PREFIXES))


def _python_files_in(directory: Path) -> list[Path]:
    return [p for p in directory.rglob("*.py") if p.name != "__pycache__"]


@pytest.mark.parametrize("source_dir", RUNTIME_DIRS, ids=lambda p: f"fpcard.{p.name}")
def test_runtime_package_is_wasm_safe(source_dir: Path) -> None:
    """No runtime package may import anything pyodide cannot handle."""
    offenders: dict[Path, list[str]] = {}
    for py in _python_files_in(source_dir):
        hits = _forbidden_hits(_imported_modules(py))
        if hits:
            offenders[py.relative_to(REPO)] = hits

    assert not offenders, "WASM-unsafe imports found in runtime package:\n" + "\n".join(
        f"  {path}: {hits}" for path, hits in offenders.items()
    )


@pytest.mark.parametrize("notebook", [APP_NOTEBOOK, BLOG_NOTEBOOK], ids=lambda p: p.name)
def test_notebook_is_wasm_safe(notebook: Path) -> None:
    """Every shippable marimo notebook must stay WASM-safe."""
    if not notebook.exists():
        pytest.skip(f"{notebook.name} not created yet")

    hits = _forbidden_hits(_imported_modules(notebook))
    assert not hits, f"WASM-unsafe imports in {notebook.name}: {hits}"
