"""Structural and execution-integrity checks across all 32 engsim notebooks."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent
CHAPTER_NBS = sorted((ROOT / "notebooks").glob("part*/*.ipynb"))
SOLUTION_NBS = sorted((ROOT / "solutions").glob("part*/*.ipynb"))
ALL_NBS = CHAPTER_NBS + SOLUTION_NBS


def test_notebook_counts() -> None:
    assert len(CHAPTER_NBS) == 16
    assert len(SOLUTION_NBS) == 16


@pytest.mark.parametrize("nb_path", ALL_NBS, ids=lambda p: str(p.relative_to(ROOT)))
def test_notebook_executed_valid_and_error_free(nb_path: Path) -> None:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])
    assert len(cells) >= 4
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(code_cells) >= 2

    # Every cell must have an nbformat 4.5 id field
    for idx, cell in enumerate(cells):
        assert cell.get("id"), f"{nb_path.name} cell {idx} is missing an 'id' field"

    # Every code cell must be executed and free of tracebacks
    for idx, cell in enumerate(code_cells):
        assert cell.get("execution_count") is not None, f"{nb_path.name} code cell {idx} is unexecuted"
        for out in cell.get("outputs", []):
            assert out.get("output_type") != "error", (
                f"{nb_path.name} code cell {idx} stored error: {out.get('ename')}: {out.get('evalue')}"
            )

    # Every chapter notebook must embed at least one PNG figure
    if nb_path in CHAPTER_NBS:
        has_png = any(
            "image/png" in out.get("data", {})
            for cell in code_cells
            for out in cell.get("outputs", [])
        )
        assert has_png, f"{nb_path.name} has no embedded PNG figure"
