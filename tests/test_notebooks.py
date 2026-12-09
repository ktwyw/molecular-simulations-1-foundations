"""Structural, execution, gallery-sync, Markdown-hygiene, and decoupling checks across all 32 notebooks."""

from __future__ import annotations

import ast
import base64
import json
import re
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

    for idx, cell in enumerate(cells):
        assert cell.get("id"), f"{nb_path.name} cell {idx} is missing an 'id' field"

    for idx, cell in enumerate(code_cells):
        src = "".join(cell.get("source", []))
        ast.parse(src)
        assert cell.get("execution_count") is not None, f"{nb_path.name} code cell {idx} is unexecuted"
        for out in cell.get("outputs", []):
            assert out.get("output_type") != "error", (
                f"{nb_path.name} code cell {idx} stored error: {out.get('ename')}: {out.get('evalue')}"
            )
            assert out.get("name") != "stderr", f"{nb_path.name} code cell {idx} wrote to stderr"

    if nb_path in CHAPTER_NBS:
        has_png = any(
            "image/png" in out.get("data", {})
            for cell in code_cells
            for out in cell.get("outputs", [])
        )
        assert has_png, f"{nb_path.name} has no embedded PNG figure"


def test_every_notebook_is_in_myst_toc() -> None:
    toc = (ROOT / "myst.yml").read_text(encoding="utf-8")
    for nb_path in ALL_NBS:
        assert nb_path.relative_to(ROOT).as_posix() in toc


def test_readme_gallery_matches_stored_notebook_figures() -> None:
    for idx, nb_path in enumerate(CHAPTER_NBS, start=1):
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        imgs = []
        for cell in nb.get("cells", []):
            if cell.get("cell_type") != "code":
                continue
            for out in cell.get("outputs", []):
                b64 = out.get("data", {}).get("image/png")
                if b64:
                    if isinstance(b64, list):
                        b64 = "".join(b64)
                    imgs.append(base64.b64decode(b64))
        assert (ROOT / "docs" / "images" / f"gallery_ch{idx:02d}.png").read_bytes() == imgs[0]
        if idx == 1:
            assert (ROOT / "docs" / "images" / "checks_ch01.png").read_bytes() == imgs[-1]


def test_markdown_hygiene_and_legacy_name_decoupling() -> None:
    legacy = "eng" + "sim"
    md_items: list[tuple[str, str]] = []
    for nb_path in ALL_NBS:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        for idx, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") == "markdown":
                md_items.append((f"{nb_path.name}#cell{idx}", "".join(cell.get("source", []))))
    for md_path in [ROOT / "README.md", ROOT / "CHANGELOG.md", ROOT / "DATA_LICENSE.md"] + sorted((ROOT / "docs").glob("*.md")):
        md_items.append((md_path.name, md_path.read_text(encoding="utf-8")))

    math_re = re.compile(r"\$\$(.+?)\$\$|\$([^$\n]+?)\$", re.S)
    for loc, text in md_items:
        assert "\\operatorname" not in text, f"{loc} uses \\operatorname"
        no_code = re.sub(r"```.*?```", "", text, flags=re.S)
        no_inline = re.sub(r"`[^`]*`", "", no_code)
        for m in math_re.finditer(no_inline):
            body = m.group(1) if m.group(1) is not None else m.group(2)
            assert "%" not in body, f"{loc} contains '%' inside math (MathJax comment risk): {m.group(0)}"
            assert "\\tag{" not in body, f"{loc} contains manual \\tag{{}} (duplicates MyST numbering): {m.group(0)}"
            if m.group(2) is not None and m.start() > 0:
                prev_ch = no_inline[m.start() - 1]
                assert prev_ch not in "/>", (
                    f"{loc} has opening '$' preceded by {prev_ch!r} (breaks GitHub math parser): {m.group(0)}"
                )
        no_math = re.sub(r"\$\$.*?\$\$|\$[^$\n]+\$", "", no_inline, flags=re.S)
        no_img = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", no_math)
        for ln, line in enumerate(no_img.splitlines(), 1):
            if "!" in line and "!=" not in line:
                raise AssertionError(f"{loc}:{ln} contains prose exclamation mark: {line.strip()}")
        for ln, line in enumerate(text.splitlines(), 1):
            if line.lstrip().startswith("|"):
                for mm in re.finditer(r"\$([^$]+)\$", line):
                    if re.search(r"(?<!\\)\|", mm.group(1)):
                        raise AssertionError(f"{loc}:{ln} has unescaped | in table math: {mm.group(0)}")

    for path in sorted(ROOT.rglob("*")):
        if (
            path.is_file()
            and ".git" not in path.parts
            and "__pycache__" not in path.parts
            and "_build" not in path.parts
            and path != Path(__file__).resolve()
            and path.suffix in {".py", ".md", ".toml", ".yml", ".cff", ".ipynb", ".txt"}
        ):
            content = path.read_text(encoding="utf-8", errors="ignore")
            assert legacy not in content.lower(), f"Legacy identifier found in {path.relative_to(ROOT)}"

    for nb_path in ALL_NBS:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        for idx, cell in enumerate(nb.get("cells", [])):
            src = "".join(cell.get("source", []))
            assert not re.search(r"\bes\.", src), (
                f"{nb_path.relative_to(ROOT)} cell {idx} still contains stale 'es.' alias"
            )
