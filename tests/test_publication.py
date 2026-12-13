"""Integrity checks for the standalone atlas, GitHub pages and formula guide."""

import csv
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PDF = DOCS / "cirrus-manual.pdf"
REPO_FILES = "https://github.com/KirillSalnikov/Cirrus-Lidar-Microphysics/blob/main/"


def test_atlas_links_and_chapters():
    html = {p.stem for p in DOCS.glob("*.html")} - {"index"}
    md = {p.stem for p in DOCS.glob("*.md")} - {"README"}
    assert len(html) == 10
    assert html == md
    index = (DOCS / "index.html").read_text()
    contents = (DOCS / "README.md").read_text()
    for name in html:
        assert f'href="{name}.html"' in index
        assert f"({name}.md)" in contents
    for p in DOCS.glob("*.html"):
        for target in re.findall(r'(?:href|src)="([^"]+)"', p.read_text()):
            path = target.split("#")[0]
            if path.startswith(REPO_FILES):
                assert (ROOT / path.removeprefix(REPO_FILES)).is_file(), target
            elif not path.startswith("https://"):
                assert (DOCS / path).is_file(), target
    for p in DOCS.glob("*.md"):
        for target in re.findall(r"\]\(([^)]+)\)", p.read_text()):
            if not target.startswith("https://"):
                assert (DOCS / target).is_file(), target


def test_plot_data_and_panels():
    views = set()
    for p in DOCS.glob("*.html"):
        text = p.read_text()
        buttons = re.findall(r'data-view="([^"]+)"', text)
        assert buttons == re.findall(r'<section id="([^"]+)"', text)
        if not buttons:
            assert p.stem == "index"
            continue
        note = p.with_suffix(".md").read_text()
        for key in buttons:
            assert key not in views
            views.add(key)
            for ref in (f"plots/{key}.png", f"data/{key}.csv"):
                assert ref in text and ref in note
            with (DOCS / "data" / f"{key}.csv").open(newline="") as f:
                columns, *rows = csv.reader(f)
            assert rows and all(len(row) == len(columns) for row in rows)
            panel = text.split(f'<section id="{key}"')[1].split("</section>")[0]
            assert panel.count("<td>") == len(rows) * len(columns)
    assert len(views) == 32
    assert views == {p.stem for p in (DOCS / "plots").glob("*.png")}
    assert views == {p.stem for p in (DOCS / "data").glob("*.csv")}


def test_manual_targets():
    assert PDF.read_bytes().startswith(b"%PDF-")
    tex = (ROOT / "publication/guide.tex").read_text()
    chapters = re.findall(r"\\Top\{(\d+)\}", tex)
    assert chapters == re.findall(r"\\tocrow\{(\d+)\}", tex)
    assert chapters == [str(i) for i in range(3, 28)]
    for target in re.findall(r"\\file\{([^}]+)\}", tex):
        assert (ROOT / target).is_file(), target
    for page in DOCS.glob("*.html"):
        for number in re.findall(r"cirrus-manual.pdf#page=(\d+)", page.read_text()):
            assert number in chapters


@pytest.mark.skipif(not shutil.which("pdfinfo"), reason="Poppler is optional")
def test_compiled_manual_destinations():
    info = subprocess.check_output(["pdfinfo", "-dests", PDF], text=True)
    links = re.findall(r'^\s*(\d+)\s+\[.*?\]\s+"p(\d+)"', info, re.MULTILINE)
    assert links == [(str(i), str(i)) for i in range(3, 28)]
    assert '"page.27"' in info and '"page.28"' not in info
