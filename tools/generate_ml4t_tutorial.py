#!/usr/bin/env python3
"""Reproducible generator for ml4t-source-derived-tutorial.html from stefan-jansen/machine-learning-for-trading.

Usage:
  python3 tools/generate_ml4t_tutorial.py /path/to/machine-learning-for-trading
"""

from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_HTML = REPO_ROOT / "ml4t-source-derived-tutorial.html"
UPSTREAM_URL = "https://github.com/stefan-jansen/machine-learning-for-trading"


def md_inline_to_html(text: str) -> str:
    """Convert basic Markdown inline formatting into safe HTML without leaving raw backticks."""
    escaped = html.escape(text.strip())
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"(?<!\w)_([^_]+)_(?!\w)", r"<em>\1</em>", escaped)
    escaped = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<a href="\2" target="_blank" rel="noopener">\1</a>', escaped)
    return escaped


def clean_summary(text: str, max_chars: int = 360) -> str:
    """Trim prose cleanly at a sentence or word boundary (never mid-word)."""
    collapsed = re.sub(r"\s+", " ", text).strip()
    collapsed = re.sub(r"^>\s*", "", collapsed)
    if len(collapsed) <= max_chars:
        return collapsed
    # Prefer cutting at the last sentence boundary within max_chars
    window = collapsed[:max_chars]
    last_period = max(window.rfind(". "), window.rfind("! "), window.rfind("? "))
    if last_period >= max_chars // 2:
        return window[: last_period + 1].strip()
    # Otherwise cut at the last word boundary
    last_space = window.rfind(" ")
    if last_space > 0:
        return window[:last_space].rstrip(",;:-") + "…"
    return window + "…"


def parse_chapter_readme(readme_path: Path, chapter_slug: str) -> dict:
    """Extract chapter title, opening objective, and section summaries from a chapter README."""
    raw = readme_path.read_text(encoding="utf-8", errors="replace") if readme_path.is_file() else ""
    lines = raw.splitlines()
    title = chapter_slug.replace("_", " ").title()
    intro_paras: list[str] = []
    sections: list[tuple[str, str]] = []

    current_heading: str | None = None
    buf: list[str] = []
    in_code = False

    def flush() -> None:
        nonlocal buf
        text = " ".join(l.strip() for l in buf if l.strip() and not l.strip().startswith("|") and not l.strip().startswith("!["))
        buf = []
        if not text:
            return
        if current_heading is None:
            intro_paras.append(text)
        else:
            sections.append((current_heading, clean_summary(text, 340)))

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if stripped.startswith("# ") and title == chapter_slug.replace("_", " ").title():
            title = stripped[2:].strip()
            continue
        if stripped.startswith("## ") or stripped.startswith("### "):
            flush()
            current_heading = stripped.lstrip("#").strip()
            continue
        if not stripped:
            flush()
            continue
        if stripped.startswith(("- ", "* ")):
            buf.append(stripped[2:].strip())
        else:
            buf.append(stripped)
    flush()

    objective = clean_summary(" ".join(intro_paras), 420) if intro_paras else (
        sections[0][1] if sections else f"Study the implementation artifacts and quantitative workflow in {chapter_slug}."
    )
    return {
        "title": title,
        "objective": objective,
        "sections": sections[:6],
    }


def notebook_first_markdown(nb_path: Path) -> str:
    """Extract the first meaningful heading or description from a Jupyter notebook."""
    try:
        data = json.loads(nb_path.read_text(encoding="utf-8", errors="replace"))
        for cell in data.get("cells", [])[:4]:
            if cell.get("cell_type") == "markdown":
                src = "".join(cell.get("source", []))
                lines = [l.strip().lstrip("#").strip() for l in src.splitlines() if l.strip() and not l.strip().startswith("![")]
                if lines:
                    return clean_summary(" — ".join(lines[:2]), 220)
    except Exception:
        pass
    return f"Walk through {nb_path.stem.replace('_', ' ')} and trace its inputs, transforms, and evaluation outputs."


def collect_chapters(ml4t_root: Path) -> list[dict]:
    chapter_dirs = sorted(
        [d for d in ml4t_root.iterdir() if d.is_dir() and re.match(r"^\d{2}_", d.name)],
        key=lambda p: p.name,
    )
    chapters: list[dict] = []
    for cdir in chapter_dirs:
        num = cdir.name.split("_", 1)[0]
        anchor = cdir.name.replace("_", "-")
        parsed = parse_chapter_readme(cdir / "README.md", cdir.name)
        notebooks = sorted(cdir.rglob("*.ipynb"))
        py_files = {p.stem: p.relative_to(cdir).as_posix() for p in cdir.rglob("*.py")}
        nb_rows = []
        for nb in notebooks:
            if ".ipynb_checkpoints" in nb.parts:
                continue
            rel = nb.relative_to(cdir).as_posix()
            mirror = py_files.get(nb.stem, "—")
            nb_rows.append(
                {
                    "name": rel,
                    "note": notebook_first_markdown(nb),
                    "mirror": mirror,
                }
            )
        chapters.append(
            {
                "num": num,
                "slug": cdir.name,
                "anchor": anchor,
                "title": parsed["title"],
                "objective": parsed["objective"],
                "sections": parsed["sections"],
                "notebooks": nb_rows,
            }
        )
    return chapters


def render_html(chapters: list[dict]) -> str:
    nav_links = ['<a href="index.html">Home</a>'] + [
        f'<a href="#{c["anchor"]}">{c["num"]}</a>' for c in chapters
    ]
    chapter_blocks = []
    for c in chapters:
        sec_html = ""
        if c["sections"]:
            items = "\n".join(
                f'            <div><span>{md_inline_to_html(h)}</span><span>{md_inline_to_html(s)}</span></div>'
                for h, s in c["sections"]
            )
            sec_html = f'        <div class="decision-stack">\n{items}\n        </div>'

        if c["notebooks"]:
            rows = "\n".join(
                f'            <tr><td><code>{html.escape(r["name"])}</code></td><td>{md_inline_to_html(r["note"])}</td><td><code>{html.escape(r["mirror"])}</code></td></tr>'
                for r in c["notebooks"]
            )
        else:
            rows = '            <tr><td colspan="3">No standalone notebooks in this chapter; study the chapter README and companion code modules.</td></tr>'

        chapter_url = f'{UPSTREAM_URL}/tree/main/{c["slug"]}'
        chapter_blocks.append(
            f"""      <section id="{c["anchor"]}" class="band chapter-detail">
        <div class="section-head">
          <p class="eyebrow">Chapter {c["num"]} · <a href="{chapter_url}" target="_blank" rel="noopener">{html.escape(c["slug"])}</a></p>
          <h2>{md_inline_to_html(c["title"])}</h2>
          <p>{md_inline_to_html(c["objective"])}</p>
        </div>
        <div class="section-stack">
{sec_html}
          <article class="panel">
            <h3>Notebooks &amp; Python Mirrors ({len(c["notebooks"])})</h3>
            <table>
              <thead><tr><th>Notebook</th><th>What To Learn From It</th><th>Python Mirror</th></tr></thead>
              <tbody>
{rows}
              </tbody>
            </table>
          </article>
        </div>
      </section>"""
        )

    chapters_joined = "\n\n".join(chapter_blocks)
    return f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>ML4T Source-Derived Tutorial (3rd Edition)</title>
    <link rel="stylesheet" href="styles.css" />
  </head>
  <body>
    <aside class="rail">
      <div class="brand">
        <span>ML4T 3rd Ed.</span>
        <strong>Source-Derived Tutorial</strong>
      </div>
      <nav>{"".join(nav_links)}</nav>
    </aside>
    <main>
      <section class="hero">
        <p class="eyebrow">Generated from upstream source</p>
        <h1>Machine Learning for Trading — Source-Derived Chapter Study Guide</h1>
        <p>
          Reproducibly generated via <code>tools/generate_ml4t_tutorial.py</code> from
          <a href="{UPSTREAM_URL}" target="_blank" rel="noopener">stefan-jansen/machine-learning-for-trading</a>
          ({len(chapters)} chapters, word-boundary summaries, and notebook-to-Python inventory).
        </p>
      </section>

{chapters_joined}
    </main>
  </body>
</html>
"""


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python3 tools/generate_ml4t_tutorial.py /path/to/machine-learning-for-trading", file=sys.stderr)
        sys.exit(2)
    src = Path(sys.argv[1]).resolve()
    if not src.is_dir():
        print(f"Source directory not found: {src}", file=sys.stderr)
        sys.exit(1)
    chapters = collect_chapters(src)
    if len(chapters) < 20:
        print(f"Expected >=20 chapters in {src}, found {len(chapters)}", file=sys.stderr)
        sys.exit(1)
    OUTPUT_HTML.write_text(render_html(chapters), encoding="utf-8")
    print(f"Generated {OUTPUT_HTML.name} with {len(chapters)} chapters and {sum(len(c['notebooks']) for c in chapters)} notebooks.")


if __name__ == "__main__":
    main()
