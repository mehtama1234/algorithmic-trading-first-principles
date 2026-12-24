#!/usr/bin/env python3
"""4-Layer Signal Desk Quant Research & Live Lab Studio Generator (Track 2 / v56.0).

Reads ``experiments/results/summary.json``, ``lessons/*.md``, and root ML4T
tutorials to build a zero-CDN, token-driven Signal Desk site under ``site/``:
  - site/reader.css
  - site/index.html
  - site/labs.html
  - site/regimes.html
  - site/deep-reads.html
  - site/explorer.html
  - site/manifest.json
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = REPO_ROOT / "experiments" / "results" / "summary.json"
LESSONS_DIR = REPO_ROOT / "lessons"
SITE_DIR = REPO_ROOT / "site"

NAV_ITEMS: List[Tuple[str, str, str]] = [
    ("index.html", "Start", "start"),
    ("labs.html", "Labs", "labs"),
    ("regimes.html", "Regimes", "regimes"),
    ("deep-reads.html", "Deep Reads", "deep-reads"),
    ("explorer.html", "Explorer", "explorer"),
]

ML4T_TUTORIALS: List[Dict[str, str]] = [
    {
        "id": "ml4t-code-first-principles",
        "title": "ML4T Code First Principles",
        "href": "../ml4t-code-first-principles.html",
        "tag": "ML4T Tutorial",
        "summary": "From raw OHLCV quotes and point-in-time joins to signal construction and cost-aware execution accounting.",
        "keywords": "ml4t code first principles quotes signal execution accounting",
    },
    {
        "id": "ml4t-deep-code-tutorial",
        "title": "ML4T Deep Code Tutorial",
        "href": "../ml4t-deep-code-tutorial.html",
        "tag": "ML4T Deep Dive",
        "summary": "Walk-through of purged cross-validation, feature engineering, factor portfolios, and slippage-adjusted backtesting.",
        "keywords": "ml4t deep code purged cross validation factor backtesting slippage",
    },
    {
        "id": "ml4t-source-derived-tutorial",
        "title": "ML4T Source-Derived Tutorial (3rd Edition)",
        "href": "../ml4t-source-derived-tutorial.html",
        "tag": "ML4T Reference",
        "summary": "Comprehensive chapter-by-chapter engineering reference derived from Machine Learning for Trading (3rd Edition).",
        "keywords": "ml4t source derived 3rd edition reference machine learning trading",
    },
    {
        "id": "root-accounting-simulator",
        "title": "Interactive Signal-to-Fill Ledger Simulator",
        "href": "../index.html",
        "tag": "Interactive Simulator",
        "summary": "Live browser simulator demonstrating quote spread, slippage, commission, and zero-double-counting cash equity reconciliation.",
        "keywords": "interactive simulator ledger cash equity spread slippage commission",
    },
]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _load_summary() -> Dict[str, Any]:
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(
            f"Missing {SUMMARY_PATH}. Run `python3 experiments/run_all.py` first."
        )
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


def _parse_lessons() -> List[Dict[str, str]]:
    lessons: List[Dict[str, str]] = []
    for path in sorted(LESSONS_DIR.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        lines = [ln.strip() for ln in raw.splitlines()]
        title = path.stem.replace("-", " ").title()
        first_para = ""
        formula_line = ""
        gates: List[str] = []
        in_first = False
        in_gates = False
        for ln in lines:
            if ln.startswith("# "):
                title = ln[2:].strip()
            elif ln.startswith("## What Must Be Known First"):
                in_first = True
                in_gates = False
            elif ln.startswith("## Review Gates"):
                in_gates = True
                in_first = False
            elif ln.startswith("## "):
                in_first = False
                in_gates = False
            elif in_first and ln and not first_para:
                first_para = re.sub(r"\*\*([^*]+)\*\*", r"\1", ln)
            elif in_gates and ln.startswith("- "):
                gates.append(re.sub(r"\*\*([^*]+)\*\*", r"\1", ln[2:].strip()))
            elif ln.startswith("$$") and not formula_line:
                formula_line = ln.strip("$").strip()
        lessons.append(
            {
                "id": path.stem,
                "filename": path.name,
                "href": f"../lessons/{path.name}",
                "title": title,
                "summary": first_para or "First-principles trading lesson.",
                "gates": " · ".join(gates[:2]) if gates else "Verified against app.js ledger.",
                "keywords": f"lesson {path.stem} {title.lower()} {first_para.lower()}",
            }
        )
    return lessons


def build_reader_css() -> str:
    return """/* Signal Desk Quant Research & Live Lab Studio · reader.css
   Uses vendored Signal Desk tokens exclusively (Light + Dark via .ck-theme). */

*, *::before, *::after { box-sizing: border-box; }

html {
  background: var(--page);
  color: var(--ink);
  font-family: var(--font-body);
  scroll-behavior: smooth;
}

body {
  margin: 0;
  background: var(--page);
  color: var(--ink);
  line-height: 1.62;
  font-size: 17px;
  -webkit-font-smoothing: antialiased;
}

a {
  color: var(--link);
  text-decoration-thickness: 1.2px;
  text-underline-offset: 3px;
}
a:hover { color: var(--rust-dark); }
a:focus-visible, button:focus-visible, input:focus-visible {
  outline: 2px solid var(--focus);
  outline-offset: 2px;
}

.sd-wrap {
  max-width: var(--wrap-research);
  margin: 0 auto;
  padding: 0 var(--space-3);
}

/* Constellation Bar */
.sd-constellation {
  background: var(--espresso);
  color: var(--on-espresso-muted);
  border-bottom: 1px solid var(--espresso-rule);
  font: 500 12.5px/1.3 var(--font-label);
  letter-spacing: 0.08em;
  text-transform: uppercase;
}
.sd-constellation-inner {
  max-width: var(--wrap-research);
  margin: 0 auto;
  padding: 8px var(--space-3);
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px 16px;
}
.sd-constellation-nodes {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
}
.sd-node-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 2px 8px;
  border-radius: var(--radius-pill);
  border: 1px solid var(--espresso-rule);
  color: var(--on-espresso-muted);
}
.sd-node-pill.is-here {
  border-color: var(--peach);
  color: var(--on-espresso);
  background: rgba(227, 185, 143, 0.14);
}
.sd-constellation-meta {
  color: var(--peach);
  letter-spacing: 0.06em;
}

/* Sticky Navigation */
.sd-nav {
  position: sticky;
  top: 0;
  z-index: 40;
  background: var(--espresso);
  color: var(--on-espresso);
  border-bottom: 2px solid var(--rust);
}
.sd-nav-inner {
  max-width: var(--wrap-research);
  margin: 0 auto;
  padding: 10px var(--space-3);
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}
.sd-brand {
  font: 700 18px/1.15 var(--font-display);
  color: var(--on-espresso);
  text-decoration: none;
  letter-spacing: -0.01em;
}
.sd-brand span {
  color: var(--peach);
  font-weight: 500;
  font-style: italic;
}
.sd-nav-links {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  list-style: none;
  margin: 0;
  padding: 0;
}
.sd-nav-links a {
  display: inline-flex;
  align-items: center;
  min-height: 36px;
  padding: 4px 12px;
  border-radius: var(--radius-research);
  color: var(--on-espresso-muted);
  text-decoration: none;
  font: 600 14px/1.2 var(--font-label);
  letter-spacing: 0.06em;
  text-transform: uppercase;
}
.sd-nav-links a:hover {
  color: var(--on-espresso);
  background: rgba(255, 255, 255, 0.07);
}
.sd-nav-links a[aria-current="page"] {
  background: var(--rust);
  color: var(--on-rust);
}
.sd-nav-actions {
  display: flex;
  align-items: center;
  gap: 10px;
}

/* Espresso Hero */
.sd-hero {
  background: var(--espresso);
  color: var(--on-espresso);
  padding: var(--space-6) 0 var(--space-6);
  border-bottom: 3px solid var(--rust);
}
.sd-eyebrow {
  font: 600 13px/1.2 var(--font-label);
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--peach);
  margin: 0 0 12px;
}
.sd-hero h1 {
  font: 700 clamp(2rem, 4.2vw, 3.15rem)/1.08 var(--font-display);
  color: var(--on-espresso);
  margin: 0 0 16px;
  max-width: 24ch;
  letter-spacing: -0.02em;
}
.sd-hero-lead {
  font-size: 19px;
  line-height: 1.55;
  color: var(--on-espresso-muted);
  max-width: 64ch;
  margin: 0 0 var(--space-4);
}
.sd-hero-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  margin-bottom: var(--space-5);
}
.sd-cta-primary {
  display: inline-flex;
  align-items: center;
  min-height: 44px;
  padding: 0 20px;
  border-radius: var(--radius-research);
  background: var(--rust);
  color: var(--on-rust);
  font: 600 15px/1.2 var(--font-label);
  letter-spacing: 0.06em;
  text-transform: uppercase;
  text-decoration: none;
}
.sd-cta-primary:hover {
  background: var(--peach);
  color: var(--on-peach);
}
.sd-cta-secondary {
  display: inline-flex;
  align-items: center;
  min-height: 44px;
  padding: 0 18px;
  border-radius: var(--radius-research);
  border: 1.5px solid var(--on-espresso-muted);
  color: var(--on-espresso);
  font: 600 15px/1.2 var(--font-label);
  letter-spacing: 0.06em;
  text-transform: uppercase;
  text-decoration: none;
}
.sd-cta-secondary:hover {
  border-color: var(--peach);
  color: var(--peach);
}

/* 4 Live-Counted Tilted Stat Cards */
.sd-stat-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(215px, 1fr));
  gap: 18px;
  margin-top: var(--space-3);
}
.sd-stat-card {
  background: var(--paper);
  color: var(--ink);
  border: 1.5px solid var(--line-strong);
  border-top: 4px solid var(--rust);
  border-radius: var(--radius-research);
  padding: 18px 20px;
  transition: transform 0.2s ease;
}
.sd-stat-card:nth-child(1) { transform: rotate(-1.1deg); }
.sd-stat-card:nth-child(2) { transform: rotate(0.9deg); }
.sd-stat-card:nth-child(3) { transform: rotate(-0.8deg); }
.sd-stat-card:nth-child(4) { transform: rotate(1.1deg); }
.sd-stat-card:hover { transform: rotate(0deg) translateY(-2px); }
.sd-stat-label {
  font: 600 12.5px/1.2 var(--font-label);
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--muted);
  margin: 0 0 6px;
}
.sd-stat-value {
  font: 700 2.15rem/1.05 var(--font-display);
  color: var(--rust);
  margin: 0 0 6px;
  font-variant-numeric: tabular-nums;
}
.sd-stat-note {
  font-size: 14px;
  line-height: 1.4;
  color: var(--muted);
  margin: 0;
}

/* Page Sub-Hero */
.sd-subhero {
  background: var(--espresso);
  color: var(--on-espresso);
  padding: var(--space-5) 0 var(--space-4);
  border-bottom: 3px solid var(--rust);
}
.sd-subhero h1 {
  font: 700 clamp(1.85rem, 3.4vw, 2.6rem)/1.12 var(--font-display);
  margin: 0 0 10px;
}
.sd-subhero p {
  color: var(--on-espresso-muted);
  max-width: 68ch;
  margin: 0;
}

/* Main Sections */
.sd-section {
  padding: var(--space-6) 0;
  border-bottom: 1px solid var(--line);
}
.sd-section:last-of-type { border-bottom: none; }
.sd-section-head {
  margin-bottom: var(--space-3);
}
.sd-section-kicker {
  font: 600 13px/1.2 var(--font-label);
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--rust);
  margin: 0 0 6px;
}
.sd-section h2 {
  font: 700 clamp(1.45rem, 2.5vw, 2.05rem)/1.18 var(--font-display);
  margin: 0 0 8px;
  color: var(--ink);
}
.sd-section-intro {
  color: var(--muted);
  max-width: var(--measure);
  margin: 0;
}

/* SVG Stage Panels */
.sd-svg-panel {
  background: var(--paper);
  border: 1.5px solid var(--line);
  border-radius: var(--radius-research);
  padding: var(--space-3);
  overflow-x: auto;
}
.sd-svg-panel svg {
  display: block;
  width: 100%;
  height: auto;
}
.sd-svg-caption {
  font: 500 13.5px/1.45 var(--font-label);
  color: var(--muted);
  margin: 12px 0 0;
}

/* 6 Question-Driven Doors */
.sd-doors {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  gap: 18px;
}
.sd-door {
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  background: var(--paper);
  border: 1.5px solid var(--line);
  border-left: 4px solid var(--rust);
  border-radius: var(--radius-research);
  padding: 20px 22px;
  text-decoration: none;
  color: var(--ink);
  transition: border-color 0.15s ease, background 0.15s ease;
}
.sd-door:hover {
  border-color: var(--rust);
  background: var(--peach-soft);
  color: var(--ink);
}
.sd-door-num {
  font: 600 12px/1.2 var(--font-label);
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--rust);
  margin-bottom: 6px;
}
.sd-door h3 {
  font: 700 1.18rem/1.28 var(--font-display);
  margin: 0 0 8px;
  color: var(--ink);
}
.sd-door p {
  font-size: 15px;
  color: var(--muted);
  margin: 0 0 12px;
}
.sd-door-dest {
  font: 600 13px/1.2 var(--font-label);
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--rust);
}

/* Lab Cards & Charts */
.sd-lab-card {
  background: var(--paper);
  border: 1.5px solid var(--line);
  border-radius: var(--radius-research);
  padding: var(--space-4);
  margin-bottom: var(--space-4);
}
.sd-lab-head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 12px;
  border-bottom: 1px solid var(--line);
  padding-bottom: 14px;
  margin-bottom: 18px;
}
.sd-lab-head h2 {
  font: 700 1.45rem/1.2 var(--font-display);
  margin: 0;
}
.sd-lab-head > div { min-width: 0; flex: 1 1 16rem; }
.sd-lab-head .sd-section-kicker { overflow-wrap: anywhere; }
.sd-badge {
  display: inline-flex;
  align-items: center;
  padding: 3px 10px;
  border-radius: var(--radius-pill);
  font: 600 12px/1.2 var(--font-label);
  letter-spacing: 0.08em;
  text-transform: uppercase;
  background: var(--sand);
  color: var(--ink);
  border: 1px solid var(--line-strong);
}
.sd-badge.is-pass {
  background: var(--peach-soft);
  border-color: var(--rust);
  color: var(--rust-dark);
}
.sd-badge.is-warn {
  background: var(--hold-wash);
  border-color: var(--hold);
  color: var(--hold);
}
.sd-chart-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
  gap: 20px;
  margin: 18px 0;
}
.sd-chart-box {
  background: var(--page);
  border: 1px solid var(--line);
  border-radius: var(--radius-research);
  padding: 16px;
}
.sd-chart-box figure {
  margin: 0;
}
.sd-chart-title {
  font: 600 15px/1.3 var(--font-label);
  letter-spacing: 0.02em;
  color: var(--ink);
  margin: 0 0 4px;
}
.sd-chart-desc {
  font-size: 14px;
  color: var(--muted);
  margin: 0 0 12px;
}
.sd-noscript-table {
  margin-top: 8px;
  font-size: 13.5px;
}

/* Data Tables */
.sd-table-wrap {
  overflow-x: auto;
  margin: 16px 0;
}
table.sd-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 15px;
  background: var(--paper);
}
table.sd-table th {
  text-align: left;
  padding: 10px 12px;
  background: var(--sand);
  border-bottom: 2px solid var(--line-strong);
  font: 600 13px/1.25 var(--font-label);
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--ink);
}
table.sd-table td {
  padding: 10px 12px;
  border-bottom: 1px solid var(--line);
  vertical-align: top;
  font-variant-numeric: tabular-nums;
}
table.sd-table tr:last-child td { border-bottom: none; }

/* Bridge Comparison Grid (Regimes) */
.sd-bridge-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
  gap: 18px;
}
.sd-bridge-card {
  background: var(--paper);
  border: 1.5px solid var(--line);
  border-top: 4px solid var(--line-strong);
  border-radius: var(--radius-research);
  padding: 20px;
}
.sd-bridge-card.is-stress {
  border-top-color: var(--rust);
}
.sd-bridge-card h3 {
  font: 700 1.15rem/1.25 var(--font-display);
  margin: 0 0 8px;
}
.sd-kv {
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 6px 12px;
  margin: 12px 0 0;
  padding-top: 10px;
  border-top: 1px solid var(--line);
  font-size: 14.5px;
}
.sd-kv dt { color: var(--muted); }
.sd-kv dd { margin: 0; font-weight: 600; font-variant-numeric: tabular-nums; }

/* 4-Beat Conceptual Arcs (Deep Reads) */
.sd-arc {
  background: var(--paper);
  border: 1.5px solid var(--line);
  border-radius: var(--radius-research);
  padding: var(--space-4);
  margin-bottom: var(--space-3);
}
.sd-arc h3 {
  font: 700 1.35rem/1.22 var(--font-display);
  margin: 0 0 14px;
}
.sd-beats {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 14px;
}
.sd-beat {
  background: var(--page);
  border: 1px solid var(--line);
  border-left: 3px solid var(--line-strong);
  border-radius: var(--radius-mark);
  padding: 14px 16px;
}
.sd-beat.is-proof { border-left-color: var(--rust); }
.sd-beat-tag {
  font: 600 12px/1.2 var(--font-label);
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--rust);
  margin: 0 0 6px;
}
.sd-beat p {
  font-size: 14.5px;
  margin: 0;
  color: var(--ink);
}

/* Explorer Controls & Cards */
.sd-explorer-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 12px;
  margin-bottom: var(--space-3);
  padding: 16px;
  background: var(--paper);
  border: 1.5px solid var(--line);
  border-radius: var(--radius-research);
}
.sd-search {
  flex: 1 1 260px;
  min-height: 44px;
  padding: 8px 14px;
  border: 1.5px solid var(--control-border);
  border-radius: var(--radius-research);
  background: var(--page);
  color: var(--ink);
  font: 400 16px/1.3 var(--font-body);
}
.sd-filter-group {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}
.sd-filter-btn {
  min-height: 40px;
  padding: 0 14px;
  border-radius: var(--radius-pill);
  border: 1.5px solid var(--control-border);
  background: var(--page);
  color: var(--ink);
  font: 600 13px/1.2 var(--font-label);
  letter-spacing: 0.06em;
  text-transform: uppercase;
  cursor: pointer;
}
.sd-filter-btn[aria-pressed="true"] {
  background: var(--rust);
  border-color: var(--rust);
  color: var(--on-rust);
}
.sd-explorer-count {
  font: 600 13.5px/1.2 var(--font-label);
  color: var(--muted);
  margin: 0 0 16px;
  letter-spacing: 0.05em;
  text-transform: uppercase;
}
.sd-card-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  gap: 18px;
}
.sd-item-card {
  background: var(--paper);
  border: 1.5px solid var(--line);
  border-radius: var(--radius-research);
  padding: 20px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 10px;
}
.sd-item-card[hidden] { display: none; }
.sd-item-card h3 {
  font: 700 1.15rem/1.25 var(--font-display);
  margin: 6px 0 4px;
}
.sd-item-card p {
  font-size: 15px;
  color: var(--muted);
  margin: 0;
}
.sd-item-meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding-top: 10px;
  border-top: 1px solid var(--line);
  font: 600 13px/1.2 var(--font-label);
  letter-spacing: 0.05em;
  text-transform: uppercase;
}

/* Footer */
.sd-footer {
  background: var(--sand);
  border-top: 1.5px solid var(--line-strong);
  padding: var(--space-4) 0;
  font-size: 14px;
  color: var(--muted);
}
.sd-footer-inner {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}
.sd-mono {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 13px;
}

@media (max-width: 720px) {
  .sd-wrap, .sd-nav-inner, .sd-constellation-inner { padding-left: 16px; padding-right: 16px; }
  .sd-stat-card:nth-child(n) { transform: none; }
  .sd-chart-grid { grid-template-columns: 1fr; }
}
"""


def _page_shell(
    title: str,
    active_key: str,
    body_html: str,
    summary_sha: str,
    extra_script: str = "",
) -> str:
    nav_links = "\n".join(
        f'          <li><a href="{href}"'
        + (' aria-current="page"' if key == active_key else "")
        + f">{label}</a></li>"
        for href, label, key in NAV_ITEMS
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{_esc(title)} · Signal Desk Quant Studio</title>
  <link rel="stylesheet" href="kit/tokens.css">
  <link rel="stylesheet" href="kit/boards.css">
  <link rel="stylesheet" href="kit/course.css">
  <link rel="stylesheet" href="reader.css">
  <script src="kit/course.js" defer></script>
  <script src="kit/charts.js" defer></script>
</head>
<body>
  <div class="sd-constellation" role="banner" aria-label="Quant Constellation">
    <div class="sd-constellation-inner">
      <div class="sd-constellation-nodes">
        <span>Signal Desk Constellation</span>
        <span class="sd-node-pill is-here">Algorithmic Trading First Principles</span>
        <span class="sd-node-pill">Damodaran Valuation Canon</span>
        <span class="sd-node-pill">Sovereign Investing OS</span>
      </div>
      <div class="sd-constellation-meta">Zero-CDN · Pure Stdlib · Deterministic Labs</div>
    </div>
  </div>

  <header class="sd-nav">
    <div class="sd-nav-inner">
      <a class="sd-brand" href="index.html">Signal Desk <span>Quant Studio</span></a>
      <nav aria-label="Primary">
        <ul class="sd-nav-links">
{nav_links}
        </ul>
      </nav>
      <div class="sd-nav-actions">
        <button type="button" class="ck-theme" aria-label="Cycle color theme">Theme: auto</button>
      </div>
    </div>
  </header>

  <main>
{body_html}
  </main>

  <footer class="sd-footer">
    <div class="sd-wrap sd-footer-inner">
      <div>Algorithmic Trading First Principles · Signal Desk Quant Studio (v56.0)</div>
      <div class="sd-mono">summary.json sha256: {_esc(summary_sha[:16])} · <a href="manifest.json">manifest.json</a></div>
    </div>
  </footer>
{extra_script}
</body>
</html>
"""


def _render_chart_card(spec: Dict[str, Any]) -> str:
    chart_json = json.dumps(spec, sort_keys=True)
    # No-JS fallback table inside <noscript>
    rows = "\n".join(
        f"              <tr><td>{_esc(item['label'])}</td><td>{_esc(item.get('display', item['value']))}</td></tr>"
        for item in spec["items"]
    )
    return f"""        <div class="sd-chart-box" id="chart-{_esc(spec['id'])}">
          <p class="sd-chart-title">{_esc(spec['title'])}</p>
          <p class="sd-chart-desc">{_esc(spec['desc'])}</p>
          <figure data-chart><script type="application/json">{chart_json}</script></figure>
          <noscript>
            <table class="sd-table sd-noscript-table">
              <thead><tr><th>Series</th><th>Measured Value</th></tr></thead>
              <tbody>
{rows}
              </tbody>
            </table>
          </noscript>
        </div>"""


def _pipeline_svg(summary: Dict[str, Any]) -> str:
    h = summary["headline"]
    return f"""<svg viewBox="0 0 1160 360" role="img" aria-label="Quant Research-to-Capital Pipeline from Market Quotes to Autonomous Ensemble Allocation" xmlns="http://www.w3.org/2000/svg">
  <rect x="0" y="0" width="1160" height="360" rx="6" fill="var(--paper)"/>
  <!-- Header label -->
  <text x="28" y="34" fill="var(--muted)" font-family="var(--font-label)" font-size="13" font-weight="600" letter-spacing="1.4">QUANT RESEARCH-TO-CAPITAL PIPELINE · MEASURED OOS GATES</text>
  <line x1="28" y1="48" x2="1132" y2="48" stroke="var(--line)" stroke-width="1.5"/>

  <!-- Connectors -->
  <g stroke="var(--line-strong)" stroke-width="2" fill="none">
    <line x1="208" y1="158" x2="246" y2="158"/>
    <line x1="426" y1="158" x2="464" y2="158"/>
    <line x1="654" y1="158" x2="692" y2="158"/>
    <line x1="872" y1="158" x2="910" y2="158"/>
  </g>
  <!-- Arrowheads -->
  <g fill="var(--line-strong)">
    <polygon points="246,158 236,152 236,164"/>
    <polygon points="464,158 454,152 454,164"/>
    <polygon points="692,158 682,152 682,164"/>
    <polygon points="910,158 900,152 900,164"/>
  </g>

  <!-- Stage 1: Market Object -->
  <rect x="28" y="88" width="180" height="140" rx="6" fill="var(--page)" stroke="var(--line-strong)" stroke-width="1.5"/>
  <text x="44" y="114" fill="var(--muted)" font-family="var(--font-label)" font-size="12" font-weight="600">01 · MARKET OBJECT</text>
  <text x="44" y="140" fill="var(--ink)" font-family="var(--font-display)" font-size="18" font-weight="700">Quotes &amp; Ledger</text>
  <text x="44" y="166" fill="var(--muted)" font-family="var(--font-body)" font-size="13">Two-sided bid/ask,</text>
  <text x="44" y="184" fill="var(--muted)" font-family="var(--font-body)" font-size="13">point-in-time joins,</text>
  <text x="44" y="202" fill="var(--muted)" font-family="var(--font-body)" font-size="13">zero double-count.</text>

  <!-- Stage 2: Signal & Meta-Label -->
  <rect x="246" y="88" width="180" height="140" rx="6" fill="var(--page)" stroke="var(--line-strong)" stroke-width="1.5"/>
  <text x="262" y="114" fill="var(--muted)" font-family="var(--font-label)" font-size="12" font-weight="600">02 · SIGNAL &amp; FILTER</text>
  <text x="262" y="140" fill="var(--ink)" font-family="var(--font-display)" font-size="18" font-weight="700">Meta-Labeling</text>
  <text x="262" y="166" fill="var(--muted)" font-family="var(--font-body)" font-size="13">Triple-Barrier + L2,</text>
  <text x="262" y="184" fill="var(--muted)" font-family="var(--font-body)" font-size="13">F1 lift +{h['meta_labeling_f1_lift']:.3f},</text>
  <text x="262" y="202" fill="var(--muted)" font-family="var(--font-body)" font-size="13">3/3 noise pruned.</text>

  <!-- Stage 3: FOCAL RUST ACCENT (Single Rust Accent Gate) -->
  <rect x="464" y="76" width="190" height="164" rx="6" fill="var(--peach-soft)" stroke="var(--rust)" stroke-width="2.5"/>
  <rect x="464" y="76" width="190" height="8" rx="2" fill="var(--rust)"/>
  <text x="480" y="110" fill="var(--rust)" font-family="var(--font-label)" font-size="12" font-weight="600">03 · FALSIFICATION GATE</text>
  <text x="480" y="138" fill="var(--ink)" font-family="var(--font-display)" font-size="19" font-weight="700">Purged OOS &amp; CUSUM</text>
  <text x="480" y="166" fill="var(--ink)" font-family="var(--font-body)" font-size="13">DSR / PBO / ADF checks,</text>
  <text x="480" y="184" fill="var(--ink)" font-family="var(--font-body)" font-size="13">100% decoys rejected,</text>
  <text x="480" y="202" fill="var(--ink)" font-family="var(--font-body)" font-size="13">CUSUM decay retired.</text>
  <text x="480" y="224" fill="var(--rust)" font-family="var(--font-label)" font-size="12" font-weight="600">SINGLE PROMOTION BARRIER</text>

  <!-- Stage 4: Portfolio & Impact -->
  <rect x="692" y="88" width="180" height="140" rx="6" fill="var(--page)" stroke="var(--line-strong)" stroke-width="1.5"/>
  <text x="708" y="114" fill="var(--muted)" font-family="var(--font-label)" font-size="12" font-weight="600">04 · ALLOCATION &amp; COST</text>
  <text x="708" y="140" fill="var(--ink)" font-family="var(--font-display)" font-size="18" font-weight="700">HRP &amp; Impact</text>
  <text x="708" y="166" fill="var(--muted)" font-family="var(--font-body)" font-size="13">HRP -{h['hrp_variance_reduction_pct']:.1f}% OOS var,</text>
  <text x="708" y="184" fill="var(--muted)" font-family="var(--font-body)" font-size="13">Almgren-Chriss IS,</text>
  <text x="708" y="202" fill="var(--muted)" font-family="var(--font-body)" font-size="13">ADV capacity caps.</text>

  <!-- Stage 5: Live Ensemble -->
  <rect x="910" y="88" width="222" height="140" rx="6" fill="var(--espresso)" stroke="var(--espresso-rule)" stroke-width="1.5"/>
  <text x="928" y="114" fill="var(--peach)" font-family="var(--font-label)" font-size="12" font-weight="600">05 · LIVE CAPITAL</text>
  <text x="928" y="140" fill="var(--on-espresso)" font-family="var(--font-display)" font-size="18" font-weight="700">Ensemble Sharpe {h['ensemble_net_sharpe']:.3f}</text>
  <text x="928" y="166" fill="var(--on-espresso-muted)" font-family="var(--font-body)" font-size="13">4 active sleeves funded,</text>
  <text x="928" y="184" fill="var(--on-espresso-muted)" font-family="var(--font-body)" font-size="13">1 decoy at 0.0% weight,</text>
  <text x="928" y="202" fill="var(--on-espresso-muted)" font-family="var(--font-body)" font-size="13">6/6 lab gates verified.</text>

  <!-- Bottom feedback loop (CUSUM retirement back to gate) -->
  <path d="M 1020 228 L 1020 302 L 559 302 L 559 242" fill="none" stroke="var(--line-strong)" stroke-width="1.6" stroke-dasharray="6 4"/>
  <polygon points="559,240 553,250 565,250" fill="var(--line-strong)"/>
  <rect x="650" y="286" width="286" height="30" rx="4" fill="var(--sand)" stroke="var(--line)" stroke-width="1"/>
  <text x="793" y="305" text-anchor="middle" fill="var(--ink)" font-family="var(--font-label)" font-size="12.5" font-weight="600">ONLINE CUSUM FEEDBACK: RETIRE DECAYING SLEEVES TO 0%</text>

  <!-- Footer legend -->
  <text x="28" y="340" fill="var(--muted)" font-family="var(--font-label)" font-size="12">All metrics generated deterministically by experiments/run_all.py · seed=2026 · Zero external APIs or GPU required.</text>
</svg>"""


def _reading_depth_ladder_svg() -> str:
    return """<svg viewBox="0 0 1160 220" role="img" aria-label="4-Layer Reading-Depth Ladder from Start to Deep Code" xmlns="http://www.w3.org/2000/svg">
  <rect x="0" y="0" width="1160" height="220" rx="6" fill="var(--paper)"/>
  <text x="24" y="30" fill="var(--muted)" font-family="var(--font-label)" font-size="12.5" font-weight="600" letter-spacing="1.2">READING-DEPTH LADDER · CHOOSE YOUR ENTRY LAYER</text>

  <!-- Step 1 -->
  <rect x="24" y="130" width="260" height="66" rx="6" fill="var(--page)" stroke="var(--line-strong)" stroke-width="1.5"/>
  <text x="40" y="154" fill="var(--rust)" font-family="var(--font-label)" font-size="12" font-weight="600">LAYER 1 · 3 MIN</text>
  <text x="40" y="178" fill="var(--ink)" font-family="var(--font-display)" font-size="17" font-weight="700">Start &amp; Pipeline Map</text>

  <!-- Step 2 -->
  <rect x="308" y="102" width="260" height="94" rx="6" fill="var(--page)" stroke="var(--line-strong)" stroke-width="1.5"/>
  <text x="324" y="128" fill="var(--rust)" font-family="var(--font-label)" font-size="12" font-weight="600">LAYER 2 · 10 MIN</text>
  <text x="324" y="152" fill="var(--ink)" font-family="var(--font-display)" font-size="17" font-weight="700">Live Verification Labs</text>
  <text x="324" y="176" fill="var(--muted)" font-family="var(--font-body)" font-size="13">6 labs · charts.js OOS proofs</text>

  <!-- Step 3 -->
  <rect x="592" y="74" width="260" height="122" rx="6" fill="var(--page)" stroke="var(--line-strong)" stroke-width="1.5"/>
  <text x="608" y="100" fill="var(--rust)" font-family="var(--font-label)" font-size="12" font-weight="600">LAYER 3 · 15 MIN</text>
  <text x="608" y="124" fill="var(--ink)" font-family="var(--font-display)" font-size="17" font-weight="700">Regimes &amp; Microstructure</text>
  <text x="608" y="148" fill="var(--muted)" font-family="var(--font-body)" font-size="13">Spread, borrow, impact,</text>
  <text x="608" y="168" fill="var(--muted)" font-family="var(--font-body)" font-size="13">and CUSUM decay stress</text>

  <!-- Step 4 -->
  <rect x="876" y="46" width="260" height="150" rx="6" fill="var(--peach-soft)" stroke="var(--rust)" stroke-width="2"/>
  <text x="892" y="74" fill="var(--rust)" font-family="var(--font-label)" font-size="12" font-weight="600">LAYER 4 · 45+ MIN</text>
  <text x="892" y="98" fill="var(--ink)" font-family="var(--font-display)" font-size="17" font-weight="700">Deep Reads &amp; ML4T Code</text>
  <text x="892" y="122" fill="var(--ink)" font-family="var(--font-body)" font-size="13">4-beat conceptual arcs,</text>
  <text x="892" y="142" fill="var(--ink)" font-family="var(--font-body)" font-size="13">course lessons, and full</text>
  <text x="892" y="162" fill="var(--ink)" font-family="var(--font-body)" font-size="13">ML4T source tutorials</text>
</svg>"""


def build_index_html(summary: Dict[str, Any]) -> str:
    h = summary["headline"]
    body = f"""    <section class="sd-hero">
      <div class="sd-wrap">
        <p class="sd-eyebrow">Algorithmic Trading First Principles · Track 2 (v56.0)</p>
        <h1>From Market Quotes to Self-Pruning Capital Allocation</h1>
        <p class="sd-hero-lead">
          Six deterministic, zero-GPU Python labs verifying every link between raw quotes,
          purged walk-forward validation, cointegration screening, meta-labeling,
          Hierarchical Risk Parity, Almgren-Chriss execution, and online CUSUM decay retirement.
        </p>
        <div class="sd-hero-actions">
          <a class="sd-cta-primary" href="labs.html">Open Live Lab Studio</a>
          <a class="sd-cta-secondary" href="regimes.html">Inspect 4-Regime Bridge</a>
          <a class="sd-cta-secondary" href="explorer.html">Search All Modules</a>
        </div>

        <div class="sd-stat-grid" aria-label="Measured lab headlines">
          <article class="sd-stat-card">
            <p class="sd-stat-label">Ensemble OOS Net Sharpe</p>
            <p class="sd-stat-value">{h['ensemble_net_sharpe']:.3f}</p>
            <p class="sd-stat-note">Beats best single sleeve ({h['best_single_sleeve_net_sharpe']:.3f}) net of turnover costs.</p>
          </article>
          <article class="sd-stat-card">
            <p class="sd-stat-label">HRP Variance Reduction</p>
            <p class="sd-stat-value">{h['hrp_variance_reduction_pct']:.2f}%</p>
            <p class="sd-stat-note">Lower OOS variance vs. unconstrained Markowitz across 25 MC trials.</p>
          </article>
          <article class="sd-stat-card">
            <p class="sd-stat-label">Decoys Retired / Rejected</p>
            <p class="sd-stat-value">{h['cusum_decoys_retired_pct']:.0f}%</p>
            <p class="sd-stat-note">3/3 stat-arb decoys, 3/3 noise features, and 1/1 decaying sleeve pruned.</p>
          </article>
          <article class="sd-stat-card">
            <p class="sd-stat-label">Meta-Labeling F1 Lift</p>
            <p class="sd-stat-value">+{h['meta_labeling_f1_lift']:.3f}</p>
            <p class="sd-stat-note">OOS F1 rises from 0.650 to 0.786; calibrated Net Sharpe reaches {h['meta_labeling_net_sharpe']:.2f}.</p>
          </article>
        </div>
      </div>
    </section>

    <section class="sd-section">
      <div class="sd-wrap">
        <div class="sd-section-head">
          <p class="sd-section-kicker">Architecture</p>
          <h2>Quant Research-to-Capital Pipeline</h2>
          <p class="sd-section-intro">
            Every strategy hypothesis must clear the single promotion barrier in rust:
            purged out-of-sample testing, decoy rejection, and live CUSUM decay monitoring.
          </p>
        </div>
        <div class="sd-svg-panel">
          {_pipeline_svg(summary)}
          <p class="sd-svg-caption">
            Figure 1. End-to-end deterministic workflow across all {h['labs_executed']} production labs ({h['labs_passed']}/{h['labs_executed']} gates passing).
          </p>
        </div>
      </div>
    </section>

    <section class="sd-section">
      <div class="sd-wrap">
        <div class="sd-section-head">
          <p class="sd-section-kicker">Navigation</p>
          <h2>Reading-Depth Ladder</h2>
          <p class="sd-section-intro">
            Start with the pipeline overview, inspect measured lab charts, stress-test microstructure
            assumptions across regimes, or drop straight into the 4-beat conceptual arcs and ML4T code.
          </p>
        </div>
        <div class="sd-svg-panel">
          {_reading_depth_ladder_svg()}
        </div>
      </div>
    </section>

    <section class="sd-section">
      <div class="sd-wrap">
        <div class="sd-section-head">
          <p class="sd-section-kicker">Six Question-Driven Doors</p>
          <h2>Where Do You Want to Interrogate the System?</h2>
        </div>
        <div class="sd-doors">
          <a class="sd-door" href="labs.html#lab-autonomous_alpha_ensemble_lab">
            <div>
              <div class="sd-door-num">Door 01 · Ensemble &amp; Decay</div>
              <h3>How does the ensemble reach {h['ensemble_net_sharpe']:.3f} Sharpe while retiring decaying sleeves?</h3>
              <p>Inspect regime-conditioned risk-parity weights and the online CUSUM detector that cuts the overfit decoy to 0.0% weight at bar 354.</p>
            </div>
            <span class="sd-door-dest">Open Ensemble Lab &rarr;</span>
          </a>
          <a class="sd-door" href="labs.html#lab-portfolio_optimization_impact_lab">
            <div>
              <div class="sd-door-num">Door 02 · Allocation &amp; Impact</div>
              <h3>Why does HRP beat Markowitz out-of-sample and where do capacity ceilings bind?</h3>
              <p>Compare 25-trial OOS variance (-{h['hrp_variance_reduction_pct']:.2f}%), Almgren-Chriss Implementation Shortfall vs. TWAP/VWAP, and ADV ceilings.</p>
            </div>
            <span class="sd-door-dest">Open Portfolio &amp; Impact Lab &rarr;</span>
          </a>
          <a class="sd-door" href="labs.html#lab-stat_arb_cointegration_lab">
            <div>
              <div class="sd-door-num">Door 03 · Cointegration</div>
              <h3>How do we separate real cointegrated spreads from spurious random-walk decoys?</h3>
              <p>Check Engle-Granger OOS ADF statistics, Ornstein-Uhlenbeck half-life recovery, and Kalman hedge tracking ({h['kalman_rmse_improvement_ratio']:.1f}x lower RMSE).</p>
            </div>
            <span class="sd-door-dest">Open Stat-Arb Lab &rarr;</span>
          </a>
          <a class="sd-door" href="labs.html#lab-meta_labeling_bet_sizing_lab">
            <div>
              <div class="sd-door-num">Door 04 · Meta-Labeling</div>
              <h3>How much precision and Sharpe does a secondary meta-model add over a raw signal?</h3>
              <p>Trace Triple-Barrier labeling, Gaussian-CDF bet sizing, purged MDA feature pruning, and the +{h['meta_labeling_f1_lift']:.3f} OOS F1 lift.</p>
            </div>
            <span class="sd-door-dest">Open Meta-Labeling Lab &rarr;</span>
          </a>
          <a class="sd-door" href="regimes.html">
            <div>
              <div class="sd-door-num">Door 05 · Stress Bridge</div>
              <h3>What breaks when calm-market backtest assumptions hit a Credit Crunch?</h3>
              <p>Contrast naive midpoint fills against 2.25x execution friction, 2.0x short borrow, Almgren-Chriss impact, and live CUSUM decay.</p>
            </div>
            <span class="sd-door-dest">Open 4-Regime Bridge &rarr;</span>
          </a>
          <a class="sd-door" href="deep-reads.html">
            <div>
              <div class="sd-door-num">Door 06 · First Principles</div>
              <h3>How do the 4-beat conceptual arcs connect to the ML4T tutorials and ledger simulator?</h3>
              <p>Read the four core lessons (Market Object, Signal-to-Order, Ledger Accounting, Risk Sizing) and jump into the ML4T deep code writeups.</p>
            </div>
            <span class="sd-door-dest">Open Deep Reads &rarr;</span>
          </a>
        </div>
      </div>
    </section>
"""
    return _page_shell("Start", "start", body, summary["sha256"])


def build_labs_html(summary: Dict[str, Any]) -> str:
    labs = summary["labs"]
    charts_by_lab = summary["charts_by_lab"]
    h = summary["headline"]

    lab_order = [
        "autonomous_alpha_ensemble_lab",
        "portfolio_optimization_impact_lab",
        "stat_arb_cointegration_lab",
        "meta_labeling_bet_sizing_lab",
        "purged_walkforward_alpha_suite",
        "multi_regime_strategy_factory",
    ]

    lab_blocks: List[str] = []
    for lab_key in lab_order:
        lab = labs[lab_key]
        charts = charts_by_lab.get(lab_key, [])
        charts_html = "\n".join(_render_chart_card(c) for c in charts)
        gate_badge = (
            '<span class="sd-badge is-pass">ALL GATES PASS</span>'
            if lab["all_gates_passed"]
            else '<span class="sd-badge is-warn">CHECK GATES</span>'
        )

        # Build concise measured table per lab
        if lab_key == "autonomous_alpha_ensemble_lab":
            rows = "\n".join(
                f"<tr><td>{_esc(s['sleeve_id'])}</td><td>{_esc(s['status'])}</td>"
                f"<td>{s['target_weight']*100:.1f}%</td><td>{s['cusum_max']:.2f} / {s['cusum_threshold']:.1f}</td>"
                f"<td>{s['oos_net_sharpe']:.3f}</td></tr>"
                for s in lab["sleeves"]
            )
            detail_html = f"""          <div class="sd-table-wrap">
            <table class="sd-table">
              <thead><tr><th>Sleeve</th><th>Status</th><th>Target Weight</th><th>Peak CUSUM / Gate</th><th>OOS Net Sharpe</th></tr></thead>
              <tbody>{rows}</tbody>
            </table>
          </div>"""
        elif lab_key == "portfolio_optimization_impact_lab":
            rows = "\n".join(
                f"<tr><td>{_esc(s['strategy_name'])}</td><td>{s['gross_alpha_bps_annual']:.0f} bps</td>"
                f"<td>${s['max_deployable_aum_usd']/1e6:,.1f}M</td><td>{_esc(s['binding_constraint'])}</td>"
                f"<td>{s['net_alpha_bps_at_ceiling']:.1f} bps</td></tr>"
                for s in lab["capacity_ceilings"]
            )
            detail_html = f"""          <div class="sd-table-wrap">
            <table class="sd-table">
              <thead><tr><th>Strategy</th><th>Gross Alpha</th><th>Max Deployable AUM</th><th>Binding Constraint</th><th>Net Alpha @ Ceiling</th></tr></thead>
              <tbody>{rows}</tbody>
            </table>
          </div>"""
        elif lab_key == "stat_arb_cointegration_lab":
            rows = "\n".join(
                f"<tr><td>{_esc(p['pair_id'])}</td><td>Cointegrated</td><td>{p['in_sample_adf']:.2f}</td>"
                f"<td>{p['oos_adf']:.2f}</td><td>{p['oos_net_sharpe']:.3f}</td><td>Promoted</td></tr>"
                for p in lab["cointegrated_pairs"]
            ) + "\n".join(
                f"<tr><td>{_esc(d['pair_id'])}</td><td>Decoy Control</td><td>{d['in_sample_adf']:.2f}</td>"
                f"<td>{d['oos_adf']:.2f}</td><td>{d['oos_net_sharpe']:.3f}</td><td>Rejected</td></tr>"
                for d in lab["decoy_controls"]
            )
            k = lab["kalman_hedge_tracking"]
            detail_html = f"""          <p><strong>Kalman vs. Static OLS Drifting Beta RMSE:</strong>
            Kalman <code>{k['drifting_kalman_oos_beta_rmse']:.4f}</code> vs. Static OLS <code>{k['drifting_static_ols_oos_beta_rmse']:.4f}</code>
            (<strong>{k['kalman_rmse_improvement_ratio']:.2f}x</strong> tracking improvement).</p>
          <div class="sd-table-wrap">
            <table class="sd-table">
              <thead><tr><th>Pair</th><th>Class</th><th>IS ADF</th><th>OOS ADF</th><th>OOS Net Sharpe</th><th>Decision</th></tr></thead>
              <tbody>{rows}</tbody>
            </table>
          </div>"""
        elif lab_key == "meta_labeling_bet_sizing_lab":
            rp = lab["raw_primary"]
            mf = lab["meta_labeled_fixed"]
            mc = lab["meta_labeled_calibrated"]
            detail_html = f"""          <div class="sd-table-wrap">
            <table class="sd-table">
              <thead><tr><th>Policy</th><th>Trades</th><th>Precision</th><th>Recall</th><th>OOS F1</th><th>OOS Net Sharpe</th></tr></thead>
              <tbody>
                <tr><td>Raw Primary Signal</td><td>{rp['trades_taken']}</td><td>{rp['precision']:.3f}</td><td>{rp['recall']:.3f}</td><td>{rp['f1']:.3f}</td><td>{rp['net_sharpe']:.3f}</td></tr>
                <tr><td>Meta-Labeled (Fixed Size)</td><td>{mf['trades_taken']}</td><td>{mf['precision']:.3f}</td><td>{mf['recall']:.3f}</td><td>{mf['f1']:.3f}</td><td>{mf['net_sharpe']:.3f}</td></tr>
                <tr><td>Meta-Labeled (Calibrated CDF)</td><td>{mc['trades_taken']}</td><td>{mc['precision']:.3f}</td><td>{mc['recall']:.3f}</td><td>{mc['f1']:.3f}</td><td>{mc['net_sharpe']:.3f}</td></tr>
              </tbody>
            </table>
          </div>
          <p><strong>Purged MDA Feature Pruning:</strong> Retained <code>{_esc(', '.join(lab['purged_mda_retained']))}</code> · Pruned <code>{_esc(', '.join(lab['purged_mda_pruned']))}</code>.</p>"""
        elif lab_key == "purged_walkforward_alpha_suite":
            rows = "\n".join(
                f"<tr><td>{_esc(c['name'])}</td><td>{_esc(c['role'])}</td><td>{c['net_sharpe']:.3f}</td>"
                f"<td>{c['net_cagr']*100:.2f}%</td><td>{c['net_max_drawdown']*100:.2f}%</td><td>{c['pbo']:.2f}</td></tr>"
                for c in lab["candidates"]
            )
            detail_html = f"""          <div class="sd-table-wrap">
            <table class="sd-table">
              <thead><tr><th>Hypothesis</th><th>Role</th><th>OOS Net Sharpe</th><th>Net CAGR</th><th>Max DD</th><th>PBO</th></tr></thead>
              <tbody>{rows}</tbody>
            </table>
          </div>"""
        else:
            gs = lab["gate_summary"]
            rows = "\n".join(
                f"<tr><td>{_esc(v['label'])}</td><td>{_esc(v['investing_os_alias'])}</td>"
                f"<td>{v['cost_multiplier']:.2f}x</td><td>{v['borrow_multiplier']:.2f}x</td>"
                f"<td>{v['market_vol_monthly']*100:.1f}%</td></tr>"
                for v in lab["regimes"].values()
            )
            detail_html = f"""          <p><strong>DSR / PBO Gate Summary:</strong> {gs['exported_strategy_count']}/{gs['canonical_strategies_tested']} canonical sleeves promoted · {gs['noise_controls_rejected']}/{gs['noise_controls_tested']} noise controls rejected ({gs['noise_rejection_rate']*100:.0f}%).</p>
          <div class="sd-table-wrap">
            <table class="sd-table">
              <thead><tr><th>Regime</th><th>Investing OS Alias</th><th>Exec Cost Mult</th><th>Borrow Mult</th><th>Monthly Vol</th></tr></thead>
              <tbody>{rows}</tbody>
            </table>
          </div>"""

        lab_blocks.append(f"""        <article class="sd-lab-card" id="lab-{_esc(lab_key)}">
          <div class="sd-lab-head">
            <div>
              <p class="sd-section-kicker">{_esc(lab['script'])} · {_esc(lab['schema_version'])}</p>
              <h2>{_esc(lab['title'])}</h2>
            </div>
            {gate_badge}
          </div>
          <div class="sd-chart-grid">
{charts_html}
          </div>
{detail_html}
        </article>""")

    body = f"""    <section class="sd-subhero">
      <div class="sd-wrap">
        <p class="sd-eyebrow">Layer 2 · Interactive Lab Studio</p>
        <h1>Measured Out-of-Sample Lab Results</h1>
        <p>
          All {h['labs_executed']} production quant labs executed deterministically via
          <code>experiments/run_all.py</code> (seed=2026). Every chart below is rendered locally
          by vendored <code>kit/charts.js</code> directly from <code>experiments/results/summary.json</code>.
        </p>
      </div>
    </section>

    <section class="sd-section">
      <div class="sd-wrap">
{chr(10).join(lab_blocks)}
      </div>
    </section>
"""
    return _page_shell("Labs", "labs", body, summary["sha256"])


def build_regimes_html(summary: Dict[str, Any]) -> str:
    mr = summary["labs"]["multi_regime_strategy_factory"]
    pi = summary["labs"]["portfolio_optimization_impact_lab"]
    ae = summary["labs"]["autonomous_alpha_ensemble_lab"]
    sa = summary["labs"]["stat_arb_cointegration_lab"]

    regime_cards = []
    for rkey, r in mr["regimes"].items():
        is_stress = r["cost_multiplier"] >= 1.5
        cls = "sd-bridge-card is-stress" if is_stress else "sd-bridge-card"
        regime_cards.append(f"""          <article class="{cls}">
            <p class="sd-section-kicker">{_esc(r['investing_os_alias'])}</p>
            <h3>{_esc(r['label'])}</h3>
            <dl class="sd-kv">
              <dt>Execution Cost Multiplier</dt><dd>{r['cost_multiplier']:.2f}x</dd>
              <dt>Short Borrow Multiplier</dt><dd>{r['borrow_multiplier']:.2f}x</dd>
              <dt>Monthly Market Vol</dt><dd>{r['market_vol_monthly']*100:.1f}%</dd>
              <dt>Monthly Drift</dt><dd>{r['market_drift_monthly']*100:+.2f}%</dd>
              <dt>Return Autocorrelation</dt><dd>{r['autocorrelation']:+.2f}</dd>
            </dl>
          </article>""")

    decoy = next(s for s in ae["sleeves"] if s["is_decaying_decoy"])
    body = f"""    <section class="sd-subhero">
      <div class="sd-wrap">
        <p class="sd-eyebrow">Layer 3 · Stress &amp; Microstructure Bridge</p>
        <h1>4-Regime Stress &amp; Microstructure Reality Check</h1>
        <p>
          Paper backtests fail in production when calm-market midpoint fills meet liquidity dry-ups,
          short-borrow spikes, square-root market impact, and unmonitored alpha decay.
        </p>
      </div>
    </section>

    <section class="sd-section">
      <div class="sd-wrap">
        <div class="sd-section-head">
          <p class="sd-section-kicker">Macroeconomic Regimes</p>
          <h2>Measured Friction Scaling Across Four Regimes</h2>
          <p class="sd-section-intro">
            In Credit Crunch stress, execution costs expand to 2.25x baseline and short borrow doubles,
            compressing high-turnover sleeves unless turnover and impact are modeled up front.
          </p>
        </div>
        <div class="sd-bridge-grid">
{chr(10).join(regime_cards)}
        </div>
      </div>
    </section>

    <section class="sd-section">
      <div class="sd-wrap">
        <div class="sd-section-head">
          <p class="sd-section-kicker">Backtest vs. Production</p>
          <h2>The Microstructure Bridge Table</h2>
          <p class="sd-section-intro">
            Four failure modes where naive research assumptions diverge from live execution, paired
            with the exact measured guard enforced by our Python labs.
          </p>
        </div>
        <div class="sd-table-wrap">
          <table class="sd-table">
            <thead>
              <tr>
                <th>Friction Dimension</th>
                <th>Naive Backtest Assumption</th>
                <th>Real-World Microstructure</th>
                <th>Measured Lab Guard</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Spread &amp; Slippage</strong></td>
                <td>Midpoint close-to-close fills with fixed 0-2 bps friction.</td>
                <td>Crossing bid/ask widens 1.5x in Inflation Shock and 2.25x in Credit Crunch.</td>
                <td>Regime-scaled cost multipliers + cash-ledger conservation (no double-counting).</td>
              </tr>
              <tr>
                <td><strong>Short Borrow &amp; Latency</strong></td>
                <td>Symmetric long/short financing with instant zero-latency execution.</td>
                <td>Hard-to-borrow rates double in stress; 1-2 bar latency erodes mean-reversion edge.</td>
                <td>Stat-arb lab verifies strict net-PnL monotonicity across borrow and latency grids ({sa['gate_summary']['cost_monotonicity_verified']}).</td>
              </tr>
              <tr>
                <td><strong>Market Impact &amp; Capacity</strong></td>
                <td>Infinite liquidity at the quote; linear AUM scaling.</td>
                <td>Temporary + permanent Almgren-Chriss impact caps deployable AUM at ADV participation limits.</td>
                <td>IS schedule cuts utility cost to ${pi['execution_utility_usd']['IS']:,.0f} vs. TWAP ${pi['execution_utility_usd']['TWAP']:,.0f}; ADV ceilings enforced.</td>
              </tr>
              <tr>
                <td><strong>Alpha Decay</strong></td>
                <td>Static in-sample weights held forever without degradation monitoring.</td>
                <td>Crowded signals decay abruptly after publication or regime transition.</td>
                <td>Online CUSUM hits {decoy['cusum_max']:.2f} &gt; h={decoy['cusum_threshold']:.1f} at bar {decoy['detected_at_period']} and retires decoy to 0.0% weight.</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </section>
"""
    return _page_shell("Regimes", "regimes", body, summary["sha256"])


def build_deep_reads_html(summary: Dict[str, Any], lessons: List[Dict[str, str]]) -> str:
    h = summary["headline"]
    arcs = [
        {
            "id": "arc-market-accounting",
            "title": "Pillar 1 · Market Objects, Order Routing & Ledger Accounting",
            "beats": [
                ("1 · Observable Object", "A tradable market state is a two-sided quote (bid, ask, size) plus a mark price—never a bare close price."),
                ("2 · Failure Mode", "Double-counting spread/slippage in both fill price and cash fees silently corrupts PnL and hides turnover drag."),
                ("3 · Mathematical Gate", "cash_after = cash_0 - (delta_q * fill_price) - commission; equity = cash_after + q * mark_price."),
                ("4 · Measured Proof", "Exact parity verified by `npm test` (computeTradingState) and zero cost-conservation error across all 6 Python labs."),
            ],
        },
        {
            "id": "arc-purged-validation",
            "title": "Pillar 2 · Purged Walk-Forward Validation & Anti-Overfitting",
            "beats": [
                ("1 · Observable Object", "Overlapping return labels and sequential regime persistence leak future information across standard k-fold splits."),
                ("2 · Failure Mode", "Evaluating dozens of variants on leaky splits promotes noise controls with high in-sample Sharpe that collapse live."),
                ("3 · Mathematical Gate", "Purged K-Fold (purge=2, embargo=2) paired with Deflated Sharpe Ratio (DSR) and Probability of Backtest Overfitting (PBO)."),
                ("4 · Measured Proof", "Canonical alphas hold 2.07-3.28 OOS Net Sharpe while overfit_noise_control drops to -0.600 (PBO 0.80) and is rejected."),
            ],
        },
        {
            "id": "arc-cointegration-meta",
            "title": "Pillar 3 · Cointegration Microstructure & Meta-Labeling",
            "beats": [
                ("1 · Observable Object", "Relative-value spreads and primary directional triggers mix genuine structural edge with spurious correlation."),
                ("2 · Failure Mode", "Static OLS betas drift out-of-sample and unfiltered primary signals take low-precision trades that burn spread."),
                ("3 · Mathematical Gate", "Engle-Granger OOS ADF + Kalman state-space hedge + Triple-Barrier L2 meta-model with Gaussian-CDF bet sizing."),
                ("4 · Measured Proof", f"3/3 stat-arb decoys rejected; Kalman cuts beta RMSE {h['kalman_rmse_improvement_ratio']:.1f}x; meta-labeling lifts F1 +{h['meta_labeling_f1_lift']:.3f} to 0.786."),
            ],
        },
        {
            "id": "arc-allocation-cusum",
            "title": "Pillar 4 · HRP Allocation, Market Impact & Online CUSUM Retirement",
            "beats": [
                ("1 · Observable Object", "Sample covariance matrices are ill-conditioned in finite windows, and live alpha sleeves decay without warning."),
                ("2 · Failure Mode", "Unconstrained Markowitz amplifies estimation error into extreme weights; static ensembles bleed on dead sleeves."),
                ("3 · Mathematical Gate", "PSD covariance repair + Hierarchical Risk Parity + Almgren-Chriss execution + one-sided CUSUM (h=13.0) retirement."),
                ("4 · Measured Proof", f"HRP cuts OOS variance {h['hrp_variance_reduction_pct']:.2f}%; autonomous ensemble achieves {h['ensemble_net_sharpe']:.3f} Net Sharpe with 0 false retirements."),
            ],
        },
    ]

    arc_blocks = []
    for arc in arcs:
        beat_html = "\n".join(
            f"""            <div class="sd-beat{' is-proof' if idx == 3 else ''}">
              <p class="sd-beat-tag">{_esc(tag)}</p>
              <p>{_esc(text)}</p>
            </div>"""
            for idx, (tag, text) in enumerate(arc["beats"])
        )
        arc_blocks.append(f"""        <article class="sd-arc" id="{_esc(arc['id'])}">
          <h3>{_esc(arc['title'])}</h3>
          <div class="sd-beats">
{beat_html}
          </div>
        </article>""")

    lesson_cards = "\n".join(
        f"""          <article class="sd-item-card">
            <div>
              <span class="sd-badge">Course Lesson</span>
              <h3>{_esc(ls['title'])}</h3>
              <p>{_esc(ls['summary'])}</p>
            </div>
            <div class="sd-item-meta">
              <span>{_esc(ls['filename'])}</span>
              <a href="{_esc(ls['href'])}">Read Markdown &rarr;</a>
            </div>
          </article>"""
        for ls in lessons
    )

    ml4t_cards = "\n".join(
        f"""          <article class="sd-item-card">
            <div>
              <span class="sd-badge is-pass">{_esc(m['tag'])}</span>
              <h3>{_esc(m['title'])}</h3>
              <p>{_esc(m['summary'])}</p>
            </div>
            <div class="sd-item-meta">
              <span>Local HTML</span>
              <a href="{_esc(m['href'])}">Open Tutorial &rarr;</a>
            </div>
          </article>"""
        for m in ML4T_TUTORIALS
    )

    body = f"""    <section class="sd-subhero">
      <div class="sd-wrap">
        <p class="sd-eyebrow">Layer 4 · Deep Reads &amp; Conceptual Arcs</p>
        <h1>4-Beat Conceptual Arcs &amp; ML4T Reference Library</h1>
        <p>
          Every quantitative pillar follows the same four-beat discipline: start with the observable
          market object, name the mechanical failure mode, state the mathematical gate, and anchor it
          in measured out-of-sample lab proof.
        </p>
      </div>
    </section>

    <section class="sd-section">
      <div class="sd-wrap">
        <div class="sd-section-head">
          <p class="sd-section-kicker">Conceptual Spine</p>
          <h2>Four Quant Pillars</h2>
        </div>
{chr(10).join(arc_blocks)}
      </div>
    </section>

    <section class="sd-section">
      <div class="sd-wrap">
        <div class="sd-section-head">
          <p class="sd-section-kicker">Foundational Lessons</p>
          <h2>First-Principles Course Lessons (lessons/)</h2>
        </div>
        <div class="sd-card-grid">
{lesson_cards}
        </div>
      </div>
    </section>

    <section class="sd-section">
      <div class="sd-wrap">
        <div class="sd-section-head">
          <p class="sd-section-kicker">Source-Derived Code</p>
          <h2>ML4T Tutorials &amp; Interactive Simulator</h2>
        </div>
        <div class="sd-card-grid">
{ml4t_cards}
        </div>
      </div>
    </section>
"""
    return _page_shell("Deep Reads", "deep-reads", body, summary["sha256"])


def build_explorer_html(summary: Dict[str, Any], lessons: List[Dict[str, str]]) -> str:
    items: List[Dict[str, str]] = []
    for lab_key, lab in summary["labs"].items():
        items.append(
            {
                "category": "lab",
                "badge": "Quant Lab",
                "title": lab["title"],
                "summary": f"Deterministic lab ({lab['script']}) · schema {lab['schema_version']} · all gates passed: {lab['all_gates_passed']}.",
                "href": f"labs.html#lab-{lab_key}",
                "cta": "Inspect Lab",
                "keywords": f"lab {lab_key} {lab['title'].lower()} {lab['script']} {lab['schema_version']}",
            }
        )
    for ls in lessons:
        items.append(
            {
                "category": "lesson",
                "badge": "Lesson",
                "title": ls["title"],
                "summary": ls["summary"],
                "href": ls["href"],
                "cta": "Open Lesson",
                "keywords": ls["keywords"],
            }
        )
    for m in ML4T_TUTORIALS:
        items.append(
            {
                "category": "ml4t",
                "badge": m["tag"],
                "title": m["title"],
                "summary": m["summary"],
                "href": m["href"],
                "cta": "Open Resource",
                "keywords": m["keywords"],
            }
        )

    cards_html = "\n".join(
        f"""          <article class="sd-item-card" data-category="{_esc(it['category'])}" data-search="{_esc(it['keywords'])}">
            <div>
              <span class="sd-badge{' is-pass' if it['category'] == 'lab' else ''}">{_esc(it['badge'])}</span>
              <h3>{_esc(it['title'])}</h3>
              <p>{_esc(it['summary'])}</p>
            </div>
            <div class="sd-item-meta">
              <span>{_esc(it['category'])}</span>
              <a href="{_esc(it['href'])}">{_esc(it['cta'])} &rarr;</a>
            </div>
          </article>"""
        for it in items
    )

    body = f"""    <section class="sd-subhero">
      <div class="sd-wrap">
        <p class="sd-eyebrow">Fast Index · Zero-Backend Search</p>
        <h1>Quant Studio Explorer</h1>
        <p>
          Filter across all {len(summary['labs'])} deterministic Python labs, {len(lessons)} first-principles
          lessons, and {len(ML4T_TUTORIALS)} ML4T tutorials and simulators. Works without JavaScript—all
          {len(items)} items are rendered statically below.
        </p>
      </div>
    </section>

    <section class="sd-section">
      <div class="sd-wrap">
        <div class="sd-explorer-bar" role="search" aria-label="Filter studio catalog">
          <label for="explorer-query" class="sd-stat-label" style="margin:0;">Search</label>
          <input id="explorer-query" class="sd-search" type="search" placeholder="Filter by keyword (e.g. CUSUM, HRP, Kalman, F1, ledger, ML4T)..." autocomplete="off">
          <div class="sd-filter-group" role="group" aria-label="Category filter">
            <button type="button" class="sd-filter-btn" data-filter="all" aria-pressed="true">All ({len(items)})</button>
            <button type="button" class="sd-filter-btn" data-filter="lab" aria-pressed="false">Labs ({len(summary['labs'])})</button>
            <button type="button" class="sd-filter-btn" data-filter="lesson" aria-pressed="false">Lessons ({len(lessons)})</button>
            <button type="button" class="sd-filter-btn" data-filter="ml4t" aria-pressed="false">ML4T &amp; Sim ({len(ML4T_TUTORIALS)})</button>
          </div>
        </div>
        <p class="sd-explorer-count" id="explorer-count" aria-live="polite">Showing {len(items)} of {len(items)} modules</p>
        <div class="sd-card-grid" id="explorer-grid">
{cards_html}
        </div>
      </div>
    </section>
"""

    explorer_js = """  <script>
  (function () {
    'use strict';
    var input = document.getElementById('explorer-query');
    var buttons = [].slice.call(document.querySelectorAll('.sd-filter-btn'));
    var cards = [].slice.call(document.querySelectorAll('#explorer-grid .sd-item-card'));
    var countEl = document.getElementById('explorer-count');
    if (!input || !cards.length) return;
    var activeCat = 'all';
    function update() {
      var q = input.value.trim().toLowerCase();
      var shown = 0;
      cards.forEach(function (card) {
        var cat = card.getAttribute('data-category');
        var hay = (card.getAttribute('data-search') || '') + ' ' + card.textContent.toLowerCase();
        var okCat = activeCat === 'all' || cat === activeCat;
        var okQ = !q || hay.indexOf(q) !== -1;
        card.hidden = !(okCat && okQ);
        if (!card.hidden) shown += 1;
      });
      if (countEl) countEl.textContent = 'Showing ' + shown + ' of ' + cards.length + ' modules';
    }
    input.addEventListener('input', update);
    buttons.forEach(function (btn) {
      btn.addEventListener('click', function () {
        activeCat = btn.getAttribute('data-filter') || 'all';
        buttons.forEach(function (b) { b.setAttribute('aria-pressed', b === btn ? 'true' : 'false'); });
        update();
      });
    });
  })();
  </script>"""
    return _page_shell("Explorer", "explorer", body, summary["sha256"], extra_script=explorer_js)


def build_site() -> Dict[str, Any]:
    summary = _load_summary()
    lessons = _parse_lessons()
    SITE_DIR.mkdir(parents=True, exist_ok=True)

    outputs: Dict[str, str] = {
        "reader.css": build_reader_css(),
        "index.html": build_index_html(summary),
        "labs.html": build_labs_html(summary),
        "regimes.html": build_regimes_html(summary),
        "deep-reads.html": build_deep_reads_html(summary, lessons),
        "explorer.html": build_explorer_html(summary, lessons),
    }

    file_hashes: Dict[str, str] = {}
    for rel_name, content in outputs.items():
        target = SITE_DIR / rel_name
        data = content.encode("utf-8")
        target.write_bytes(data)
        file_hashes[rel_name] = _sha256_bytes(data)

    # Also record SHA-256 of vendored kit files for full integrity verification
    kit_dir = SITE_DIR / "kit"
    if kit_dir.exists():
        for kit_file in sorted(kit_dir.rglob("*")):
            if kit_file.is_file():
                rel = kit_file.relative_to(SITE_DIR).as_posix()
                file_hashes[rel] = _sha256_bytes(kit_file.read_bytes())

    manifest: Dict[str, Any] = {
        "schema_version": "signal_desk.site_manifest.v1",
        "repo": "algorithmic-trading-first-principles",
        "track": "v56.0",
        "summary_json_sha256": summary["sha256"],
        "headline": summary["headline"],
        "pages": ["index.html", "labs.html", "regimes.html", "deep-reads.html", "explorer.html"],
        "files": dict(sorted(file_hashes.items())),
    }
    manifest_path = SITE_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    manifest = build_site()
    print(
        f"[build_site] Generated {len(manifest['pages'])} HTML pages + reader.css + manifest.json "
        f"({len(manifest['files'])} hashed files under site/)"
    )


if __name__ == "__main__":
    main()
