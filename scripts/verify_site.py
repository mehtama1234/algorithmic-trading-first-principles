#!/usr/bin/env python3
"""Automated Site Verifier for Signal Desk Quant Studio (Track 2 / v56.0).

Verifies:
  1. site/manifest.json SHA-256 parity for every hashed file and summary.json.
  2. All required generated pages and vendored Signal Desk kit assets exist.
  3. All internal links, stylesheets, scripts, and #anchor fragments resolve locally.
  4. Zero external CDN URLs across all generated site HTML/CSS and vendored kit CSS/JS.
  5. Zero PII leaks (emails, local /home/ or /Users/ paths, SSNs, API keys).
  6. Zero banned hype cliches across all generated HTML/CSS.

Exits 0 on PASS, 1 on any failure.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, List, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
SITE_DIR = REPO_ROOT / "site"
MANIFEST_PATH = SITE_DIR / "manifest.json"
SUMMARY_PATH = REPO_ROOT / "experiments" / "results" / "summary.json"

REQUIRED_FILES = [
    "reader.css",
    "index.html",
    "labs.html",
    "regimes.html",
    "deep-reads.html",
    "explorer.html",
    "kit/tokens.css",
    "kit/boards.css",
    "kit/course.css",
    "kit/charts.js",
    "kit/course.js",
]

BANNED_CLICHES = [
    "revolutionary",
    "paradigm shift",
    "state-of-the-art",
    "holistic",
    "unlocks",
    "unlock",
    "seamless",
    "seamlessly",
]

CDN_PATTERNS = [
    re.compile(r"(?:href|src)\s*=\s*['\"]https?://", re.IGNORECASE),
    re.compile(r"url\(\s*['\"]?https?://", re.IGNORECASE),
    re.compile(r"@import\s+['\"]?https?://", re.IGNORECASE),
    re.compile(
        r"fonts\.googleapis\.com|fonts\.gstatic\.com|cdn\.jsdelivr\.net|unpkg\.com|cdnjs\.cloudflare\.com",
        re.IGNORECASE,
    ),
]

PII_PATTERNS = [
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("home_path", re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+/")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("secret_token", re.compile(r"\b(?:ghp|gho|sk|pk)_[A-Za-z0-9]{20,}\b")),
]


class _LinkAndIdParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: Set[str] = set()
        self.refs: List[Tuple[str, str]] = []
        self.chart_scripts: List[str] = []
        self._in_chart_script = False
        self._buf: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, str | None]]) -> None:
        amap = dict(attrs)
        if amap.get("id"):
            self.ids.add(amap["id"])
        if tag in ("a", "link") and amap.get("href"):
            self.refs.append((tag, amap["href"]))
        if tag in ("script", "img") and amap.get("src"):
            self.refs.append((tag, amap["src"]))
        if tag == "script" and amap.get("type") == "application/json":
            self._in_chart_script = True
            self._buf = []

    def handle_data(self, data: str) -> None:
        if self._in_chart_script:
            self._buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self._in_chart_script:
            self._in_chart_script = False
            self.chart_scripts.append("".join(self._buf))


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_site() -> List[str]:
    errors: List[str] = []

    if not MANIFEST_PATH.exists():
        return [f"Missing manifest: {MANIFEST_PATH}"]
    if not SUMMARY_PATH.exists():
        return [f"Missing summary: {SUMMARY_PATH}"]

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))

    # 1. Summary SHA-256 parity
    if manifest.get("summary_json_sha256") != summary.get("sha256"):
        errors.append(
            f"Manifest summary_json_sha256 ({manifest.get('summary_json_sha256')}) "
            f"!= summary.json sha256 ({summary.get('sha256')})"
        )

    # 2. Required files & manifest SHA-256 parity
    manifest_files: Dict[str, str] = manifest.get("files", {})
    for req in REQUIRED_FILES:
        if req not in manifest_files:
            errors.append(f"Required file missing from manifest.json: {req}")

    for rel, expected_hash in manifest_files.items():
        fp = SITE_DIR / rel
        if not fp.exists():
            errors.append(f"Manifest file missing on disk: site/{rel}")
            continue
        actual_hash = _sha256_file(fp)
        if actual_hash != expected_hash:
            errors.append(f"SHA-256 mismatch for site/{rel}: expected {expected_hash}, got {actual_hash}")

    # 3. Parse all generated HTML pages for links, IDs, chart JSON, CDN, PII, cliches
    html_pages = sorted(SITE_DIR.glob("*.html"))
    if not html_pages:
        errors.append("No HTML pages found in site/")

    parsed_by_page: Dict[str, _LinkAndIdParser] = {}
    for page in html_pages:
        text = page.read_text(encoding="utf-8")
        parser = _LinkAndIdParser()
        parser.feed(text)
        parsed_by_page[page.name] = parser

        # Validate embedded charts.js JSON
        for idx, raw_json in enumerate(parser.chart_scripts):
            try:
                spec = json.loads(raw_json)
                if "type" not in spec or "items" not in spec:
                    errors.append(f"{page.name} chart #{idx} missing required keys")
            except json.JSONDecodeError as exc:
                errors.append(f"{page.name} chart #{idx} invalid JSON: {exc}")

        # Check CDN URLs
        for pat in CDN_PATTERNS:
            m = pat.search(text)
            if m:
                errors.append(f"External CDN URL detected in site/{page.name}: {m.group(0)}")

        # Check PII
        for pii_name, pat in PII_PATTERNS:
            m = pat.search(text)
            if m:
                errors.append(f"PII ({pii_name}) detected in site/{page.name}: {m.group(0)}")

        # Check banned cliches
        lower = text.lower()
        for cliche in BANNED_CLICHES:
            if re.search(rf"\b{re.escape(cliche)}\b", lower):
                errors.append(f"Banned cliche '{cliche}' detected in site/{page.name}")

    # Verify all internal links & anchors resolve locally
    for page_name, parser in parsed_by_page.items():
        for tag, ref in parser.refs:
            if ref.startswith(("http://", "https://", "//", "mailto:", "javascript:")):
                errors.append(f"Non-local {tag} reference in site/{page_name}: {ref}")
                continue
            path_part, _, frag = ref.partition("#")
            if not path_part:
                # Same-page anchor
                if frag and frag not in parser.ids:
                    errors.append(f"Broken same-page anchor #{frag} in site/{page_name}")
                continue
            resolved = (SITE_DIR / path_part).resolve()
            if not resolved.exists():
                errors.append(f"Broken local link in site/{page_name}: {ref} -> {resolved}")
                continue
            if frag and resolved.parent == SITE_DIR.resolve() and resolved.name in parsed_by_page:
                if frag not in parsed_by_page[resolved.name].ids:
                    errors.append(
                        f"Broken fragment #{frag} in site/{page_name} -> {resolved.name}"
                    )

    # 4. Check CSS and vendored kit CSS/JS for zero CDN URLs and zero PII
    asset_files = [SITE_DIR / "reader.css"] + sorted((SITE_DIR / "kit").glob("*.css")) + sorted(
        (SITE_DIR / "kit").glob("*.js")
    )
    for asset in asset_files:
        if not asset.exists():
            continue
        text = asset.read_text(encoding="utf-8")
        rel = asset.relative_to(SITE_DIR).as_posix()
        for pat in CDN_PATTERNS:
            m = pat.search(text)
            if m:
                errors.append(f"External CDN URL detected in site/{rel}: {m.group(0)}")
        for pii_name, pat in PII_PATTERNS:
            m = pat.search(text)
            if m:
                errors.append(f"PII ({pii_name}) detected in site/{rel}: {m.group(0)}")
        if asset.name == "reader.css":
            lower = text.lower()
            for cliche in BANNED_CLICHES:
                if re.search(rf"\b{re.escape(cliche)}\b", lower):
                    errors.append(f"Banned cliche '{cliche}' detected in site/reader.css")

    return errors


def main() -> None:
    errors = verify_site()
    if errors:
        print(f"[verify_site] FAIL ({len(errors)} issue(s)):")
        for err in errors:
            print(f"  - {err}")
        sys.exit(1)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    print(
        f"[verify_site] PASS | {len(manifest['pages'])} pages | "
        f"{len(manifest['files'])} SHA-256 verified files | "
        f"0 external CDNs | 0 PII | 0 banned cliches"
    )


if __name__ == "__main__":
    main()
