#!/usr/bin/env python3
"""
Verify that all Markdown files render cleanly on GitHub GFM with zero raw LaTeX
delimiters ($ / $$) and zero mis-rendered <pre lang="math"> code blocks.

Usage:
    python3 scripts/check_github_markdown.py [file1.md file2.md ...]
"""

import glob
import json
import re
import subprocess
import sys


def check_file(path: str, repo_context: str = "patelvishwa112/weight-space-compression") -> bool:
    text = open(path, encoding="utf-8").read()
    payload = json.dumps({"text": text, "mode": "gfm", "context": repo_context})
    res = subprocess.run(
        ["gh", "api", "/markdown", "--input", "-"],
        input=payload,
        text=True,
        capture_output=True,
        check=True,
    )
    html = res.stdout

    # Strip validly rendered math and code blocks before scanning for stray $
    stripped = re.sub(r"<math-renderer[^>]*>.*?</math-renderer>", "", html, flags=re.S)
    stripped = re.sub(r"<code[^>]*>.*?</code>", "", stripped, flags=re.S)
    stripped = re.sub(r"<pre[^>]*>.*?</pre>", "", stripped, flags=re.S)

    # Ignore genuine currency amounts like $100 or $5M (digit immediately after $)
    bad = [
        m.group(0).strip()
        for m in re.finditer(r"[^\n<>]{0,40}\$(?!\d)[^\n<>]{0,60}", stripped)
    ]
    pre_math = re.findall(r'<pre[^>]*lang="math"', html)
    inline_m = len(re.findall(r'class="js-inline-math"', html))
    display_m = len(re.findall(r'class="js-display-math"', html))

    ok = len(bad) == 0 and len(pre_math) == 0
    status = "PASS" if ok else "FAIL"
    print(
        f"[{status}] {path}: inline_math={inline_m}, display_math={display_m}, "
        f"broken_pre_math={len(pre_math)}, stray_dollar={len(bad)}"
    )
    for b in bad[:10]:
        print(f"    STRAY $: {b!r}")
    if pre_math:
        print("    WARNING: Found ```math fenced block indented inside a list (renders as code, not math)!")
    return ok


def main() -> int:
    files = sys.argv[1:] or (["README.md", "AGENTS.md"] + sorted(glob.glob("docs/*.md")))
    all_ok = True
    for f in files:
        if not check_file(f):
            all_ok = False
    if not all_ok:
        print("\nERROR: One or more Markdown files failed GitHub GFM math verification.")
        return 1
    print("\nALL MARKDOWN FILES PASSED GITHUB GFM MATH VERIFICATION!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
