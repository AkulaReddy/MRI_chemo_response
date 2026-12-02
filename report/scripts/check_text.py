"""Scans the text of report/main.pdf for typesetting artefacts (literal backslashes, '??', 'TODO')."""
import sys
from pathlib import Path

import pymupdf

pdf = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "main.pdf"
bs = chr(92)
doc = pymupdf.open(pdf)
patterns = {"literal backslash": bs, "unresolved reference": "??", "TODO": "TODO"}
found = False
for name, pat in patterns.items():
    pages = [i + 1 for i, p in enumerate(doc) if pat in p.get_text()]
    print(f"{name}: {pages or 'none'}")
    found |= bool(pages)
print("RESULT:", "ARTEFACTS FOUND" if found else "clean")
