"""Checks every page of report/main.pdf: all content must lie inside the page border.

    python report/scripts/verify_layout.py [path/to/main.pdf]

The preamble draws a double rule on every page, at 9 mm (outer, 1.3 pt) and 11.2 mm (inner, 0.35 pt) from the
page edges. Two independent checks are made per page:
  1. geometry: the bounding boxes of all text blocks and placed images keep at least MIN_GAP_MM (3 mm) from the
     inner rule (raw vector paths are not used because clipped figure paths report their unclipped extents);
  2. raster: the page is rendered and three strips must contain no ink: outside the outer rule (< 8.5 mm),
     between the two rules (9.6--10.8 mm) and the 3 mm band just inside the inner rule (11.6--14.2 mm).
Also verifies that both rules are drawn on every page.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pymupdf

MM = 72 / 25.4
MIN_GAP_MM = 3.0
DPI = 150
PX = DPI / 25.4          # pixels per mm
INK = 235                # grey level below which a pixel counts as ink


def strip_ink(g, lo_mm, hi_mm):
    """Number of ink pixels in the frame between lo_mm and hi_mm from every page edge."""
    h, w = g.shape
    lo, hi = int(round(lo_mm * PX)), int(round(hi_mm * PX))
    mask = np.zeros_like(g, dtype=bool)
    mask[lo:hi, lo:w - lo] = True
    mask[h - hi:h - lo, lo:w - lo] = True
    mask[lo:h - lo, lo:hi] = True
    mask[lo:h - lo, w - hi:w - lo] = True
    return int(((g < INK) & mask).sum())


def main(path):
    doc = pymupdf.open(path)
    inner = 11.2 * MM
    bad_geom, bad_raster, no_border = [], [], []
    worst = (1e9, None, None)
    for pno, page in enumerate(doc, 1):
        w, h = page.rect.width, page.rect.height
        # --- rules present?
        rules = 0
        for d in page.get_drawings():
            r = d["rect"]
            for m in (9 * MM, 11.2 * MM):
                if abs(r.x0 - m) < 1.5 and abs(r.y0 - m) < 1.5 and abs(r.x1 - (w - m)) < 1.5 and abs(r.y1 - (h - m)) < 1.5:
                    rules += 1
        if rules < 2:
            no_border.append(pno)
        # --- geometry of text blocks and images
        boxes = [("text", pymupdf.Rect(b[:4])) for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]
        boxes += [("image", pymupdf.Rect(i["bbox"])) for i in page.get_image_info()]
        for kind, r in boxes:
            gap = min(r.x0, r.y0, w - r.x1, h - r.y1) - inner
            if gap < worst[0]:
                worst = (gap, pno, kind)
            if gap < MIN_GAP_MM * MM:
                bad_geom.append((pno, kind, round(gap / MM, 2)))
        # --- raster strips
        pix = page.get_pixmap(dpi=DPI, colorspace=pymupdf.csGRAY)
        g = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
        a, b, c = strip_ink(g, 0.0, 8.5), strip_ink(g, 9.6, 10.8), strip_ink(g, 11.6, 14.2)
        if a or b or c:
            bad_raster.append((pno, a, b, c))
    print(f"pages: {len(doc)}")
    print(f"pages without both border rules: {no_border or 'none'}")
    print(f"closest text/image to the inner rule: {worst[0] / MM:.2f} mm (page {worst[1]}, {worst[2]})")
    print(f"geometry violations (< {MIN_GAP_MM} mm): {len(bad_geom)}  {bad_geom[:10]}")
    print(f"raster violations (ink outside the border, between the rules, or within 3 mm inside): {len(bad_raster)}  {bad_raster[:10]}")
    ok = not (bad_geom or bad_raster or no_border)
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1] / "main.pdf")))
