# Project report (LaTeX)

**AI for Healthcare — Predicting response to neoadjuvant chemotherapy from pre-treatment breast DCE-MRI**
Chinta Phani Rama Vaibhav (2025201067), Saineni Rohit Rao (2025201016) · Prof. Vinod Palakkad, Prof. Bapi Raju · IIIT Hyderabad

`main.pdf` is the compiled **20-page** project report (title page, abstract, 8 numbered sections, 15 references; no table of
contents or lists of figures/tables). A page border is drawn on every page, the title page included.
The earlier, detailed 103-page version is kept untouched in `full_version/` (its own `main.tex`, chapters, evidence ledger and
discrepancy table; compiled copy `full_version/main_103pages.pdf`).

## Layout

| path | contents |
|---|---|
| `main.tex`, `preamble.tex` | top-level document; packages, page border (eso-pic + TikZ on **every** page), styles |
| `chapters/` | `s0_*` title page and abstract, `s1_intro` … `s8_conclusion`, and the TikZ bodies of the two schematic figures |
| `references.bib` | the 15 cited references, all checked online (see the header of the file) |
| `figures/generated/` | vector figures regenerated from the project's saved predictions (+ `verification_log.txt`, CSVs) |
| `figures/project/` | figures taken from the project's own notebooks/outputs (resized) |
| `data_extracts/` | printed outputs of the executed EDA, step-17 and step-18 notebooks |
| `scripts/` | `make_figures.py` (regenerate the figures); `verify_layout.py`, `check_refs.py`, `check_text.py` (QA); `make_tables.py` is only used by `full_version/` |
| `full_version/` | the long 103-page version, kept as an archive (`cd full_version && latexmk -pdf main.tex`) |

## Rebuild

```bash
python report/scripts/make_figures.py      # optional; needs final results/, results/, data/ (read only; the test split is never read)
cd report && latexmk -pdf main.tex          # pdflatex + bibtex
```

## Quality checks

```bash
python report/scripts/verify_layout.py report/main.pdf   # every page has both border rules; nothing outside or touching the border
python report/scripts/check_refs.py                      # every figure/table label is referenced in the text
python report/scripts/check_text.py report/main.pdf      # no unresolved references or stray markup in the PDF text
```

## Evidence discipline

* Numbers come from the saved outputs of each run; for the main models the AUCs were recomputed from the saved patient-level
  predictions and agree with the logged values (`figures/generated/verification_log.txt`).
* The best AUC anywhere in the project is **0.71** (out-of-fold 0.712; the single best validation value is 0.713 from one execution of
  step 15, whose repeat gave 0.698). No saved run reaches 0.73; the report does not state it.
* Components that were only tested on synthetic data, or only planned, are labelled in Table 3 (status of components).
* All saved real-data runs used the clipped 8-bit (v1) image caches, steps 17–18 ran in reduced scope, and the test split was never read;
  these limits are stated in Sections 3, 4.5 and 6.
