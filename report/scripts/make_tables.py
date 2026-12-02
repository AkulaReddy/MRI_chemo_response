"""Generates the long supplementary LaTeX tables of the appendix from the saved outputs.

    python report/scripts/make_tables.py        (run make_figures.py first)

Writes report/chapters/generated_tables.tex (included by the appendix). No numbers are typed in.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FR = ROOT / "final results"
GEN = ROOT / "report" / "figures" / "generated"
OUT = ROOT / "report" / "chapters" / "generated_tables.tex"


def tex(s):
    s = str(s)
    for a, b in [("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"), ("$", "\\$"), ("{", "\\{"), ("}", "\\}")]:
        s = s.replace(a, b)
    return s.replace("|", "\\textbar{}").replace("+", "{+}")


def f3(x):
    return "--" if pd.isna(x) else f"{x:.3f}"


def ci(a, lo, hi):
    return "--" if pd.isna(a) else f"{a:.3f} ({lo:.2f}--{hi:.2f})"


def longtable(caption, label, header, rows, colspec, note=None):
    out = ["{\\footnotesize", f"\\begin{{longtable}}{{{colspec}}}", f"\\caption{{{caption}}}\\label{{{label}}}\\\\", "\\toprule", header + "\\\\", "\\midrule", "\\endfirsthead",
           "\\toprule", header + "\\\\", "\\midrule", "\\endhead", "\\bottomrule", "\\endfoot"]
    out += [r + "\\\\" for r in rows]
    out += ["\\end{longtable}"]
    if note:
        out += [f"\\par\\vspace{{-4pt}}{{\\scriptsize {note}}}"]
    out += ["}", ""]
    return "\n".join(out)


parts = []

# ---- model zoo (recomputed from predictions)
z = pd.read_csv(GEN / "model_zoo_recomputed.csv")
fam = {"ref": "reference", "clin": "clinical", "img": "image only", "fus": "image + clin."}
rows = [f"{tex(r.label)} & {fam[r.fam]} & {ci(r.oof, r.oof_lo, r.oof_hi)} & {ci(r.val, r.val_lo, r.val_hi)}" for r in z.itertuples()]
parts.append(longtable("Main models of steps 11--16: AUC (95\\% bootstrap CI) recomputed from the saved out-of-fold (1\\,098 training patients) and validation (177 patients) predictions.",
                       "tab:app-zoo", "\\textbf{Model} & \\textbf{Type} & \\textbf{OOF AUC (CI)} & \\textbf{Val AUC (CI)}", rows, "@{}p{0.38\\linewidth}p{0.13\\linewidth}p{0.18\\linewidth}p{0.18\\linewidth}@{}"))

# ---- step 9 top 15 by CV
s9 = pd.read_csv(FR / "step9/results/vaib/step9/features_cohort/results.csv").sort_values("cv_auc", ascending=False).head(15)
rows = []
for r in s9.itertuples():
    vs = "--" if pd.isna(r.vs_lookup) else f"{r.vs_lookup:+.3f} ({r.vs_lookup_p:.2f})"
    rows.append(f"{tex(r.ref)} & {tex(r.set)} & {'yes' if r.combat else 'no'} & {'yes' if r.subtype else 'no'} & {int(r.n_features)} & {f3(r.cv_auc)} & {ci(r.val_auc, r.val_ci_lo, r.val_ci_hi)} & {vs}")
parts.append(longtable("Step 9: the 15 configurations with the highest cross-validated AUC (batch = cohort). $\\Delta$: paired validation difference to the subtype lookup ($p$).",
                       "tab:app-step9", "\\textbf{Ref.} & \\textbf{Set} & \\textbf{ComBat} & \\textbf{+sub} & \\textbf{$n$ feat.} & \\textbf{CV} & \\textbf{Val AUC (CI)} & \\textbf{$\\Delta$ ($p$)}",
                       rows, "@{}llccrcc c@{}".replace(" ", "")))

# ---- step 11 rows
s11 = pd.read_csv(FR / "step11/results/vaib/step11/scores/results.csv").sort_values("oof_auc", ascending=False).head(24)
rows = []
for r in s11.itertuples():
    rows.append(f"{tex(r.set)} & {tex(r.mode)} & {'yes' if r.combat else 'no'} & {int(r.n_features)} & {f3(r.cv_auc)} & {f3(r.oof_auc)} & {ci(r.val_auc, r.val_ci_lo, r.val_ci_hi)} & {r.oof_vs_lookup:+.3f}")
parts.append(longtable("Step 11: the 24 configurations with the highest out-of-fold AUC (five repeats of five-fold CV). The last column is the paired OOF difference to the subtype lookup.",
                       "tab:app-step11", "\\textbf{Feature set} & \\textbf{Mode} & \\textbf{ComBat} & \\textbf{$n$} & \\textbf{CV} & \\textbf{OOF} & \\textbf{Val AUC (CI)} & \\textbf{$\\Delta$ OOF}",
                       rows, "@{}llcrccc c@{}".replace(" ", "")))

# ---- step 17 group metrics
g = pd.read_csv(GEN / "step17_group_metrics_oof.csv")
rows = [f"{tex(r.name)} & {int(r.n)} & {ci(r.auc, r.lo, r.hi)} & {r.obs:.3f} & {r.pred:.3f} & {r.tpr:.3f} & {r.fpr:.3f} & {r.slope:.2f}" for r in g.itertuples()]
parts.append(longtable("Step 17 (reduced scope, clinical model): out-of-fold performance by group at the Youden threshold.",
                       "tab:app-groups", "\\textbf{Group} & \\textbf{$n$} & \\textbf{AUC (CI)} & \\textbf{Obs.} & \\textbf{Pred.} & \\textbf{TPR} & \\textbf{FPR} & \\textbf{Cal.\\ slope}",
                       rows, "@{}lrcccccc@{}"))

# ---- step 18 robustness
r18 = pd.read_csv(GEN / "step18_robustness_oof.csv")
rows = [f"{tex(r.perturbation)} & {r.clean:.3f} & {r.pert:.3f} & {r.change:+.3f} ({r.lo:+.3f}, {r.hi:+.3f}) & {r.p:.3f} & {100 * r.flips_pct:.1f}" for r in r18.itertuples()]
parts.append(longtable("Step 18 (reduced scope, clinical model): effect of input perturbations on the out-of-fold AUC (held-out patients perturbed, model not retrained).",
                       "tab:app-robust", "\\textbf{Perturbation} & \\textbf{Clean} & \\textbf{Perturbed} & \\textbf{Change (paired 95\\% CI)} & \\textbf{$p$} & \\textbf{Flips (\\%)}",
                       rows, "@{}p{0.36\\linewidth}ccccc@{}"))

# ---- verification table
log = (GEN / "verification_log.txt").read_text(encoding="utf-8").splitlines()
rows = []
for ln in log:
    m = re.match(r"VERIFY (.+?)\s+(oof|val): recomputed ([0-9.]+) vs logged ([0-9.]+)\s+diff ([+-][0-9.]+)", ln)
    if m:
        rows.append(f"{tex(m.group(1))} & {m.group(2)} & {m.group(3)} & {m.group(4)} & {m.group(5)}")
parts.append(longtable("Independent verification: AUC recomputed from the saved patient-level predictions against the value logged by the original run.",
                       "tab:app-verify", "\\textbf{Model} & \\textbf{Set} & \\textbf{Recomputed} & \\textbf{Logged} & \\textbf{Difference}", rows, "@{}p{0.4\\linewidth}cccc@{}"))

OUT.write_text("\n".join(parts), encoding="utf-8")
print("wrote", OUT, len(parts), "tables")
