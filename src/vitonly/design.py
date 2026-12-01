"""Rebuild the step-15 model inputs (clinical + tumour size + level-1 image scores) for steps 17-18.

Steps 17 (explain / fairness / metrics) and 18 (robustness / OOD / uncertainty / decision policy) analyse the SAME
kind of model as step 15, so they need its design matrix: clinical variables, tumour size, the kinetic score and the
out-of-fold image scores of steps 11-14 (stack_inputs.csv). The logic is the one in trust.main(); it is repeated
here, not imported, so that the tested step-15 code stays untouched.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import rcv, trust
from .stacking import clinical_block, image_basics, logit

SENSITIVE = ("age", "menopause", "race")            # name prefixes of the demographic inputs


@dataclass
class Design:
    table: object
    d: rcv.Data
    X: np.ndarray
    names: list
    mono: list
    scores: list
    caches: dict | None
    groups: dict = field(default_factory=dict)       # input group -> column indices

    @property
    def is_train(self):
        return self.d.is_train


def group_indices(names):
    g = {"subtype (HR, HER2)": [], "demographics (age, menopause, race)": [], "tumour size": [], "image scores": []}
    for i, n in enumerate(names):
        if n in ("HR", "HER2"):
            g["subtype (HR, HER2)"].append(i)
        elif n.startswith(SENSITIVE):
            g["demographics (age, menopause, race)"].append(i)
        elif n.startswith("log_"):
            g["tumour size"].append(i)
        elif n.startswith("logit("):
            g["image scores"].append(i)
    return {k: v for k, v in g.items() if v}


def build(inputs=(), cache_root=None, prefer="v2", cohorts=("ispy1", "ispy2", "duke"), limit=0,
          scores=None, kinetic=True, repeats=2, folds=5, jobs=4, log=print) -> Design:
    scores = list(scores) if scores is not None else list(trust.DEFAULT_SCORES)
    table, caches = trust.load_patients(cache_root, prefer, list(cohorts), limit)
    d = rcv.Data(table, (table.split == "train").to_numpy(), "protocol")
    tr, va = d.is_train, ~d.is_train
    clin = clinical_block(table)
    names = trust._clin_names(table, clin.shape[1]) + ["log_bbox_volume"]
    blocks, mono = [clin, table.log_bbox_vol.to_numpy(float)[:, None]], [0] * (clin.shape[1] + 1)
    have = {}
    if caches is not None and kinetic:
        vol, kin = image_basics(table, caches, jobs)
        _, o, v = rcv.evaluate([kin], d, "image", False, repeats, folds)
        have["s13_kin16"] = (o, v)
        blocks.append(vol[:, None])
        names.append("log_mask_volume")
        mono.append(0)
    import pandas as pd
    for f in trust.find_inputs(list(inputs)):
        df = pd.read_csv(f, dtype={"pid": str})
        cols = [c for c in df.columns if trust.SCORE_RE.match(c)]
        m = pd.DataFrame({"pid": d.pid, "split": np.where(tr, "train", "val")}).merge(
            df[["pid", "split"] + cols], on="pid", how="left", suffixes=("", "_in"))
        if (m.split_in.notna() & (m.split_in != m.split)).sum():
            log(f"  WARNING {f}: patients with a different split: file skipped")
            continue
        for c in cols:
            if c in have:
                continue
            x = m[c].to_numpy(float)
            if np.isnan(x).mean() > 0.2:
                log(f"  {f}: {c} missing for {np.isnan(x).mean():.0%}: skipped")
                continue
            have[c] = (x[tr], x[va])
    use = sorted(have) if scores == ["all"] else [s for s in ["s13_kin16"] + scores if s in have]
    S = np.full((len(d.y), len(use)), np.nan)
    for j, s in enumerate(use):
        S[tr, j], S[va, j] = have[s]
    Xc = np.hstack(blocks)
    X = np.hstack([Xc, logit(S)]) if use else Xc
    names_all = names + [f"logit({s})" for s in use]
    mono_all = mono + [1] * len(use)
    log(f"  design: {len(d.y)} patients (train {int(tr.sum())}, val {int(va.sum())}) | {X.shape[1]} inputs: "
        f"{len(names)} clinical / size + {len(use)} image scores {use}")
    return Design(table, d, X, names_all, mono_all, use, caches, group_indices(names_all))
