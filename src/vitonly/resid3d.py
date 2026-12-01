"""Step 14: clinical-offset residual 3D CNN, fine-tuned from the step-13 SimCLR encoder, protocol-adversarial.

    python -m src.vitonly.resid3d --out runs/s14 [--ssl-weights .../encoder_ssl.pt] [--repeats 2]

Why (what steps 9-13 showed):
  * Every image-only model plateaus at OOF AUC 0.58-0.62, while clinical + tumour size reaches ~0.70. The image's
    real value is the small increment on top of the clinical data (+0.016 OOF in the step-13 stack, p 0.028).
  * When a network is also asked to predict subtype (auxiliary HR/HER2 heads, step 12: -0.022) or is fed subtype
    (mst_subtype: 0.591, worse than a logistic regression), it spends its capacity re-learning what the clinical
    variables already say, and does worse.
  * The SimCLR encoder (step 13a) gave the best image signal, but it was only ever used FROZEN (linear probe).
  * Every image model is at chance on Duke: the networks learn site / protocol appearance.
So this step trains the image network ONLY on what the clinical model cannot explain (residual / offset learning,
as in boosting from a fixed prior, or the "offset" term of a GLM):

    logit(pCR) = offset (clinical + tumour size logistic regression, fixed)  +  f(3D tumour image)

f is the SimCLR encoder (fine-tuned: the last two stages) and a zero-initialised linear head, so training starts
exactly at the clinical model and the image can only move a patient away from it when that lowers the loss. A
protocol head behind a gradient-reversal layer (DANN, Ganin et al. 2016) pushes the embedding to stop encoding the
acquisition protocol (batch = cohort x pixel size x slice thickness, as ComBat in steps 9-13).

Leakage control: the offset for a training patient is a CROSS-FITTED prediction (inner 5-fold), so the network
never sees an offset computed with that patient's own label; the held-out patients get the offset from the
clinical model fitted on the fold's training rows. Early stopping uses an inner 15% of the fold's training rows.
Scoring: R x 5-fold CV on the train split (the same folds as steps 11-13, rcv.outer_folds) -> OOF on ~1,100
patients; a refit on all train -> val. Outputs: results.csv, comparisons.csv, oof_preds.csv, val_preds.csv,
stack_inputs.csv (s14_resid3d = the image residual, s14_resid3d_comb = offset + residual), train_log.csv,
RESULTS.md.
"""
from __future__ import annotations

import argparse
import glob
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import src

src.hide_broken_torchaudio()
from src import stats  # noqa: E402

from . import rcv  # noqa: E402
from .radiomics2 import load_table  # noqa: E402
from .slabs import cache_label  # noqa: E402
from .ssl3d import Encoder3D, augment, build_volumes, pretrain  # noqa: E402
from .stacking import clinical_block  # noqa: E402

T0 = time.time()


def log(msg):
    print(f"[resid3d {time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:.1f} min] {msg}", flush=True)


# ------------------------------------------------------------------------------------------ clinical offset
def clinical_design(table, site=False):
    """Clinical block (age, menopause, race with missing flags, HR, HER2) + log tumour-box volume (metadata, all
    cohorts). site=True adds cohort one-hot (a site shortcut: reported, never the default)."""
    X = [clinical_block(table), table.log_bbox_vol.to_numpy(float)[:, None]]
    if site:
        X.append(np.stack([(table.cohort == c).to_numpy(float) for c in ("ispy1", "ispy2")], 1))
    return np.hstack(X)


def _clin_model(seed=0):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegressionCV(Cs=list(rcv.CS) + [3.0], scoring="roc_auc", max_iter=5000,
                                              cv=StratifiedKFold(3, shuffle=True, random_state=seed)))


def _logit_of(model, X):
    p = np.clip(model.predict_proba(X)[:, 1], 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def offsets(Xc, y, rows_fit, rows_pred, seed=0, inner=5):
    """(cross-fitted logits for rows_fit, logits for rows_pred from a model fitted on all rows_fit)."""
    from sklearn.model_selection import StratifiedKFold
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        o_fit = np.zeros(len(rows_fit))
        k = max(2, min(inner, int(min((y[rows_fit] == 0).sum(), (y[rows_fit] == 1).sum()))))
        for a, b in StratifiedKFold(k, shuffle=True, random_state=seed).split(rows_fit, y[rows_fit]):
            m = _clin_model(seed).fit(Xc[rows_fit[a]], y[rows_fit[a]])
            o_fit[b] = _logit_of(m, Xc[rows_fit[b]])
        m = _clin_model(seed).fit(Xc[rows_fit], y[rows_fit])
        return o_fit, _logit_of(m, Xc[rows_pred])


# --------------------------------------------------------------------------------------------------- model
class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class ResidualNet(nn.Module):
    def __init__(self, n_batches, width=32, dropout=0.3):
        super().__init__()
        self.enc = Encoder3D(width)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.enc.dim, 1)
        nn.init.zeros_(self.head.weight)                 # start exactly at the clinical model
        nn.init.zeros_(self.head.bias)
        self.adv = nn.Sequential(nn.Linear(self.enc.dim, 64), nn.ReLU(), nn.Linear(64, max(n_batches, 2)))

    def forward(self, x, lam=0.0):
        z = self.enc(x)
        r = self.head(self.drop(z)).squeeze(1)
        return r, self.adv(_GradReverse.apply(z, lam))


def _freeze(net, train_stages):
    """Train only the last `train_stages` residual stages of the encoder (+ heads); 4 = everything."""
    for p in net.enc.stem.parameters():
        p.requires_grad = train_stages >= 5
    for i, blk in enumerate(net.enc.layers):
        for p in blk.parameters():
            p.requires_grad = i >= len(net.enc.layers) - train_stages


def _predict(net, X, dev, batch=64, tta=True):
    net.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(X), batch):
            xb = X[s:s + batch].to(dev).float() / 255.0
            views = [xb, xb.flip(4), xb.flip(3)] if tta else [xb]
            out.append(torch.stack([net(v)[0].float() for v in views]).mean(0).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train_residual(X, off, y, bat, rows, rows_out, cfg, dev, init, seed):
    """Fit on `rows` (inner 15% held back for early stopping) -> residual logits for `rows_out`, history."""
    from sklearn.model_selection import train_test_split
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    fit, es = train_test_split(rows, test_size=0.15, stratify=y[rows], random_state=seed)
    net = ResidualNet(int(bat.max()) + 1, cfg.width, cfg.dropout).to(dev)
    if init is not None:
        net.enc.load_state_dict(init)
    _freeze(net, cfg.train_stages)
    enc_p = [p for p in net.enc.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": cfg.lr_enc},
                             {"params": list(net.head.parameters()) + list(net.adv.parameters()), "lr": cfg.lr_head}],
                            weight_decay=cfg.wd)
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    off_t, y_t, b_t = (torch.as_tensor(v) for v in (off, y.astype(np.float32), bat.astype(np.int64)))
    best, best_state, best_ep, bad, hist = -1.0, None, -1, 0, []
    steps = max(1, len(fit) // cfg.batch)
    for ep in range(cfg.epochs):
        net.train()
        perm = fit[torch.randperm(len(fit), generator=gen).numpy()]
        lam = cfg.adv * min(1.0, ep / max(1, cfg.epochs // 3))     # ramp the adversary in
        losses = []
        for s in range(steps):
            idx = perm[s * cfg.batch:(s + 1) * cfg.batch]
            xb = augment(X[idx].to(dev, non_blocking=True).float() / 255.0, gen) if cfg.augment else \
                X[idx].to(dev).float() / 255.0
            with torch.autocast(device_type=dev.type, enabled=use_amp):
                r, a = net(xb, lam)
                logit = off_t[idx].to(dev).float() + r.float()
                loss = F.binary_cross_entropy_with_logits(logit, y_t[idx].to(dev))
                loss = loss + cfg.l2_resid * (r.float() ** 2).mean()           # keep the residual small
                if cfg.adv > 0:
                    loss = loss + F.cross_entropy(a.float(), b_t[idx].to(dev))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss))
        r_es = _predict(net, X[es], dev, tta=False)
        auc_es = stats.auc(y[es], off[es] + r_es)
        hist.append({"epoch": ep, "loss": float(np.mean(losses)), "es_auc_comb": auc_es,
                     "es_auc_offset": stats.auc(y[es], off[es]), "es_auc_resid": stats.auc(y[es], r_es)})
        if auc_es > best + 1e-4:
            best, best_ep, bad = auc_es, ep, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    net.load_state_dict(best_state)
    return _predict(net, X[rows_out], dev), pd.DataFrame(hist).assign(best_epoch=best_ep)


def find_ssl_weights(explicit, roots=("/kaggle/input", "/kaggle/working")):
    if explicit:
        return explicit
    for r in roots:
        hits = sorted(glob.glob(f"{r}/**/encoder_ssl.pt", recursive=True))
        if hits:
            return hits[0]
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/resid3d")
    ap.add_argument("--ssl-weights", default=None, help="encoder_ssl.pt from step 13 (searched under /kaggle/input)")
    ap.add_argument("--ssl-epochs", type=int, default=100, help="SimCLR epochs if no step-13 encoder is attached")
    ap.add_argument("--ssl-max-minutes", type=float, default=90.0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr-enc", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--train-stages", type=int, default=2, help="encoder stages fine-tuned (0 = frozen, 4 = all)")
    ap.add_argument("--adv", type=float, default=0.1, help="protocol-adversarial weight (0 = off)")
    ap.add_argument("--l2-resid", type=float, default=0.01)
    ap.add_argument("--no-augment", dest="augment", action="store_false")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--site", action="store_true", help="add the cohort to the clinical offset (site shortcut)")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cohorts", nargs="*", default=["ispy1", "ispy2", "duke"])
    ap.add_argument("--cache-root", nargs="*", default=None)
    ap.add_argument("--prefer", default="v2", choices=["v1", "v2", "raw", "uint8"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0" if torch.cuda.is_available() and not a.cpu else "cpu")
    if dev.type == "cpu" and not a.cpu:
        raise SystemExit("No GPU: fine-tuning a 3D CNN 10+ times takes many hours on the CPU.\n"
                         "Kaggle: Session options -> Accelerator -> GPU T4 x2, then Run All again.")
    log(f"step 1/5: patients, clinical offset inputs, volumes | device "
        f"{torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'} | args {vars(a)}")
    table, caches, cohorts = load_table(a.cache_root, a.prefer, a.cohorts, a.limit)
    for c in cohorts:
        log(f"  cache {c}: {cache_label(caches[c])}")
    X, ok = build_volumes(table, caches, a.workers)
    if not ok.all():
        log(f"  {int((~ok).sum())} volumes failed and are dropped")
        table, X = table[ok].reset_index(drop=True), X[torch.from_numpy(ok)]
    d = rcv.Data(table, (table.split == "train").to_numpy(), "protocol")
    y = d.y
    Xc = clinical_design(table, a.site)
    bat = pd.factorize(pd.Series(d.batch))[0]
    log(f"  train {int(d.is_train.sum())} | val {int((~d.is_train).sum())} | clinical columns {Xc.shape[1]} | "
        f"protocol batches {bat.max() + 1}")

    log("step 2/5: the encoder initialisation")
    w = find_ssl_weights(a.ssl_weights)
    if w:
        init = torch.load(w, map_location="cpu")
        log(f"  SimCLR encoder from step 13: {w}")
        src_init = "step-13 SimCLR encoder"
    else:
        log("  no encoder_ssl.pt attached (attach your step-13 notebook output to skip this): SimCLR pretraining here")
        allt, _, _ = load_table(a.cache_root, a.prefer, a.cohorts, 0, labeled_only=False)
        unl = allt[~allt.labeled.astype(bool)]
        if a.limit:
            unl = unl.sample(min(a.limit, len(unl)), random_state=0)
        Xu, oku = build_volumes(unl.reset_index(drop=True), caches, a.workers)
        pool = torch.cat([X, Xu[torch.from_numpy(oku)]])
        enc, hist = pretrain(pool, dev, a.ssl_epochs, 64, 1e-3, a.ssl_max_minutes, width=a.width)
        hist.to_csv(out / "ssl_loss.csv", index=False)
        torch.save(enc.state_dict(), out / "encoder_ssl.pt")
        init = {k: v.cpu() for k, v in enc.state_dict().items()}
        src_init = f"SimCLR pretrained here ({len(hist)} epochs)"

    log(f"step 3/5: {a.repeats} x {a.folds}-fold CV, one residual network per fold")
    tr_idx = np.flatnonzero(d.is_train)
    pos = {r: i for i, r in enumerate(tr_idx)}
    s_res, s_comb, s_off, n = (np.zeros(len(tr_idx)) for _ in range(4))
    fold_rows, logs = [], []
    for k, (A, B) in enumerate(rcv.outer_folds(d, a.repeats, a.folds)):
        oA, oB = offsets(Xc, y, A, B, seed=k)
        off = np.zeros(len(y))
        off[A], off[B] = oA, oB
        r, h = train_residual(X, off, y, bat, A, B, a, dev, init, seed=k)
        ib = np.array([pos[i] for i in B])
        s_res[ib] += r
        s_comb[ib] += 1 / (1 + np.exp(-(oB + r)))
        s_off[ib] += 1 / (1 + np.exp(-oB))
        n[ib] += 1
        fr = {"fold": k, "auc_offset": stats.auc(y[B], oB), "auc_comb": stats.auc(y[B], oB + r),
              "auc_resid": stats.auc(y[B], r), "best_epoch": int(h.best_epoch.iloc[0]), "epochs_run": len(h)}
        fold_rows.append(fr)
        logs.append(h.assign(fold=k))
        log(f"  fold {k + 1}/{a.repeats * a.folds}: offset {fr['auc_offset']:.3f} -> offset + image "
            f"{fr['auc_comb']:.3f} (image residual alone {fr['auc_resid']:.3f}), best epoch {fr['best_epoch']}")
    n = np.maximum(n, 1)
    oof_res, oof_comb, oof_off = s_res / n, s_comb / n, s_off / n

    log("step 4/5: refit on all train -> val")
    va = np.flatnonzero(~d.is_train)
    oT, oV = offsets(Xc, y, tr_idx, va, seed=99)
    off = np.zeros(len(y))
    off[tr_idx], off[va] = oT, oV
    r_val, h = train_residual(X, off, y, bat, tr_idx, va, a, dev, init, seed=99)
    logs.append(h.assign(fold="final"))
    val_res, val_comb, val_off = r_val, 1 / (1 + np.exp(-(oV + r_val))), 1 / (1 + np.exp(-oV))

    log("step 5/5: metrics, paired comparisons, outputs")
    fa = pd.DataFrame(fold_rows)
    rl, ol, vl = rcv.lookup(d, a.repeats, a.folds)
    preds = {"subtype_lookup": (ol, vl), "clinical_offset": (oof_off, val_off),
             "image_residual": (oof_res, val_res), "offset+image": (oof_comb, val_comb)}
    rows = [{"model": "subtype_lookup", **rl},
            {"model": "clinical_offset", **rcv.metrics(d, oof_off, val_off, fa.auc_offset.values)},
            {"model": "image_residual", **rcv.metrics(d, oof_res, val_res, fa.auc_resid.values)},
            {"model": "offset+image", **rcv.metrics(d, oof_comb, val_comb, fa.auc_comb.values)}]
    res = pd.DataFrame(rows)
    pairs = [("image adds to clinical", "clinical offset -> offset + image", "clinical_offset", "offset+image"),
             ("vs lookup", "subtype lookup -> offset + image", "subtype_lookup", "offset+image")]
    cmp = rcv.compare(pairs, d, preds)
    res.to_csv(out / "results.csv", index=False)
    cmp.to_csv(out / "comparisons.csv", index=False)
    fa.to_csv(out / "folds.csv", index=False)
    pd.concat(logs).to_csv(out / "train_log.csv", index=False)
    o_df, v_df = rcv.preds_frames(d, preds)
    o_df.to_csv(out / "oof_preds.csv", index=False)
    v_df.to_csv(out / "val_preds.csv", index=False)
    sig = lambda v: 1 / (1 + np.exp(-np.asarray(v, float)))   # noqa: E731
    rcv.stack_frame(d, {"s14_resid3d": (sig(oof_res), sig(val_res)),
                        "s14_resid3d_comb": (oof_comb, val_comb)}).to_csv(out / "stack_inputs.csv", index=False)
    show = ["model"] + rcv.key_cols(d)
    lines = [f"# Step 14 results: clinical-offset residual 3D CNN ({time.strftime('%Y-%m-%d %H:%M')})", "",
             f"Encoder init: {src_init}; fine-tuned stages {a.train_stages}; protocol adversary weight {a.adv}; "
             f"{a.repeats} x {a.folds}-fold CV on {len(tr_idx)} train patients, refit -> {len(va)} val. "
             f"Mean best epoch {fa.best_epoch.mean():.1f}.", "",
             "`image_residual` is the image network's own score: what it adds beyond the clinical model "
             "(its AUC within subtype is the image's value beyond receptor status).", "",
             "## Models", "", rcv.md_table(res[[c for c in show if c in res]]), "",
             "## Paired comparisons (b - a, same patients)", "", rcv.md_table(cmp.drop(columns=["question", "a", "b"])), ""]
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    log(f"done -> {out}")
    return res


if __name__ == "__main__":
    main()
