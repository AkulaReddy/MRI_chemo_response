"""Step 12: Medical Slice Transformer (MST) on frozen DINOv2 embeddings of every tumour slice.

    python -m src.vitonly.mst --embeddings runs/emb/slices_dinov2_b_sub.npz --out runs/s12

Why: step 10 either averaged 8 slice embeddings (probe) or fine-tuned DINOv2 end to end on 2D slices (train AUC
only 0.64 after 8 epochs: it barely learned, and every run cost ~12 GPU-minutes). The Medical Slice Transformer
(Mueller-Franzes et al., Sci Rep 2025) keeps a 2D DINOv2 per slice and learns how to combine the slices with a
single transformer layer; on breast MRI it beat a 3D ResNet (AUC 0.94 vs 0.91, diagnosis task). Here the DINOv2
weights stay frozen (its slice embeddings are computed once, with K augmented views per slice), and only the
small slice-aggregation model is trained, so it can be cross-validated 15 times per variant in minutes and
cannot memorise 1,100 patients' pixels.

Every slice is a token: LayerNorm + linear projection of its embedding, plus a learned embedding of
(relative position in the tumour, relative tumour area, log tumour area) from the cleaned mask (roi.py).
Variants (all trained the same way, so each pair isolates one design choice):
    mean          masked mean of the tokens -> head (= step 10's averaging, but all slices and trainable)
    attn_mil      gated attention pooling (Ilse et al. 2018): learned slice weights, saved for inspection
    mst           [CLS] token + 1 transformer layer (4 heads) -> head: the MST design
    mst_noaux     mst without the auxiliary HR / HER2 heads
    mst_subtype   mst with the subtype one-hot fed to the head (subtype-aware deep model)
Auxiliary heads: the model also predicts HR and HER2 (loss weight 0.3). Subtype is the strongest known pCR
predictor, so asking the slice representation to encode receptor biology is a cheap, label-free regulariser
(multi-task learning, as recommended by the MAMA-MIA challenge organisers).
Training: AdamW (lr 3e-4, wd 0.05), batch 64, per slice a random augmented view, 20% slice dropout, token noise;
early stopping on an inner 15% split of each outer training fold (never the outer test fold).
Evaluation: the repeated outer CV of rcv.py (OOF for every train patient); val = the mean of all fold models.
"""
from __future__ import annotations

import argparse
import time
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
from .slice_embed import load  # noqa: E402

VARIANTS = ("mean", "attn_mil", "mst", "mst_noaux", "mst_subtype")
T0 = time.time()


def log(msg):
    print(f"[mst {time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:.1f} min] {msg}", flush=True)


class SliceModel(nn.Module):
    def __init__(self, d_in, d=256, heads=4, dropout=0.2, pool="mst", n_sub=0):
        super().__init__()
        self.pool = pool
        self.proj = nn.Sequential(nn.LayerNorm(d_in), nn.Dropout(dropout), nn.Linear(d_in, d))
        self.tok = nn.Linear(3, d)
        if pool == "mst":
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            nn.init.normal_(self.cls, std=0.02)
            layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
        elif pool == "attn_mil":
            self.att_v, self.att_u, self.att_w = nn.Linear(d, 128), nn.Linear(d, 128), nn.Linear(128, 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d + n_sub, 3))

    def forward(self, x, tokf, valid, sub=None):
        """x (B, S, D_in), tokf (B, S, 3), valid (B, S) bool -> (logits (B, 3), slice weights (B, S) or None)."""
        h = self.proj(x) + self.tok(tokf)
        w = None
        if self.pool == "mst":
            z = torch.cat([self.cls.expand(len(h), -1, -1), h], 1)
            pad = torch.cat([torch.zeros(len(h), 1, dtype=torch.bool, device=h.device), ~valid], 1)
            z = self.norm(self.enc(z, src_key_padding_mask=pad)[:, 0])
        elif self.pool == "attn_mil":
            a = self.att_w(torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h))).squeeze(-1)
            w = torch.softmax(a.masked_fill(~valid, -1e4), 1)
            z = (w.unsqueeze(-1) * h).sum(1)
        else:
            m = valid.unsqueeze(-1).float()
            z = (h * m).sum(1) / m.sum(1).clamp_min(1)
        if sub is not None:
            z = torch.cat([z, sub], 1)
        return self.head(z), w


class Tokens:
    """All patients' slice embeddings in memory; builds padded batches."""

    def __init__(self, emb, table):
        pos = {p: i for i, p in enumerate(emb["pid"].astype(str))}
        self.rows = [pos.get(p, -1) for p in table.pid.astype(str)]
        self.off = emb["offsets"]
        self.E = torch.from_numpy(emb["emb"].astype(np.float16))                 # (n_slices, V, D)
        area = emb["area"].astype(np.float32)
        tok = np.zeros((len(area), 3), np.float32)
        tok[:, 0] = emb["pos"]
        tok[:, 2] = np.log1p(area) / 8.0
        for p in range(len(self.off) - 1):
            a, b = self.off[p], self.off[p + 1]
            tok[a:b, 1] = area[a:b] / max(area[a:b].max(), 1.0)
        self.T = torch.from_numpy(tok)
        self.V, self.D = self.E.shape[1], self.E.shape[2]

    def batch(self, idx, train, rng, drop=0.2, noise=0.02):
        seqs = []
        for i in idx:
            r = self.rows[i]
            if r < 0:
                seqs.append(None)
                continue
            s = np.arange(self.off[r], self.off[r + 1])
            if train and len(s) > 1:
                keep = rng.random(len(s)) >= drop
                keep[rng.integers(len(s))] = True
                s = s[keep]
            seqs.append(s)
        smax = max([len(s) for s in seqs if s is not None] + [1])
        x = torch.zeros(len(idx), smax, self.D)
        t = torch.zeros(len(idx), smax, 3)
        valid = torch.zeros(len(idx), smax, dtype=torch.bool)
        for j, s in enumerate(seqs):
            if s is None:
                valid[j, 0] = True                              # patient without embeddings: one zero token
                continue
            v = torch.from_numpy(rng.integers(self.V, size=len(s))) if train else torch.zeros(len(s), dtype=torch.long)
            x[j, :len(s)] = self.E[torch.from_numpy(s), v].float()
            t[j, :len(s)] = self.T[torch.from_numpy(s)]
            valid[j, :len(s)] = True
        if train and noise:
            x = x + noise * x.std() * torch.randn_like(x)
        return x, t, valid


def _targets(d, idx):
    hr = d.table.HR.to_numpy(float)[idx]
    her2 = d.table.HER2.to_numpy(float)[idx]
    return torch.tensor(np.stack([d.y[idx], hr, her2], 1), dtype=torch.float32)


def train_one(tokens, d, rows, variant, dev, seed, epochs=40, patience=8, batch=64, lr=3e-4, aux=0.3):
    """One model on `rows` (inner 15% held out for early stopping). Returns the model at its best inner epoch."""
    from sklearn.model_selection import train_test_split
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    strat = d.y[rows].astype(int)
    tr, es = train_test_split(rows, test_size=0.15, random_state=seed, stratify=strat if min(np.bincount(strat)) >= 2 else None)
    pool = {"mean": "mean", "attn_mil": "attn_mil"}.get(variant, "mst")
    n_sub = len(rcv.SUBTYPES) if variant == "mst_subtype" else 0
    model = SliceModel(tokens.D, pool=pool, n_sub=n_sub).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    w_aux = 0.0 if variant == "mst_noaux" else aux
    best, best_state, bad, best_ep = -1.0, None, 0, 0
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(tr)
        for s in range(0, len(perm), batch):
            idx = perm[s:s + batch]
            x, t, v = tokens.batch(idx, True, rng)
            sub = torch.tensor(rcv.onehot_subtype(d.sub[idx]), dtype=torch.float32, device=dev) if n_sub else None
            logit, _ = model(x.to(dev), t.to(dev), v.to(dev), sub)
            y = _targets(d, idx).to(dev)
            loss = F.binary_cross_entropy_with_logits(logit[:, 0], y[:, 0])
            if w_aux:
                for k in (1, 2):
                    m = ~torch.isnan(y[:, k])
                    if m.any():
                        loss = loss + w_aux * F.binary_cross_entropy_with_logits(logit[m, k], y[m, k])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        p, _ = predict(model, tokens, d, es, dev, n_sub)
        a = stats.auc(d.y[es], p)
        a = 0.5 if a != a else a
        if a > best + 1e-4:
            best, bad, best_ep = a, 0, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, best_ep, best


def predict(model, tokens, d, rows, dev, n_sub, batch=128):
    model.eval()
    out, wts = [], []
    with torch.no_grad():
        for s in range(0, len(rows), batch):
            idx = rows[s:s + batch]
            x, t, v = tokens.batch(idx, False, None)
            sub = torch.tensor(rcv.onehot_subtype(d.sub[idx]), dtype=torch.float32, device=dev) if n_sub else None
            logit, w = model(x.to(dev), t.to(dev), v.to(dev), sub)
            out.append(torch.sigmoid(logit[:, 0]).cpu().numpy())
            if w is not None:
                wts += [w[j, :int(v[j].sum())].cpu().numpy() for j in range(len(idx))]
    return np.concatenate(out), wts


def run_variant(tokens, d, variant, dev, repeats, folds, seed, epochs, log_every=5):
    """(metrics row, oof, val, val attention weights or None, mean best epoch)."""
    n_sub = len(rcv.SUBTYPES) if variant == "mst_subtype" else 0
    tr = d.is_train
    vrows = np.flatnonzero(~tr)
    s, n, fold_aucs, eps = np.zeros(len(d.y)), np.zeros(len(d.y)), [], []
    vsum, wsum = np.zeros(len(vrows)), None
    splits = rcv.outer_folds(d, repeats, folds, seed)
    for k, (a, b) in enumerate(splits):
        model, ep, _ = train_one(tokens, d, a, variant, dev, seed * 1000 + k, epochs)
        p, _ = predict(model, tokens, d, b, dev, n_sub)
        fold_aucs.append(stats.auc(d.y[b], p))
        s[b] += p
        n[b] += 1
        eps.append(ep)
        if len(vrows):
            pv, w = predict(model, tokens, d, vrows, dev, n_sub)
            vsum += pv
            if w:
                wsum = w if wsum is None else [x + y for x, y in zip(wsum, w)]
        if (k + 1) % log_every == 0 or k + 1 == len(splits):
            log(f"    {variant}: fold {k + 1}/{len(splits)}, fold AUC so far {np.nanmean(fold_aucs):.3f}, "
                f"best inner epoch {np.mean(eps):.1f}")
    oof = (s / np.maximum(n, 1))[tr]
    val = vsum / len(splits)
    wts = [w / len(splits) for w in wsum] if wsum is not None else None
    return rcv.metrics(d, oof, val, fold_aucs), oof, val, wts, float(np.mean(eps))


def write_report(res, cmp, d, out, a):
    show = ["variant", "best_epoch"] + rcv.key_cols(d) + ["oof_vs_lookup", "oof_vs_lookup_p"]
    lines = [f"# Step 12 results: Medical Slice Transformer on every tumour slice ({time.strftime('%Y-%m-%d %H:%M')})", "",
             f"Train {int(d.is_train.sum())} / val {int((~d.is_train).sum())} patients; {a.repeats} x {a.folds}-fold "
             "outer CV per variant (early stopping on an inner 15% split), val = mean of all fold models.", "",
             "## Every variant", "", rcv.md_table(res[[c for c in show if c in res]]), ""]
    if len(cmp):
        lines += ["## Paired comparisons (b - a, same patients)", "",
                  rcv.md_table(cmp.drop(columns=["question", "a", "b"])), ""]
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embeddings", required=True, help="slice_embed.py npz (ideally with --n-aug 4)")
    ap.add_argument("--out", default="runs/step12")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from src.data.metadata import load_split
    emb = load(a.embeddings)
    pids = emb["pid"].astype(str)
    split = load_split().loc[pids, "split"].to_numpy()
    table = rcv.table_for(pids, split)
    d = rcv.Data(table, split == "train", "cohort")
    tokens = Tokens(emb, table)
    dev = torch.device("cuda:0" if torch.cuda.is_available() and not a.cpu else "cpu")
    if dev.type == "cpu" and not a.cpu:
        log("WARNING: no GPU: the slice models are small, but training them 15 times per variant is slower on the CPU")
    log(f"{len(pids)} patients (train {int(d.is_train.sum())}, val {int((~d.is_train).sum())}), "
        f"{len(emb['area'])} slices, {tokens.V} view(s) per slice, embedding {tokens.D} | device {dev} | args {vars(a)}")
    r, oof, val = rcv.lookup(d, a.repeats, a.folds, a.seed)
    preds = {"subtype_lookup": (oof, val)}
    rows = [{"variant": "subtype_lookup", "best_epoch": np.nan, **r}]
    log(f"  subtype lookup: oof {r['oof_auc']:.3f} | val {r.get('val_auc', np.nan):.3f}")
    att = None
    for v in a.variants:
        t = time.time()
        log(f"variant {v}: {a.repeats} x {a.folds} folds")
        row, o, vv, w, ep = run_variant(tokens, d, v, dev, a.repeats, a.folds, a.seed, a.epochs)
        preds[v] = (o, vv)
        dl = rcv.paired(d.y[d.is_train], preds["subtype_lookup"][0], o)
        rows.append({"variant": v, "best_epoch": ep, **row, "oof_vs_lookup": dl[0], "oof_vs_lookup_p": dl[3]})
        log(f"  {v}: cv {row['cv_auc']:.3f} +- {row['cv_auc_sd']:.3f} | oof {row['oof_auc']:.3f} (within subtype "
            f"{row['oof_within_subtype']:.3f}) | val {row.get('val_auc', np.nan):.3f} | {(time.time() - t) / 60:.1f} min")
        if w is not None:
            vr = np.flatnonzero(~d.is_train)
            att = pd.DataFrame([{"pid": d.pid[i], "slice": j, "weight": float(x)} for i, ws in zip(vr, w)
                                for j, x in enumerate(ws)])
    res = pd.DataFrame(rows)
    pairs = [("pooling", "mean -> attention MIL", "mean", "attn_mil"), ("pooling", "mean -> MST", "mean", "mst"),
             ("pooling", "attention MIL -> MST", "attn_mil", "mst"),
             ("auxiliary heads", "MST without -> with HR/HER2 heads", "mst_noaux", "mst"),
             ("adds to subtype", "subtype lookup -> MST + subtype", "subtype_lookup", "mst_subtype"),
             ("adds to subtype", "subtype lookup -> MST (image only)", "subtype_lookup", "mst")]
    cmp = rcv.compare(pairs, d, preds)
    res.to_csv(out / "results.csv", index=False)
    cmp.to_csv(out / "comparisons.csv", index=False)
    o_df, v_df = rcv.preds_frames(d, preds)
    o_df.to_csv(out / "oof_preds.csv", index=False)
    v_df.to_csv(out / "val_preds.csv", index=False)
    if att is not None:
        att.to_csv(out / "attention_val.csv", index=False)
    image_only = [v for v in ("mean", "attn_mil", "mst", "mst_noaux") if v in preds]
    rcv.stack_frame(d, {f"s12_{v}": preds[v] for v in image_only}).to_csv(out / "stack_inputs.csv", index=False)
    write_report(res, cmp, d, out, a)
    log(f"done -> {out}")
    return res


if __name__ == "__main__":
    main()
