"""Steps 11-13 code on synthetic caches (tests/synthetic_caches.py): mask rule, Nyul, repeated nested CV, radiomics
2.0 extraction, slice embeddings, slice transformer, SimCLR and stacking, each end to end on a few patients."""
import numpy as np
import pandas as pd
import pytest

from src.vitonly import radiomics2, rcv, roi


@pytest.fixture(scope="module")
def caches(tmp_path_factory):
    from tests.synthetic_caches import make_caches
    root = tmp_path_factory.mktemp("syn")
    make_caches(root, n_train=12, n_val=6, n_unlabeled=6)
    return root


def test_clean_roi_keeps_largest_and_fills_holes():
    r = np.zeros((5, 20, 20), bool)
    r[1:4, 5:15, 5:15] = True
    r[2, 9:11, 9:11] = False                       # a hole
    r[0, 0, 0] = True                              # a speck
    c = roi.clean_roi(r)
    assert c[2, 9:11, 9:11].all() and not c[0, 0, 0]


def test_nyul_maps_landmarks_onto_scale():
    rng = np.random.default_rng(0)
    L = np.stack([np.percentile(rng.gamma(2, s, 5000), radiomics2.LANDMARKS) for s in (1, 3, 10)])
    s = radiomics2.nyul_scale(L)
    assert np.all(np.diff(s) > 0) and abs(s[0]) < 1e-6 and abs(s[-1] - 100) < 1e-2   # +eps keeps it strictly increasing
    np.testing.assert_allclose(radiomics2.nyul_map(L[1].copy(), L[1], s), s, atol=1e-3)
    x = np.array([L[1, 0] - 1, L[1, -1] + 1])
    y = radiomics2.nyul_map(x, L[1], s)
    assert y[0] < s[0] and y[1] > s[-1]             # linear extrapolation, not clamping


def test_repeated_cv_paired_oof():
    from src.data.metadata import load_metadata, load_split
    m = load_metadata().drop(columns=["split"]).join(load_split()[["split"]])
    t = m[m.split.isin(["train", "val"]) & m.labeled].groupby("cohort").head(60).reset_index(drop=True)
    d = rcv.Data(t, (t.split == "train").to_numpy(), "protocol")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(len(t), 10))
    X[:, 0] += 2 * d.y
    for mode in rcv.MODES:
        r, oof, val = rcv.evaluate([X], d, mode, combat=True, repeats=2)
        assert len(oof) == d.is_train.sum() and len(val) == (~d.is_train).sum()
        assert r["oof_auc"] > 0.7 and r["cv_auc"] > 0.7
    E = rng.normal(size=(len(t), 100))
    r, _, _ = rcv.evaluate([X, E], d, "image", repeats=1, pca=[None, 8])
    assert r["oof_auc"] > 0.6


def test_radiomics2_and_step11(caches, tmp_path):
    from src.vitonly import step11
    radiomics2.main(["--out", str(tmp_path / "r2"), "--cache-root", str(caches), "--jobs", "1"])
    f = pd.read_csv(tmp_path / "r2" / "features.csv")
    for p in ("kin_", "t9_", "tn_", "peri_", "hab_", "vol_"):
        assert any(c.startswith(p) for c in f.columns), p
    assert f.filter(like="tn_").notna().mean().mean() > 0.9
    res = step11.main(["--features", str(tmp_path / "r2"), "--out", str(tmp_path / "s11"), "--repeats", "1",
                       "--jobs", "1", "--modes", "image", "+subtype"])
    assert {"radiomics2", "kin16"} <= set(res.set)
    assert (tmp_path / "s11" / "stack_inputs.csv").exists()


def test_slice_embed_mst_ssl_stacking(caches, tmp_path):
    from src.vitonly import mst, slice_embed, ssl3d, stacking
    path = slice_embed.main(["--out", str(tmp_path / "emb"), "--backbone", "tiny-dinov2", "--n-aug", "1",
                             "--cache-root", str(caches), "--workers", "0", "--cpu"])
    e = slice_embed.load(path)
    assert e["emb"].shape[1] == 2 and len(e["offsets"]) == len(e["pid"]) + 1
    res = mst.main(["--embeddings", str(path), "--out", str(tmp_path / "s12"), "--repeats", "1", "--epochs", "2",
                    "--variants", "mean", "mst", "--cpu"])
    assert {"mean", "mst"} <= set(res.variant)
    ssl3d.main(["--out", str(tmp_path / "ssl"), "--epochs", "1", "--batch", "8", "--width", "8", "--repeats", "1",
                "--jobs", "1", "--workers", "0", "--cache-root", str(caches), "--cpu"])
    res = stacking.main(["--inputs", str(tmp_path / "s12"), str(tmp_path / "ssl"), "--out", str(tmp_path / "st"),
                         "--repeats", "1", "--jobs", "1", "--cache-root", str(caches)])
    assert "clinical+volume+all_images" in set(res.model)
