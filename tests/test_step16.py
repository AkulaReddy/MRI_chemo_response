"""Step 16 (foundation-model benchmark) on synthetic caches: encoder zoo interface, embeddings, the full
fm_bench run, the exactness of the linear map behind the CAM, and the Holm correction."""
import shutil

import numpy as np
import pandas as pd
import pytest
import torch

from src.vitonly import fm_bench, fm_zoo, rcv


@pytest.fixture(scope="module")
def caches(tmp_path_factory):
    from tests.synthetic_caches import make_caches
    root = tmp_path_factory.mktemp("syn16")
    make_caches(root, n_train=14, n_val=6, n_unlabeled=0)
    return root


def test_zoo_interface_tiny():
    m = fm_zoo.make("tiny-dinov2")
    x = torch.randn(3, 3, 224, 224)
    f = m(x)
    t, (gh, gw) = m.tokens(x)
    assert f["gap"].shape == (3, m.dim) and t.shape == (3, gh * gw, m.dim)
    torch.testing.assert_close(t.mean(1), f["gap"], atol=1e-4, rtol=1e-4)    # gap = mean of the CAM grid
    assert not any(p.requires_grad for p in m.parameters())


def test_unavailable_is_reported(monkeypatch, tmp_path):
    monkeypatch.delenv("RADIMAGENET_WEIGHTS", raising=False)
    with pytest.raises(fm_zoo.Unavailable):
        fm_zoo.RadImageNetR50(str(tmp_path / "missing.pt"))


def test_radimagenet_loader_accepts_prefixed_checkpoint(tmp_path):
    import torchvision
    net = torchvision.models.resnet50(weights=None)
    sd = {"module." + k: v for k, v in net.state_dict().items()}
    p = tmp_path / "RadImageNet-ResNet50.pt"
    torch.save(sd, p)
    m = fm_zoo.make("radimagenet_r50", radimagenet_path=str(p))
    f = m(torch.randn(2, 3, 224, 224))
    assert f["gap"].shape == (2, 2048)


def test_holm():
    adj = fm_bench.holm([0.01, 0.04, 0.03, np.nan])
    np.testing.assert_allclose(adj[:3], [0.03, 0.06, 0.06])
    assert np.isnan(adj[3])


def test_linear_map_is_exact():
    from src.data.metadata import load_metadata, load_split
    m = load_metadata().drop(columns=["split"]).join(load_split()[["split"]])
    t = m[m.split.isin(["train", "val"]) & m.labeled].groupby("cohort").head(50).reset_index(drop=True)
    d = rcv.Data(t, (t.split == "train").to_numpy(), "protocol")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(len(t), 60))
    X[:, 0] += 1.5 * d.y
    w, b = fm_bench.linear_map(X, d)
    tr = d.is_train
    mdl = rcv.BlockModel("image", False, fm_bench.PCA).fit([X[tr]], d.y[tr], d.sub[tr], d.batch[tr], d.cov[tr])
    p = mdl.predict([X[~tr]], d.sub[~tr], d.batch[~tr], d.cov[~tr])
    logit = np.log(p / (1 - p))
    np.testing.assert_allclose(X[~tr] @ w + b, logit, atol=1e-3)


def test_embed_and_bench_end_to_end(caches, tmp_path):
    from src.vitonly import slice_embed
    emb = tmp_path / "emb"
    path = slice_embed.main(["--out", str(emb), "--backbone", "tiny-dinov2", "--cache-root", str(caches),
                             "--workers", "0", "--cpu"])
    e = slice_embed.load(path)
    rng = np.random.default_rng(1)
    for name in ("dinov2_b", "random_vit"):                 # stand-ins: the same tiny embeddings, perturbed
        e2 = dict(e)
        e2["emb"] = (e["emb"].astype(np.float32) + rng.normal(0, 0.1, e["emb"].shape)).astype(np.float16)
        np.savez(emb / f"slices_{name}_sub.npz", **e2)
    shutil.move(str(path), emb / "slices_mae_sub.npz")
    summ = fm_bench.main(["--embeddings", str(emb), "--out", str(tmp_path / "s16"), "--repeats", "1", "--jobs", "1",
                          "--fracs", "0.5", "1.0", "--cache-root", str(caches), "--skipped", "medsam_b: no internet"])
    assert set(summ.encoder) == {"dinov2_b", "random_vit", "mae"}
    out = tmp_path / "s16"
    for f in ("results.csv", "comparisons.csv", "summary_encoders.csv", "site_leakage.csv", "data_efficiency.csv",
              "added_value.csv", "val_preds.csv", "stack_inputs.csv", "linear_maps.npz", "RESULTS.md"):
        assert (out / f).exists(), f
    st = pd.read_csv(out / "stack_inputs.csv")
    assert {"s16_dinov2_b", "s16_mae", "s16_random_vit"} <= set(st.columns)
    assert "medsam_b" in (out / "RESULTS.md").read_text()
    maps = np.load(out / "linear_maps.npz")
    w = maps["dinov2_b__w"]
    enc = fm_zoo.make("tiny-dinov2")
    cam = fm_bench.cam_maps(enc, torch.randn(2, 3, 224, 224), w)
    assert cam.shape[0] == 2 and cam.ndim == 3
