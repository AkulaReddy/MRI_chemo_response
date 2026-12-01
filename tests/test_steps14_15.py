"""Steps 14-15 end to end on tiny synthetic caches (CPU, ~2 min)."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")


@pytest.fixture(scope="module")
def caches(tmp_path_factory):
    from tests.synthetic_caches import make_caches
    root = tmp_path_factory.mktemp("syn")
    make_caches(root, n_train=20, n_val=8, n_unlabeled=6)
    return root


def test_offsets_are_cross_fitted():
    from src.vitonly.resid3d import offsets
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 4))
    y = (X[:, 0] + rng.normal(size=120) > 0).astype(float)
    rows, pred = np.arange(100), np.arange(100, 120)
    o_fit, o_pred = offsets(X, y, rows, pred)
    assert o_fit.shape == (100,) and o_pred.shape == (20,) and np.isfinite(o_fit).all()


def test_resid3d_and_trust_run(caches, tmp_path):
    from src.vitonly import resid3d, trust
    out14 = tmp_path / "s14"
    res = resid3d.main(["--out", str(out14), "--cache-root", str(caches), "--cpu", "--repeats", "1", "--epochs", "1",
                        "--ssl-epochs", "1", "--workers", "0", "--batch", "8"])
    assert set(res.model) >= {"clinical_offset", "offset+image"}
    st = pd.read_csv(out14 / "stack_inputs.csv")
    assert {"s14_resid3d", "s14_resid3d_comb"} <= set(st.columns)
    out15 = tmp_path / "s15"
    res = trust.main(["--inputs", str(out14), "--out", str(out15), "--cache-root", str(caches), "--repeats", "1",
                      "--learners", "lr", "gbm", "--site", "--jobs", "1"])
    assert "clinical+images|ensemble" in set(res.model)
    for f in ("TRUST_REPORT.md", "subgroups.csv", "confusion.csv", "calibration.csv", "loco.csv", "conformal.csv"):
        assert (out15 / f).exists(), f
