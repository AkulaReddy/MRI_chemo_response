"""Steps 17-18 end to end on tiny synthetic caches (CPU, a few minutes): the step-15 outputs feed both steps."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")


@pytest.fixture(scope="module")
def caches(tmp_path_factory):
    from tests.synthetic_caches import make_caches
    root = tmp_path_factory.mktemp("syn")
    make_caches(root, n_train=24, n_val=10, n_unlabeled=0)
    return root


@pytest.fixture(scope="module")
def trust_out(caches, tmp_path_factory):
    from src.vitonly import trust
    out = tmp_path_factory.mktemp("s15")
    trust.main(["--out", str(out), "--cache-root", str(caches), "--repeats", "1", "--learners", "lr", "gbm", "--jobs", "1"])
    return out


@pytest.fixture(scope="module")
def encoder(tmp_path_factory):
    import torch

    from src.vitonly import ssl3d
    p = tmp_path_factory.mktemp("enc") / "encoder_ssl.pt"
    torch.manual_seed(0)
    torch.save(ssl3d.Encoder3D(8).state_dict(), p)
    return p


def test_helpers():
    from src.vitonly import explain17 as e
    assert abs(e.wilson(50, 100)[0] - 0.404) < 0.01 and abs(e.wilson(50, 100)[1] - 0.596) < 0.01
    p = e.holm([0.01, 0.04, 0.03])
    assert np.allclose(p, [0.03, 0.06, 0.06])
    assert 0 < e.hm_se(0.7, 50, 100) < 0.1
    r = e.op_row([1, 1, 0, 0, 0], [0.9, 0.2, 0.1, 0.8, 0.1], 0.5)
    assert (r["TP"], r["FP"], r["TN"], r["FN"]) == (1, 1, 2, 1)
    from src.vitonly import imgprobe as ip
    import torch
    x = torch.randint(0, 255, (2, 3, 16, 96, 96), dtype=torch.uint8)
    for name in ip.PERTURBATIONS:
        y = ip.perturb(x, name)
        assert y.shape == x.shape and torch.isfinite(y).all() and y.min() >= 0 and y.max() <= 1, name
    assert (ip.perturb(x, "noise sd 0.05", 3) == ip.perturb(x, "noise sd 0.05", 3)).all()


def test_step18(caches, trust_out, encoder, tmp_path):
    from src.vitonly import robust18
    out = tmp_path / "s18"
    robust18.main(["--inputs", str(trust_out), "--out", str(out), "--cache-root", str(caches), "--repeats", "1", "--jobs", "1",
                   "--workers", "0", "--cpu", "--encoder", str(encoder), "--image-n", "12", "--draws", "2", "--bag-oof", "3",
                   "--bag-val", "4"])
    for f in ("perturbation_tabular.csv", "perturbation_image.csv", "loco.csv", "ood_detection.csv", "ood_vs_error.csv",
              "domain_shift.csv", "uncertainty_groups.csv", "uncertainty_drivers.csv", "learning_curve.csv",
              "cohort_heterogeneity.csv", "thresholds.csv", "cost_thresholds.csv", "zones.csv", "coverage_curve.csv",
              "envelope.csv", "ROBUSTNESS_UNCERTAINTY_REPORT.md"):
        assert (out / f).exists(), f
    pt = pd.read_csv(out / "perturbation_tabular.csv")
    assert {"oof", "val"} <= set(pt.set) and (pt.class_flips_pct.between(0, 1)).all()
    assert len(pd.read_csv(out / "perturbation_image.csv")) == 18


def test_step17(caches, trust_out, encoder, tmp_path):
    from src.vitonly import explain17
    out = tmp_path / "s17"
    summ = explain17.main(["--inputs", str(trust_out), "--out", str(out), "--cache-root", str(caches), "--repeats", "1",
                           "--jobs", "1", "--workers", "0", "--cpu", "--encoder", str(encoder), "--occlusion-n", "4"])
    assert len(summ) >= 3
    for f in ("zoo_summary.csv", "zoo_metrics.csv", "zoo_vs_ref.csv", "power.csv", "fairness_groups.csv", "fairness_gaps.csv",
              "calibration_test.csv", "representation.csv", "grouped_importance.csv", "plausibility.csv",
              "patient_explanations.csv", "error_profile.csv", "occlusion_patients.csv", "occlusion_channels.csv",
              "EXPLAIN_FAIRNESS_REPORT.md"):
        assert (out / f).exists(), f
    z = pd.read_csv(out / "zoo_metrics.csv")
    assert {"youden", "rule_out_sens90", "rule_in_spec90"} <= set(z.operating_point)
