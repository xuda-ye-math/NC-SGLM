from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deblurring import core


MODEL = ROOT / "outputs" / "prepared" / "model.npz"


def test_model_and_observables():
    model = core.load_model(MODEL)
    assert model["t"].shape == (1, 64, 64)
    assert model["e"].shape == (4, 1, 64, 64)
    assert len(model["probe_axes"]) == 16
    values = core.stats(model, model["initial_z"][None])
    assert values.shape == (1, 8224)
    assert np.isfinite(values).all()


def test_full_batch_matches_full_gradient():
    model = core.load_model(MODEL)
    rng = np.random.default_rng(202630001)
    z = rng.normal(size=(1,) + model["t"].shape)
    chi = np.zeros_like(z)
    indices = np.arange(model["e"].size, dtype=int)[None]
    h = 1e-5
    _, gradient = core.full_ug(model, z)
    updated, sample = core.batch_step(model, z, chi, indices, h, "SGLD")
    np.testing.assert_allclose(sample, z, rtol=0, atol=0)
    np.testing.assert_allclose(updated, z - h * gradient, rtol=2e-12, atol=2e-14)


def test_included_sampling_summaries():
    for method in ["CC-SGLM", "SGLM", "CC-SGLD", "SGLD"]:
        files = sorted((ROOT / "outputs" / "formal_sampling" / method).glob("group_*.summary.npz"))
        assert len(files) == 10
        with np.load(files[0], allow_pickle=False) as data:
            assert data["stats_mean"].shape == (2, 8224)
            assert data["cost_stats"].shape == (9, 2, 8224)
            assert int(data["recorded_states"]) == 4_000_000
