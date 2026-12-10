"""Shard comparison on synthetic batches (no CRY tables needed)."""
import numpy as np
import pytest

pytest.importorskip("scipy")

from cryjax import compare as C
from cryjax.native import PARTICLE_DTYPE, CryBatch


def synthetic(seed, showers=4000, muon_fraction=0.7, steep=False):
    rng = np.random.default_rng(seed)
    mult = rng.integers(1, 4, showers)
    n = int(mult.sum())
    rows = np.zeros(n, PARTICLE_DTYPE)
    rows["shower"] = np.repeat(np.arange(showers), mult)
    rows["pdg"] = np.where(rng.random(n) < muon_fraction, rng.choice([13, -13], n), 22)
    rows["ke"] = 10**rng.uniform(1, 4, n)
    w = -np.sqrt(rng.random(n)) if steep else -rng.random(n)
    phi = rng.uniform(-np.pi, np.pi, n)
    s = np.sqrt(1-w*w)
    rows["u"], rows["v"], rows["w"] = s*np.cos(phi), s*np.sin(phi), w
    rows["x"], rows["y"] = rng.uniform(-150, 150, n), rng.uniform(-150, 150, n)
    clocks = np.cumsum(rng.exponential(5e-8, showers))
    rows["t"] = clocks[rows["shower"]] + 10**rng.uniform(-8, -5, n)
    return CryBatch(rows, clocks, 0.0)


def test_identical_models_agree():
    a = [C.summarise(synthetic(i)) for i in range(6)]
    b = [C.summarise(synthetic(100 + i)) for i in range(6)]
    report = C.compare(a, b)
    assert report["family"]["tested_bins"] > 50
    assert report["family"]["bonferroni_min_p"] > 1e-3
    assert report["metrics"]["particles_per_shower"]["ratio"] == pytest.approx(1, abs=0.02)


def test_a_species_change_is_flagged_by_the_rates():
    """A species mix change moves the per-species rates; per-bin shape tests are not built to see it."""
    a = [C.summarise(synthetic(i)) for i in range(6)]
    b = [C.summarise(synthetic(100 + i, muon_fraction=0.6)) for i in range(6)]
    m = C.compare(a, b)["metrics"]["rate_pdg_22"]
    assert m["ratio"] < 0.9 and (1 - m["ratio"]) / m["ratio_se"] > 5


def test_a_shape_change_is_flagged_by_the_bins():
    a = [C.summarise(synthetic(i)) for i in range(10)]
    b = [C.summarise(synthetic(100 + i, steep=True)) for i in range(10)]
    report = C.compare(a, b)
    assert report["family"]["bonferroni_min_p"] < 1e-6
    worst = min((s["min_p"], k) for k, s in report["spectra"].items() if s["min_p"] is not None)[1]
    assert worst.endswith(":w")


def test_needs_two_shards():
    s = [C.summarise(synthetic(0))]
    with pytest.raises(ValueError, match="two shards"):
        C.compare(s, s)


def test_compare_is_its_two_halves():
    a = [C.summarise(synthetic(i)) for i in range(4)]
    b = [C.summarise(synthetic(100 + i)) for i in range(5)]
    report = C.compare(a, b)
    spectra, family = C.compare_spectra(a, b)
    assert report == {"metrics": C.compare_metrics(a, b), "spectra": spectra, "family": family}
    s = report["spectra"]["13:w"]
    assert len(s["tested_index"]) == len(s["pvalues"]) == s["tested_bins"] > 0
    assert len(s["difference_se"]) == len(s["a"]) and s["l1_difference"] >= 0


def test_metrics_with_one_shard_have_no_errors():
    a, b = [C.summarise(synthetic(0))], [C.summarise(synthetic(1)), C.summarise(synthetic(2))]
    m = C.compare_metrics(a, b)["particles_per_shower"]
    assert m["a_se"] is None and m["ratio_se"] is None and m["b_se"] > 0 and m["ratio"] == pytest.approx(1, abs=.05)
    with pytest.raises(ValueError, match="two shards"):
        C.compare_spectra(a, b)


def _per_event(summary):
    """An experiment-style summary: normalised counts under another name, no raw counts, size in events."""
    return {"events": summary["showers"], "metrics": summary["metrics"],
            "histograms": {k: {"edges": h["edges"], "counts_per_event": h["counts_per_shower"]}
                           for k, h in summary["histograms"].items()}}


def test_other_layouts_estimate_the_counts():
    a = [C.summarise(synthetic(i)) for i in range(4)]
    b = [C.summarise(synthetic(100 + i)) for i in range(4)]
    ours, _ = C.compare_spectra(a, b)
    theirs, _ = C.compare_spectra([_per_event(s) for s in a], [_per_event(s) for s in b],
                                  normalized="counts_per_event", size="events")
    assert theirs.keys() == ours.keys()
    for key in ours:     # equal shard sizes: mean x total size is the summed count, up to rounding at the threshold
        np.testing.assert_allclose(theirs[key]["a"], ours[key]["a"], rtol=0, atol=0)
        assert abs(theirs[key]["tested_bins"] - ours[key]["tested_bins"]) <= 1
