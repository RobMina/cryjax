"""Shard comparison on synthetic batches (no CRY tables needed)."""
import json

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
    brief = {k: {f: v for f, v in s.items() if f not in C.DETAIL} for k, s in spectra.items()}
    assert report == {"metrics": C.compare_metrics(a, b), "spectra": brief, "family": family}
    s = spectra["13:w"]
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
    for key in ours:     # the rebuilt count is the summed count, so the same bins are tested
        np.testing.assert_allclose(theirs[key]["a"], ours[key]["a"], rtol=0, atol=0)
        assert theirs[key]["tested_bins"] == ours[key]["tested_bins"]


def test_unequal_shards_count_each_at_its_own_size():
    a = [C.summarise(synthetic(i, showers=n)) for i, n in enumerate((300, 900, 4000))]
    for key in a[0]["histograms"]:
        np.testing.assert_array_equal(C._count([_per_event(s) for s in a], key, "counts_per_event", "events"),
                                      C._count(a, key, "counts_per_shower", "showers"))


@pytest.mark.parametrize("dtype, size", [(np.float64, 77), (np.float32, 3)], ids=["float64", "float32"])
def test_a_rebuilt_count_of_exactly_min_count_is_tested(dtype, size):
    """20 particles in a shard of `size` events: normalised in `dtype`, the product falls just below 20 (before the
    rounding the bin was not tested at min_count=20); the rebuilt count is exactly 20 and the bin is tested."""
    norm = (dtype(20) / dtype(size)).item()
    assert norm * size < 20                                   # what the count was before the rounding

    def shard(v):        # normalised counts only (no raw "counts"), so _count rebuilds them
        return {"events": size, "metrics": {}, "histograms": {"k": {"edges": [0, 1], "counts_per_event": [v]}}}
    a, b = [shard(norm), shard(0.0)], [shard(0.0), shard(norm)]
    assert C._count(a, "k", "counts_per_event", "events").tolist() == [20.0]
    spectra, family = C.compare_spectra(a, b, min_count=20, normalized="counts_per_event", size="events")
    assert spectra["k"]["tested_bins"] == 1 and family["tested_bins"] == 1
    spectra, _ = C.compare_spectra(a, b, min_count=21, normalized="counts_per_event", size="events")
    assert spectra["k"]["tested_bins"] == 0                   # and 20 particles stay below 21


def test_shards_must_share_the_edges():
    a = [C.summarise(synthetic(i)) for i in range(2)]
    b = [C.summarise(synthetic(100 + i)) for i in range(2)]
    key = sorted(b[1]["histograms"])[0]
    b[1]["histograms"][key]["edges"] = [x + 1 for x in b[1]["histograms"][key]["edges"]]
    with pytest.raises(ValueError, match="bin edges"):
        C.compare_spectra(a, b)


def _compare_0_1(a, b, *, min_count=20):
    """compare() of cryjax 0.1 (commit 4b5f0df), verbatim: the report layout 0.2 keeps."""
    from scipy.stats import t as student_t
    if len(a) < 2 or len(b) < 2:
        raise ValueError("need at least two shards per arm for shard-spread errors")
    metrics = {}
    for key in sorted(set.intersection(*[set(s["metrics"]) for s in a + b])):
        x = np.array([s["metrics"][key] for s in a])
        y = np.array([s["metrics"][key] for s in b])
        ex, ey = x.std(ddof=1) / np.sqrt(len(x)), y.std(ddof=1) / np.sqrt(len(y))
        ratio = float(x.mean() / y.mean()) if y.mean() else None
        ratio_se = float(np.hypot(ex / y.mean(), x.mean() * ey / y.mean()**2)) if y.mean() else None
        metrics[key] = {"a": float(x.mean()), "b": float(y.mean()), "a_se": float(ex), "b_se": float(ey),
                        "ratio": ratio, "ratio_se": ratio_se}
    spectra, pvalues = {}, []
    for key in sorted(set.intersection(*[set(s["histograms"]) for s in a + b])):
        x = np.array([s["histograms"][key]["counts_per_shower"] for s in a])
        y = np.array([s["histograms"][key]["counts_per_shower"] for s in b])
        nx = np.sum([s["histograms"][key]["counts"] for s in a], axis=0)
        ny = np.sum([s["histograms"][key]["counts"] for s in b], axis=0)
        vx, vy = x.var(axis=0, ddof=1) / len(x), y.var(axis=0, ddof=1) / len(y)
        use = (nx >= min_count) & (ny >= min_count) & ((vx + vy) > 0)
        diff = x.mean(axis=0) - y.mean(axis=0)
        stat = np.abs(diff[use]) / np.sqrt((vx + vy)[use])
        dof = (vx + vy)[use]**2 / (vx[use]**2 / (len(x) - 1) + vy[use]**2 / (len(y) - 1))
        p = 2 * student_t.sf(stat, dof)
        pvalues.extend(p.tolist())
        spectra[key] = {"edges": a[0]["histograms"][key]["edges"], "a": x.mean(axis=0).tolist(),
                        "b": y.mean(axis=0).tolist(), "tested_bins": int(use.sum()),
                        "max_abs_t": float(stat.max()) if len(stat) else None,
                        "min_p": float(p.min()) if len(p) else None}
    family = len(pvalues)
    for s in spectra.values():
        s["bonferroni_min_p"] = min(1.0, s["min_p"] * family) if s["min_p"] is not None else None
    return {"metrics": metrics, "spectra": spectra,
            "family": {"tested_bins": family, "bonferroni_min_p": min(1.0, min(pvalues) * family) if pvalues else None,
                       "method": f"Welch t across independent shards; bins with >= {min_count} particles in both "
                                 "arms; Bonferroni over all tested bins; descriptive, no admission band"}}


@pytest.mark.parametrize("na,nb,steep", [(2, 2, False), (4, 5, False), (3, 6, True)])
def test_compare_report_is_unchanged_from_0_1(na, nb, steep):
    a = [C.summarise(synthetic(i)) for i in range(na)]
    b = [C.summarise(synthetic(100 + i, steep=steep)) for i in range(nb)]
    assert json.dumps(C.compare(a, b), sort_keys=True) == json.dumps(_compare_0_1(a, b), sort_keys=True)
