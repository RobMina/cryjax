"""Timing records: the summaries are deterministic per key; the times are only recorded (JAX CPU backend)."""
import numpy as np
import pytest

from cryjax import timing as Ti

from test_compare import synthetic


def test_batch_summary():
    batch = synthetic(0, showers=500)
    s = Ti.batch_summary(batch, 500)
    assert s["particles"] == len(batch.particles) and s["dt_s"] == batch.live_seconds
    assert s["mean_multiplicity"] == pytest.approx(len(batch.particles) / 500)
    assert sum(s["rates"].values()) * s["dt_s"] == pytest.approx(len(batch.particles))
    assert set(s["rates"]) == {str(p) for p in Ti.RATE_PDGS}


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_device_passes(data_dir, dtype):
    jax = pytest.importorskip("jax")
    from cryjax import device as D
    tables, _ = D.device_tables(data_dir / "cosmics_0.data", dtype=dtype)
    key = jax.random.key(7981)
    a = Ti.time_device(tables, key, showers=2000, repeat=2, dtype=dtype)
    b = Ti.time_device(tables, key, showers=2000, repeat=2, dtype=dtype)
    assert len(a) == 2 and all(p["wall_s"] > 0 for p in a)
    strip = [{k: v for k, v in p.items() if k != "wall_s"} for p in a]
    assert strip == [{k: v for k, v in p.items() if k != "wall_s"} for p in b]       # same key, same draws
    assert strip[0] != strip[1]                                                        # fresh key per pass
    r = D.raw(tables, jax.random.fold_in(key, 1), 0., showers=2000, capacity=8000, dtype=dtype)
    assert Ti.raw_summary(jax.device_get(r)) == strip[1]
    assert a[0]["showers"] == 2000 and np.isfinite(a[0]["multiplicity_p99"])


def test_device_source_receipt(data_dir):
    jax = pytest.importorskip("jax")
    from cryjax import device as D, receipts as R
    with D.DeviceSource(seed=5, batch=500, table=data_dir / "cosmics_0.data") as s:
        s.next_showers(10)
        p = s.provenance()
    assert R.valid_sampling(p["sampling"], R.sampling_settings())
    assert p["device"] == str(jax.devices()[0])
    assert R.valid_device_receipt(p) == p["device"].startswith(R.GPU_DEVICES)          # default: a GPU only
    assert R.valid_device_receipt(p, devices=(p["device"][:3],))
