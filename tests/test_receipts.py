"""Receipt and exposure checks (no CRY tables needed)."""
import math

import pytest

from cryjax import receipts as R
from cryjax.tables import SEA_LEVEL_SHA256


def test_predicates():
    assert R.is_seed(0) and R.is_seed(2**64 - 1)
    assert not any(R.is_seed(v) for v in (-1, 2**64, True, 1.0, "1"))
    assert R.is_positive_finite(1) and R.is_positive_finite(1e-30)
    assert not any(R.is_positive_finite(v) for v in (0, -1.0, math.inf, math.nan, True, "1", 10**400))


def test_sampling_settings_match_the_table_metadata():
    sea = R.sampling_settings()
    assert sea == {"table_sha256": SEA_LEVEL_SHA256, "date": "2021-06-21", "latitude": 41.8, "subbox_m": 300.0}
    assert R.sampling_settings(altitude_m=2100)["altitude_m"] == 2100
    with pytest.raises(ValueError):
        R.sampling_settings(altitude_m=5)
    good = dict(sea, lifetime_s=5e-8)
    assert R.valid_sampling(good, sea)
    for change in ({"latitude": 41.9}, {"date": "2021-06-22"}, {"subbox_m": 100.0}, {"lifetime_s": 0},
                   {"table_sha256": "0" * 64}):
        assert not R.valid_sampling(dict(good, **change), sea)
    assert not R.valid_sampling(None, sea)


def test_device_receipt():
    r = {"rng": "jax threefry2x32; streams", "device": "cuda:0", "capacity": 4}
    assert R.valid_device_receipt(r)
    assert R.valid_device_receipt(dict(r, device="gpu:1"))
    assert R.valid_device_receipt(dict(r, device="rocm:0"))
    with pytest.raises(TypeError):
        R.valid_device_receipt(r, devices="cuda:1")         # a string would match by its characters
    with pytest.raises(TypeError):
        R.valid_device_receipt(r, capacities="capacity")
    assert not R.valid_device_receipt(dict(r, device="TFRT_CPU_0"))
    assert R.valid_device_receipt(dict(r, device="TFRT_CPU_0"), devices=("TFRT_CPU",))
    assert not R.valid_device_receipt(dict(r, rng="mt19937"))
    assert not R.valid_device_receipt(dict(r, capacity=2**31))
    assert not R.valid_device_receipt(r, capacities=("capacity", "selected"))
    assert R.valid_device_receipt(dict(r, selected=1), capacities=("capacity", "selected"))


def test_exposure_refuses_repeats_and_sums_exactly():
    ledger = R.Exposure()
    for seed, live in ((1, 0.1), (2, 0.2), (3, 0.3)):
        ledger.add(seed, live)
    assert ledger.live_seconds == math.fsum((0.1, 0.2, 0.3)) and len(ledger) == 3
    with pytest.raises(ValueError, match="repeated"):
        ledger.add(2, 1.0)
    with pytest.raises(ValueError, match="invalid"):
        ledger.add(4, 0.0)
