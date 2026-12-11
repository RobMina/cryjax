"""Checks of device-sampling receipts and of the summed exposure of independent shards.

A sample built from several independently seeded sources is only as good as its receipts: every shard must have
sampled the intended table, latitude, date and subbox with the stated random stream on the stated device, no two
shards may share a seed (they would repeat showers), and the live time is the exact sum of the shards'. These helpers
check exactly that and nothing experiment-specific; an experiment wraps them with its own receipt fields (event
ranges, projection settings) and its own error messages.

    expected = sampling_settings(altitude_m=0, latitude=41.8, date="2021-06-21")
    valid_sampling(source.provenance()["sampling"], expected)         # the table metadata device_tables() returns
    valid_device_receipt(source.provenance())                          # threefry stream, GPU device, capacities
    ledger = Exposure(); ledger.add(seed, live_seconds) per shard; ledger.live_seconds   # exact (math.fsum)
"""
import math

from .tables import SUBBOX_M, TABLE_SHA256

INT32_MAX = 2**31 - 1
GPU_DEVICES = ("cuda:", "rocm:", "gpu:")   # str(jax.Device) of a GPU: "cuda:0" / "rocm:0" (recent JAX) or "gpu:0"


def is_seed(value):
    """A uint64 seed given as a Python int (bool excluded)."""
    return type(value) is int and 0 <= value <= 2**64 - 1


def is_positive_finite(value):
    """A finite positive int or float (bool excluded; an int too large for a float is not finite)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value) and value > 0
    except OverflowError:
        return False


def sampling_settings(*, altitude_m=0, latitude=41.8, date="2021-06-21", subbox_m=SUBBOX_M):
    """The sampling metadata :func:`cryjax.device.device_tables` reports for these settings (lifetime aside)."""
    if altitude_m not in TABLE_SHA256:
        raise ValueError(f"no CRY 1.7 table at {altitude_m} m")
    expected = {"table_sha256": TABLE_SHA256[altitude_m], "date": date, "latitude": latitude, "subbox_m": subbox_m}
    if altitude_m != 0:                # sea-level metadata has no altitude key (device_tables keeps its old keys)
        expected["altitude_m"] = altitude_m
    return expected


def valid_sampling(sampling, expected):
    """True when ``sampling`` is a dict carrying every ``expected`` value and a positive finite ``lifetime_s``."""
    return (isinstance(sampling, dict) and all(sampling.get(k) == v for k, v in expected.items())
            and is_positive_finite(sampling.get("lifetime_s")))


def valid_device_receipt(receipt, *, capacities=("capacity",), devices=GPU_DEVICES):
    """True when ``receipt`` names the threefry2x32 stream, a device whose name starts with one of ``devices``
    (default: a GPU) and positive int32 values for each key in ``capacities``; both are sequences of strings."""
    if isinstance(capacities, str) or isinstance(devices, str):
        raise TypeError("capacities and devices are sequences of strings, not a string")
    return (isinstance(receipt, dict) and isinstance(receipt.get("rng"), str)
            and receipt["rng"].startswith("jax threefry2x32")
            and isinstance(receipt.get("device"), str) and receipt["device"].startswith(tuple(devices))
            and all(type(receipt.get(k)) is int and 1 <= receipt[k] <= INT32_MAX for k in capacities))


class Exposure:
    """Live time of independent shards: refuses a repeated seed, sums the live times exactly (math.fsum)."""

    def __init__(self):
        self.seeds, self._live = set(), []

    def add(self, seed, live_seconds):
        """Book one shard; ValueError for an invalid or repeated seed or a live time that is not positive finite."""
        if not is_seed(seed) or not is_positive_finite(live_seconds):
            raise ValueError("invalid seed or live time")
        if seed in self.seeds:
            raise ValueError("repeated seed")
        self.seeds.add(seed)
        self._live.append(live_seconds)

    @property
    def live_seconds(self):
        return math.fsum(self._live)

    def __len__(self):
        return len(self._live)
