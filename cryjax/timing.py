"""Generation timing of the device sampler and of the C++ reference, with a summary of what each pass drew.

:func:`time_device` runs :func:`cryjax.device.raw` ``repeat`` times on fresh keys (``fold_in(key, i)``), waits for
the device (``block_until_ready``) and times each pass; the first pass includes compilation. :func:`time_native`
times the C++ source's setup and one ``next_showers`` call. Each pass is summarised (showers, particles,
multiplicity, live time, rate per signed species per live second), so a timing record also says what was drawn; the
agreement of the two backends is :mod:`cryjax.compare`'s job, not this module's.

    python -m cryjax.timing --showers 100000 --repeat 3 [--dtype float32] [--native] --out timing.json
"""
import argparse
import json
import time

import numpy as np

from .tables import PDG

RATE_PDGS = (*PDG, -13, -11, -211, -321)       # every species CRY emits, by signed PDG code


def raw_summary(r):
    """Summary of one host copy of a :func:`cryjax.device.raw` result drawn with ``before=0`` (the last shower clock
    is the live time); the caller checks ``overflow`` and ``invalid_pdf`` first, as :func:`time_device` does."""
    mask = np.asarray(r["mask"])
    return {"showers": len(r["clocks"]), "particles": int(r["particles"]),
            "mean_multiplicity": float(np.mean(r["multiplicity"])),
            "multiplicity_p99": float(np.quantile(r["multiplicity"], .99)),
            "max_multiplicity": int(np.max(r["multiplicity"])),
            "dt_s": float(r["clocks"][-1]),
            "rates": {str(p): float(np.sum(np.asarray(r["pdg"])[mask] == p)/float(r["clocks"][-1]))
                      for p in RATE_PDGS}}


def batch_summary(batch, showers):
    """Summary of a :class:`cryjax.native.CryBatch` of ``showers`` showers."""
    ids = batch.particles["pdg"]
    counts = np.bincount(batch.particles["shower"].astype(np.int64), minlength=showers)
    return {"particles": len(ids), "mean_multiplicity": float(np.mean(counts)),
            "max_multiplicity": int(np.max(counts)), "dt_s": batch.live_seconds,
            "rates": {str(p): float(np.sum(ids == p)/batch.live_seconds) for p in RATE_PDGS}}


def time_device(tables, key, *, showers=100000, capacity=None, repeat=3, dtype="float64"):
    """Per-pass summaries with ``wall_s`` of ``repeat`` device draws of ``showers`` showers (pool ``capacity``,
    default 4 x showers). ``dtype`` is the precision of the draws; pass the ``dtype`` the tables were built with
    (:func:`cryjax.device.device_tables`) to time one precision end to end. A pass that overflows its pool or reaches
    an undefined PDF row raises."""
    import jax
    from .device import raw
    capacity = 4*showers if capacity is None else capacity
    passes = []
    for i in range(repeat):
        start = time.perf_counter()
        r = raw(tables, jax.random.fold_in(key, i), 0., showers=showers, capacity=capacity, dtype=dtype)
        jax.block_until_ready(r)
        elapsed = time.perf_counter()-start
        if r["overflow"] or r["invalid_pdf"]:
            raise RuntimeError("invalid/overflow raw device batch")
        summary = raw_summary(jax.device_get(r))
        summary["wall_s"] = elapsed
        passes.append(summary)
    return passes


def time_native(make_source, showers=100000):
    """Setup time (``init_s``: ``make_source()`` and entering it) and the time of one ``next_showers(showers)`` call
    of a C++ source (:class:`cryjax.native.CrySource` or a subclass), with the batch summary."""
    start = time.perf_counter()
    with make_source() as source:
        init = time.perf_counter()-start
        start = time.perf_counter()
        batch = source.next_showers(showers)
        elapsed = time.perf_counter()-start
    return {"init_s": init, "wall_s": elapsed, **batch_summary(batch, showers)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--showers", type=int, default=100000, help="raw showers per pass")
    p.add_argument("--capacity", type=int, help="device particle pool (default 4 x showers)")
    p.add_argument("--repeat", type=int, default=3, help="device passes (the first includes compilation)")
    p.add_argument("--seed", type=int, default=7981)
    p.add_argument("--dtype", default="float64", choices=("float32", "float64"))
    p.add_argument("--altitude", type=int, default=0, choices=(0, 2100, 11300))
    p.add_argument("--require-gpu", action="store_true")
    p.add_argument("--native", action="store_true", help="also time the C++ reference (needs the shim)")
    p.add_argument("--library", help="CRY shim (default $CRYJAX_SHIM)")
    p.add_argument("--data", help="CRY data directory (default $CRYDATAPATH)")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    import jax
    jax.config.update("jax_enable_x64", True)
    if a.require_gpu and jax.default_backend() != "gpu":
        raise RuntimeError("GPU backend required")
    from .device import device_tables, make_key
    from .tables import table_path
    tables, meta = device_tables(table_path(a.altitude, a.data), dtype=a.dtype)
    report = {"devices": [str(d) for d in jax.devices()], "dtype": a.dtype, "tables": meta,
              "raw": time_device(tables, make_key(a.seed), showers=a.showers, capacity=a.capacity, repeat=a.repeat,
                                 dtype=a.dtype)}
    if a.native:
        from .native import CrySource
        report["raw_cpp"] = time_native(lambda: CrySource(seed=a.seed, library=a.library, data=a.data,
                                                          altitude_m=a.altitude), a.showers)
    report["timing_scope"] = ("device: one raw() program per pass after block_until_ready, first pass includes "
                              "compilation; native: setup, then one next_showers call")
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({"raw_wall_s": [r["wall_s"] for r in report["raw"]],
                      "raw_cpp_wall_s": report.get("raw_cpp", {}).get("wall_s")}, indent=1))


if __name__ == "__main__":
    main()
