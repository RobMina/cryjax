"""JAX twin of :mod:`cryjax.projection` and the acceptance loop of a CRY generator, on the device.

:func:`select` takes a raw batch from :func:`cryjax.device.raw` (CRY frame) and does what a Geant4-based CRY generator
does with it (the rules of Mu2e's CosmicCRY):

- the per-particle kinetic-energy cut, the frame map and the target and world box tests of :mod:`cryjax.projection`
  (a target crossing that meets no world face is dropped and counted, as there);
- the over-energy loop: a raw shower whose summed total energy (particles above the cut) reaches ``max_shower_mev``
  is not an event of its own; the particles it selected are carried to the next shower below the limit, across
  batches (``pending``);
- one event per shower that ends such a run with at least one selected particle; every row of the event gets the same
  time offset, uniform in ``offset_ns``.

Shapes are fixed (``selected_capacity`` rows); an overflow is reported. Every floating array follows ``dtype`` (no
dtype comes from JAX defaults); 64-bit JAX is required, as for :mod:`cryjax.device`.
"""
from functools import partial

import jax
import jax.numpy as jnp
from jax import lax
import numpy as np

from .device import uniform
from .projection import MASS_MEV, faces, up_axis

#: Columns of a selected row: pdg, total energy, start point (3), momentum (3), time (the shower delay, s; plus the
#: event's time offset in ns once the event is complete), as Mu2e's CosmicCRY fills them.
ROW = ("pdg", "e", "x", "y", "z", "px", "py", "pz", "t")


def intersection(position, direction, lower, upper, up=1):
    """Five full-line faces (:func:`cryjax.projection.highest_intersection`); the fixed face loop unrolls in tracing.

    Returns the highest crossing along ``up`` (zeros where none) and the hit mask."""
    result = jnp.zeros_like(position)
    highest = jnp.full(position.shape[0], -jnp.inf, position.dtype)
    for axis, plane in faces(lower, upper, up):
        scale = (plane-position[:, axis])/jnp.where(direction[:, axis] != 0, direction[:, axis], 1)
        point = (position + scale[:, None]*direction).at[:, axis].set(plane)
        other = np.array([i for i in range(3) if i != axis])
        hit = ((direction[:, axis] != 0) & jnp.all(point[:, other] >= lower[other], axis=1)
               & jnp.all(point[:, other] <= upper[other], axis=1) & (point[:, up] > highest))
        result = jnp.where(hit[:, None], point, result)
        highest = jnp.where(hit, point[:, up], highest)
    return result, jnp.isfinite(highest)


def device_config(config, masses=None):
    """The device arrays :func:`select` reads, from a :class:`cryjax.projection.Projection` (or any object with its
    attributes) and a mass table (default :data:`cryjax.projection.MASS_MEV`)."""
    masses = MASS_MEV if masses is None else masses
    pdgs = np.array(sorted(masses))
    return {"reference": jnp.asarray(config.reference_mm), "target_lo": jnp.asarray(config.target_min_mm),
            "target_hi": jnp.asarray(config.target_max_mm), "world_lo": jnp.asarray(config.world_min_mm),
            "world_hi": jnp.asarray(config.world_max_mm), "min_ke": jnp.asarray(config.min_ke_mev),
            "max_shower": jnp.asarray(config.max_shower_mev), "offset_lo": jnp.asarray(config.offset_ns[0]),
            "offset_hi": jnp.asarray(config.offset_ns[1]), "mass_pdg": jnp.asarray(pdgs),
            "mass": jnp.asarray([masses[p] for p in pdgs])}


@partial(jax.jit, static_argnames=("showers", "selected_capacity", "axes", "dtype"))
def select(r, cfg, key, pending, pending_count, *, showers, selected_capacity, axes, dtype):
    """Selection and grouping of a device raw batch into events (module docstring).

    r: the raw batch (:func:`cryjax.device.raw` keys) with ``r["delay"]`` the delay column (s) the rows carry and
    ``r["clocks"]`` returned as given. cfg: :func:`device_config`. key: the batch key (the time offsets draw tag 15 of
    it). pending, pending_count: rows carried from the previous batch (``selected_capacity`` x 9, :data:`ROW`).
    axes: detector axis i is CRY axis axes[i] (a tuple: static). dtype: the device float ("float32" or "float64"):
    the config is cast to it and every floating array select creates is in it, so a float32 call computes in
    float32 throughout (shower energy sums included).

    Returns the complete rows (``rows``, ``row_count``) with their event slot in this batch (``slots``), the clocks of
    the batch's events (``clocks``, ``events``), the rows still pending, the flags ``overflow`` and ``invalid_pdf``,
    and the counts ``outside_world`` (particles above the cut whose line crosses the target but meets no world face:
    dropped, the rest of their shower unchanged), ``overenergy`` (raw showers at or above the limit) and ``carried``
    (selected particles moved to a later shower)."""
    up = up_axis(axes)
    cfg = {k: v.astype(dtype) if jnp.issubdtype(v.dtype, jnp.floating) else v for k, v in cfg.items()}
    mass_index = jnp.searchsorted(cfg["mass_pdg"], jnp.abs(r["pdg"]))
    mass = cfg["mass"][mass_index]
    energy = r["ke"]+mass
    above = r["mask"] & (r["ke"] >= cfg["min_ke"])
    sums = jnp.zeros(showers, dtype).at[r["shower"]].add(jnp.where(above, energy, 0))
    position = r["position"][:, jnp.array(axes)]*1000+cfg["reference"]
    direction = r["direction"][:, jnp.array(axes)]
    _, hit = intersection(position, direction, cfg["target_lo"], cfg["target_hi"], up)
    position, world_hit = intersection(position, direction, cfg["world_lo"], cfg["world_hi"], up)
    keep = above & hit & world_hit       # a target crossing that meets no world face never enters the world
    selected = jnp.sum(keep)
    indices = jnp.nonzero(keep, size=selected_capacity, fill_value=0)[0]
    rows = jnp.concatenate([r["pdg"][:, None], energy[:, None], position,
                            jnp.sqrt(jnp.maximum(energy**2-mass**2, 0))[:, None]*direction,
                            r["delay"][:, None]], axis=1)[indices]
    low = sums < cfg["max_shower"]
    terminal = lax.associative_scan(jnp.minimum, jnp.where(low, jnp.arange(showers), showers), reverse=True)
    targets = terminal[r["shower"][indices]]
    rows = jnp.concatenate([pending, rows])
    targets = jnp.concatenate([jnp.full(selected_capacity, terminal[0]), targets])
    valid = jnp.concatenate([jnp.arange(selected_capacity) < pending_count,
                             jnp.arange(selected_capacity) < selected])
    complete = valid & (targets < showers)
    counts = jnp.zeros(showers+1, jnp.int32).at[targets].add(complete.astype(jnp.int32))
    event = counts[:-1] > 0
    ranks = jnp.cumsum(event)-1
    slot = ranks[jnp.minimum(targets, showers-1)]
    offsets = (cfg["offset_lo"] + uniform(key, 15, (showers,), dtype)*(cfg["offset_hi"]-cfg["offset_lo"])
               ).astype(jnp.float32)
    timed = rows.at[:, -1].add(offsets[jnp.minimum(targets, showers-1)].astype(dtype))
    output_index = jnp.nonzero(complete, size=selected_capacity, fill_value=0)[0]
    pending_mask = valid & (targets == showers)
    pending_index = jnp.nonzero(pending_mask, size=selected_capacity, fill_value=0)[0]
    clock_index = jnp.nonzero(event, size=selected_capacity, fill_value=0)[0]
    output_count, n_pending = jnp.sum(complete), jnp.sum(pending_mask)
    n_events = jnp.sum(event)
    overflow = (r["overflow"] | (selected > selected_capacity) | (output_count > selected_capacity)
                | (n_pending > selected_capacity))
    return {"rows": timed[output_index], "slots": slot[output_index], "row_count": output_count,
            "clocks": r["clocks"][clock_index], "events": n_events, "before_next": r["clocks"][-1],
            "pending": rows[pending_index], "pending_count": n_pending, "particles": r["particles"],
            "overflow": overflow, "invalid_pdf": r["invalid_pdf"],
            "outside_world": jnp.sum(above & hit & ~world_hit), "overenergy": jnp.sum(~low),
            "carried": jnp.sum(keep & (terminal[r["shower"]] != r["shower"]))}
