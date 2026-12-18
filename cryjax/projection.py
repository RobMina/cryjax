"""Projection of raw CRY showers onto a detector, with the energy cuts of a CRY generator (NumPy).

CRY returns showers in its own frame: metres, the z axis up, particles on the z = 0 plane of the subbox. A generator
that places them in a detector does, per particle,

1. the kinetic-energy cut (``min_ke_mev``) and the shower's summed total energy over the particles that pass it
   (``max_shower_mev`` is applied by the acceptance loop, :func:`cryjax.projection_device.select` on the device);
2. the frame map: detector axis ``i`` is CRY axis ``axes[i]``, in mm, shifted by ``reference_mm`` (the CRY origin in
   the detector frame); the detector's up axis is the one CRY z maps to;
3. the target test: the particle's full line (both directions) must cross the target box through one of its five
   faces other than the bottom one (edges inclusive);
4. the start point: the highest crossing of the same line with the five faces of the world box. A target box may
   reach below the world floor; a shallow line can then cross the target only below the floor and meet none of the
   world's five faces (the floor is not one). Such a particle never enters the world, so it is dropped like a target
   miss and counted; the rest of its shower is unchanged. (Mu2e's CosmicCRY aborts the job there.)

These are the rules of Geant4-based CRY generators such as Mu2e's CosmicCRY (mu2e-fastsim keeps its geometry and
uses ``axes=(1, 2, 0)``: detector x, y, z = CRY y, z, x). :mod:`cryjax.projection_device` is the JAX twin, fused with
the device sampler.
"""
from dataclasses import dataclass

import numpy as np

#: Particle masses (MeV) of the CRY species by |PDG id|, as Geant4 gives them to CRY generators.
MASS_MEV = {11: 0.510998910, 13: 105.658367, 22: 0.0, 211: 139.57018,
            321: 493.677, 2112: 939.56536, 2212: 938.27203}


@dataclass(frozen=True)
class Projection:
    """Where showers go and which particles a generator keeps (lengths mm, energies MeV, times ns).

    Any object with these attributes works where a Projection is taken (an experiment's own config class)."""
    reference_mm: tuple
    target_min_mm: tuple
    target_max_mm: tuple
    world_min_mm: tuple
    world_max_mm: tuple
    min_ke_mev: float = 50.0
    max_shower_mev: float = 1e8
    offset_ns: tuple = (0.0, 0.0)


def up_axis(axes):
    """The detector axis CRY z (up) maps to."""
    axes = tuple(int(a) for a in axes)
    if sorted(axes) != [0, 1, 2]:
        raise ValueError(f"axes must be a permutation of (0, 1, 2), not {axes}")
    return axes.index(2)


def faces(lower, upper, up):
    """The five faces a line may cross, in test order: the top (``upper[up]``), then lower and upper of the two other
    axes in cyclic order after ``up``. Ties in height keep the first."""
    a, b = (up + 1) % 3, (up + 2) % 3
    return ((up, upper[up]), (a, lower[a]), (a, upper[a]), (b, lower[b]), (b, upper[b]))


def highest_intersection(position, direction, lower, upper, up=1):
    """Five-face full-line intersections with the box [lower, upper], inclusive edges, the highest along ``up``.

    No floor face and no forward-ray cut. Returns the points (NaN where none) and the hit mask."""
    position, direction = np.asarray(position, float), np.asarray(direction, float)
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    result = np.full_like(position, np.nan)
    highest = np.full(len(position), -np.inf)
    for axis, plane in faces(lower, upper, up):
        scale = np.divide(plane - position[:, axis], direction[:, axis],
                          out=np.zeros(len(position)), where=direction[:, axis] != 0)
        point = position + scale[:, None] * direction
        point[:, axis] = plane
        other = [a for a in range(3) if a != axis]
        hit = ((direction[:, axis] != 0) & np.all(point[:, other] >= lower[other], axis=1)
               & np.all(point[:, other] <= upper[other], axis=1))
        use = hit & (point[:, up] > highest)
        result[use], highest[use] = point[use], point[use, up]
    return result, np.isfinite(highest)


def masses(pdg, table=None):
    """Mass (MeV) per particle from |pdg|; an id not in the table raises."""
    table = MASS_MEV if table is None else table
    pdg = np.asarray(pdg)
    mass, known = np.zeros(len(pdg)), np.zeros(len(pdg), bool)
    for p, m in table.items():
        keep = np.abs(pdg) == p
        mass[keep], known[keep] = m, True
    if not np.all(known):
        raise ValueError("unknown CRY particle mass")
    return mass


def project(batch, config, axes, *, outside=False):
    """Per-particle cut and map of a raw batch (:class:`cryjax.native.CryBatch` layout), before shower acceptance.

    Returns the particles whose line crosses the target and the world box, as a dict of arrays in the detector frame
    (``shower``, ``pdg``, total energy ``e``, delay ``t`` in s after the shower's clock, start point ``x``, ``px``,
    ``y``, ``py``, ``z``, ``pz``), and the summed total energy per raw shower over the particles above
    ``min_ke_mev``. A target crossing that meets no world face is dropped (module docstring, step 4); with
    ``outside=True`` their count is returned third."""
    up = up_axis(axes)
    rows = batch.particles
    rows = rows[rows["ke"] >= config.min_ke_mev]
    pdg = rows["pdg"]
    mass = masses(pdg)
    energy = rows["ke"] + mass
    shower = rows["shower"].astype(np.int64)
    sums = np.bincount(shower, weights=energy, minlength=len(batch.cumulative_seconds))
    position = np.column_stack([rows["xyz"[a]] for a in axes]) * 1000 + config.reference_mm
    direction = np.column_stack([rows["uvw"[a]] for a in axes])
    _, hit = highest_intersection(position, direction, config.target_min_mm, config.target_max_mm, up)
    position, world_hit = highest_intersection(position[hit], direction[hit], config.world_min_mm,
                                               config.world_max_mm, up)
    keep = np.flatnonzero(hit)[world_hit]          # target crossings that enter the world
    position = position[world_hit]
    momentum = np.sqrt(energy[keep] * energy[keep] - mass[keep] * mass[keep])[:, None] * direction[keep]
    out = {"shower": shower[keep], "pdg": pdg[keep], "e": energy[keep],
           "t": rows["t"][keep] - batch.cumulative_seconds[shower[keep]]}
    for j, a in enumerate("xyz"):
        out[a] = position[:, j]
        out["p" + a] = momentum[:, j]
    return (out, sums, int(np.sum(~world_hit))) if outside else (out, sums)
