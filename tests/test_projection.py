"""Projection of raw showers onto a detector and the device acceptance loop (NumPy, and JAX on the CPU backend)."""
import numpy as np
import pytest

from cryjax.native import PARTICLE_DTYPE, CryBatch
from cryjax.projection import MASS_MEV, Projection, faces, highest_intersection, masses, project, up_axis

MU2E_AXES = (1, 2, 0)          # detector x, y, z = CRY y, z, x (y up)


def cfg(**kw):
    return Projection((0, 20, 0), (-10, -10, -10), (10, 10, 10), (-100, -15, -100), (100, 15, 100),
                      **dict(dict(max_shower_mev=1000), **kw))


def batch(ke=(100, 200), showers=(0, 1), pdg=(13, -13), clock=(1, 2)):
    out = np.zeros(len(ke), dtype=PARTICLE_DTYPE)
    out["ke"], out["shower"], out["pdg"] = ke, showers, pdg
    out["w"] = -1
    out["t"] = np.asarray(clock)[out["shower"]]
    return CryBatch(out, np.asarray(clock, float), 0)


def test_five_faces_lines_and_parallel():
    pos = np.array([[0, 20, 0], [0, -20, 0], [20, 0, 0], [20, -20, 0], [0, 0, 0]])
    direction = np.array([[0, -1, 0], [0, -1, 0], [-1, 0, 0], [0, 1, 0], [0, 0, 0]])
    hit, mask = highest_intersection(pos, direction, (-10, -10, -10), (10, 10, 10))
    assert mask.tolist() == [True, True, True, False, False]       # full lines; the floor face is not one of the five
    np.testing.assert_array_equal(hit[:3], [[0, 10, 0], [0, 10, 0], [-10, 0, 0]])


def test_up_axis_and_face_order():
    assert up_axis(MU2E_AXES) == 1 and up_axis((0, 1, 2)) == 2
    with pytest.raises(ValueError):
        up_axis((0, 0, 1))
    assert [a for a, _ in faces((0, 0, 0), (1, 1, 1), 1)] == [1, 2, 2, 0, 0]
    # z up: vertical lines from above and from below both cross the top face (full lines); a horizontal line along y
    # crosses both y faces at the same height, and the first face tested (y lower) is kept
    pos = np.array([[0, 0, 20], [0, 0, -20], [0, 20, 0]])
    direction = np.array([[0, 0, -1], [0, 0, 1], [0, -1, 0]])
    hit, mask = highest_intersection(pos, direction, (-10, -10, -10), (10, 10, 10), up=2)
    assert mask.tolist() == [True, True, True]
    np.testing.assert_array_equal(hit, [[0, 0, 10], [0, 0, 10], [0, -10, 0]])


def test_map_cuts_total_energy_and_world_projection():
    b = batch((49, 50, 100), (0, 0, 1), (13, 22, -13))
    rows, sums = project(b, cfg(), MU2E_AXES)
    assert rows["pdg"].tolist() == [22, -13]
    assert list(rows) == ["shower", "pdg", "e", "t", "x", "px", "y", "py", "z", "pz"]
    np.testing.assert_allclose(sums, [50, 205.658367])               # the 49 MeV muon is below the cut
    np.testing.assert_allclose(rows["y"], 15)                         # the world box's top face
    np.testing.assert_allclose(rows["py"], -np.sqrt(rows["e"]**2 - np.array([0, 105.658367])**2))
    np.testing.assert_array_equal(rows["t"], [0, 0])


def test_frame_map_follows_axes():
    b = batch((100,), (0,), (13,), (1,))
    p = b.particles
    p["x"], p["y"], p["z"], p["u"], p["v"], p["w"] = 0.001, 0.002, 0.0, 0.0, 0.0, -1.0
    rows, _ = project(b, cfg(), MU2E_AXES)
    assert (rows["x"][0], rows["z"][0]) == (2.0, 1.0)              # detector x, z = CRY y, x (mm), y up
    swapped, _ = project(b, cfg(), (0, 2, 1))
    assert (swapped["x"][0], swapped["z"][0]) == (1.0, 2.0)


def test_unknown_mass_raises():
    assert masses([13, -211, 22]).tolist() == [MASS_MEV[13], MASS_MEV[211], 0.0]
    with pytest.raises(ValueError, match="unknown"):
        masses([13, 999])


# A target reaching below the world floor (Mu2e's extracted preset: target floor -5000 mm, world floor -3530 mm), in
# the cfg() frame: world y >= -15, target y >= -60. Three particles of shower 0 start on the CRY plane (y = 20): one
# straight down (enters through the world's top), one from x = -300 with slope -0.2 (below the world floor at
# x = -100, it meets no world face and crosses the target's x = -10 face at y = -38), one from x = -200 with the same
# slope (enters the world's x = -100 face at y = 0, crosses the target below the world floor at y = -18). Shower 1
# has only the outside line.
BELOW = Projection((0, 20, 0), (-10, -60, -10), (10, 10, 10), (-100, -15, -100), (100, 15, 100), max_shower_mev=1000)
_SLOPE = np.array([1.0, -0.2]) / np.hypot(1.0, 0.2)       # detector (x, y) direction of the shallow lines
BELOW_LINES = [(0, 0.0, (0.0, -1.0)), (0, -0.3, _SLOPE), (0, -0.2, _SLOPE), (1, -0.3, _SLOPE)]


def _below_batch():
    """BELOW_LINES as a host CryBatch: CRY y = detector x / 1000 (m), CRY (v, w) = detector (x, y) direction."""
    part = np.zeros(len(BELOW_LINES), PARTICLE_DTYPE)
    part["shower"] = [s for s, _, _ in BELOW_LINES]
    part["pdg"], part["ke"] = 13, 100.0
    part["y"] = [y for _, y, _ in BELOW_LINES]
    part["v"], part["w"] = np.array([d for _, _, d in BELOW_LINES]).T
    clocks = np.array([1.0, 2.0])
    part["t"] = clocks[part["shower"]]
    return CryBatch(part, clocks, 0)


def test_target_below_world_floor_drops_lines_outside_the_world():
    rows, sums, outside = project(_below_batch(), BELOW, MU2E_AXES, outside=True)
    assert outside == 2                                               # one in each shower
    assert rows["shower"].tolist() == [0, 0]                          # shower 1 has nothing left
    np.testing.assert_allclose(np.column_stack([rows["x"], rows["y"]]), [[0, 15], [-100, 0]], atol=1e-9)
    np.testing.assert_allclose(sums, [3 * 205.658367, 205.658367])  # the energy sum still counts every particle
    two, _ = project(_below_batch(), BELOW, MU2E_AXES)                # default: two values, the same rows
    assert all(np.array_equal(two[k], rows[k]) for k in rows)


# device ------------------------------------------------------------------------------------------------------------

def _raw(dtype, n=4000, seed=3):
    """A raw device batch of random particles (the cryjax.device.raw keys select reads), and its host CryBatch."""
    import jax.numpy as jnp
    rng = np.random.default_rng(seed)
    showers = n // 4
    shower = np.sort(rng.integers(0, showers, n))
    pdg = rng.choice(np.array(sorted(MASS_MEV)), n) * rng.choice([-1, 1], n)
    ke = 10 ** rng.uniform(1, 5, n)
    xy = rng.uniform(-0.15, 0.15, (n, 2))
    cos = rng.uniform(0.05, 1.0, n)
    phi = rng.uniform(-np.pi, np.pi, n)
    sin = np.sqrt(1 - cos**2)
    direction = np.column_stack([sin*np.cos(phi), sin*np.sin(phi), -cos])
    clocks = np.cumsum(rng.uniform(0.5, 1.5, showers))
    delay = rng.uniform(0, 1e-6, n)
    part = np.zeros(n, PARTICLE_DTYPE)
    part["shower"], part["pdg"], part["ke"] = shower, pdg, ke
    part["x"], part["y"] = xy[:, 0], xy[:, 1]
    part["u"], part["v"], part["w"] = direction.T
    part["t"] = clocks[shower] + delay
    host = CryBatch(part, clocks, 0)
    f = getattr(jnp, dtype)
    r = {"pdg": jnp.asarray(pdg), "ke": jnp.asarray(ke, f), "shower": jnp.asarray(shower),
         "mask": jnp.ones(n, bool), "position": jnp.asarray(np.column_stack([xy, np.zeros(n)]), f),
         "direction": jnp.asarray(direction, f), "delay": jnp.asarray(part["t"] - clocks[shower], f),
         "clocks": jnp.asarray(clocks, f), "overflow": jnp.array(False), "invalid_pdf": jnp.array(False),
         "particles": jnp.array(n)}
    return r, host, showers


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_device_intersection_matches_host(dtype):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from cryjax.projection_device import intersection
    rng = np.random.default_rng(5)
    position = rng.uniform(-30, 30, (2000, 3))
    direction = rng.normal(size=(2000, 3))
    direction[:50, 0] = 0                                           # lines parallel to the x faces
    for up in (1, 2):
        ref, mask = highest_intersection(position, direction, (-10, -12, -8), (10, 12, 8), up)
        got, valid = jax.jit(intersection, static_argnames="up")(
            jnp.asarray(position, dtype), jnp.asarray(direction, dtype), jnp.asarray([-10., -12, -8], dtype),
            jnp.asarray([10., 12, 8], dtype), up=up)
        valid = np.asarray(valid)
        if dtype == "float64":                                      # (on a GPU, FMA may move the last bit)
            np.testing.assert_array_equal(valid, mask)
            np.testing.assert_allclose(np.asarray(got)[mask], ref[mask], rtol=1e-13, atol=1e-12)
        else:                                                       # float32 may flip lines that graze an edge
            assert np.mean(valid != mask) < 2e-3
            both = valid & mask
            np.testing.assert_allclose(np.asarray(got, float)[both], ref[both], atol=1e-4)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_device_select_matches_host_project(dtype):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from cryjax.projection_device import device_config, select
    config = Projection((0, 20000, 0), (-10000, -5000, -10000), (10000, 10000, 10000),
                        (-200000, -10000, -200000), (200000, 15000, 200000))
    r, host, showers = _raw(dtype)
    ref, sums = project(host, config, MU2E_AXES)
    assert len(ref["pdg"]) > 100
    cap = 4096
    out = select(r, device_config(config), jax.random.key(1), jnp.zeros((cap, 9), dtype), jnp.array(0),
                 showers=showers, selected_capacity=cap, axes=MU2E_AXES, dtype=dtype)
    assert not out["overflow"] and int(out["outside_world"]) == 0 and int(out["overenergy"]) == 0
    n = int(out["row_count"])
    assert n == len(ref["pdg"]) and int(out["pending_count"]) == 0
    rows = np.asarray(out["rows"])[:n].astype(float)
    np.testing.assert_array_equal(rows[:, 0], ref["pdg"])
    want = np.column_stack([ref[k] for k in ("e", "x", "y", "z", "px", "py", "pz", "t")])
    if dtype == "float64":
        np.testing.assert_allclose(rows[:, 1:], want, rtol=1e-12, atol=1e-9)
    else:
        np.testing.assert_allclose(rows[:, 1:], want, rtol=2e-5, atol=1e-3)
    assert int(out["events"]) == len(np.unique(ref["shower"]))
    # the config is cast inside: a config already in the device float gives the same rows bit for bit
    cast = {k: v.astype(dtype) if jnp.issubdtype(v.dtype, jnp.floating) else v
            for k, v in device_config(config).items()}
    again = select(r, cast, jax.random.key(1), jnp.zeros((cap, 9), dtype), jnp.array(0),
                   showers=showers, selected_capacity=cap, axes=MU2E_AXES, dtype=dtype)
    np.testing.assert_array_equal(np.asarray(again["rows"]), np.asarray(out["rows"]))
    np.testing.assert_array_equal(np.asarray(out["clocks"])[:int(out["events"])],
                                  np.asarray(r["clocks"])[np.unique(ref["shower"])])


def test_device_overenergy_carry_across_empty_terminal_and_batches():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from cryjax.projection_device import device_config, select
    config = cfg(offset_ns=(0, 1e-300))

    def raw(energies, shower, clocks):
        n = len(energies)
        return {"pdg": jnp.full(n, 13), "ke": jnp.array(energies, float), "shower": jnp.array(shower),
                "mask": jnp.ones(n, bool), "position": jnp.zeros((n, 3)),
                "direction": jnp.tile(jnp.array([0., 0., -1.]), (n, 1)),
                "delay": jnp.zeros(n), "clocks": jnp.array(clocks),
                "overflow": jnp.array(False), "invalid_pdf": jnp.array(False), "particles": jnp.array(n)}

    c = device_config(config)
    kw = dict(selected_capacity=8, axes=MU2E_AXES, dtype="float64")
    first = select(raw([1200.], [0], [1.]), c, jax.random.key(1), jnp.zeros((8, 9)), jnp.array(0), showers=1, **kw)
    assert first["events"] == first["row_count"] == 0 and first["pending_count"] == 1
    assert int(first["overenergy"]) == 1
    second = select(raw([100.], [1], [2., 3.]), c, jax.random.key(2), first["pending"], first["pending_count"],
                    showers=2, **kw)
    assert second["events"] == second["row_count"] == 2 and second["pending_count"] == 0
    np.testing.assert_allclose(np.asarray(second["rows"])[:2, 1], [1305.658367, 205.658367])
    np.testing.assert_array_equal(np.asarray(second["slots"])[:2], [0, 1])
    np.testing.assert_array_equal(np.asarray(second["clocks"])[:2], [2., 3.])


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_device_target_below_world_floor_matches_host(dtype):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from cryjax.projection_device import device_config, select
    host = _below_batch()
    ref, _, outside = project(host, BELOW, MU2E_AXES, outside=True)
    p, f = host.particles, getattr(jnp, dtype)
    r = {"pdg": jnp.asarray(p["pdg"]), "ke": jnp.asarray(p["ke"], f), "shower": jnp.asarray(p["shower"]),
         "mask": jnp.ones(len(p), bool), "position": jnp.asarray(np.column_stack([p["x"], p["y"], p["z"]]), f),
         "direction": jnp.asarray(np.column_stack([p["u"], p["v"], p["w"]]), f), "delay": jnp.zeros(len(p), f),
         "clocks": jnp.asarray(host.cumulative_seconds, f), "overflow": jnp.array(False),
         "invalid_pdf": jnp.array(False), "particles": jnp.array(len(p))}
    out = select(r, device_config(BELOW), jax.random.key(1), jnp.zeros((8, 9), dtype), jnp.array(0),
                 showers=2, selected_capacity=8, axes=MU2E_AXES, dtype=dtype)
    assert int(out["outside_world"]) == outside == 2 and not out["overflow"]
    assert int(out["row_count"]) == 2 and int(out["events"]) == 1 and int(out["pending_count"]) == 0
    rows = np.asarray(out["rows"])[:2].astype(float)
    want = np.column_stack([ref[k] for k in ("e", "x", "y", "z", "px", "py", "pz")])
    np.testing.assert_allclose(rows[:, 1:8], want, rtol=1e-6 if dtype == "float32" else 1e-12, atol=1e-3)
    np.testing.assert_array_equal(np.asarray(out["clocks"])[:1], [1.0])
