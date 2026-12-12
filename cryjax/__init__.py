"""cryjax: the CRY 1.7 cosmic-ray shower model on JAX devices, with the C++ reference behind a small C ABI.

    cryjax.tables   verified release tables and CRYPrimary's setup (NumPy only)
    cryjax.native   raw showers from the C++ CRY 1.7 through the shim (NumPy + ctypes)
    cryjax.device   raw showers sampled on a JAX device (CPU, GPU), same batch layout as native
    cryjax.projection         projection of raw showers onto a detector with a CRY generator's cuts (NumPy)
    cryjax.projection_device  the same on the device, with the over-energy carry and per-event time offset
    cryjax.compare  backend-vs-backend agreement on independent shards (or any two sets of shard summaries)
    cryjax.timing   generation timing of the device sampler and the C++ reference, with what each pass drew
    cryjax.receipts checks of sampling receipts and of the summed exposure of independent shards

Projection takes the experiment's boxes, reference point, cuts and frame map as inputs; its geometry and event
format stay in its own code.
"""
__version__ = "0.3.0"

from .tables import ALTITUDES, PDG, SPECIES, TABLE_SHA256  # noqa: F401
