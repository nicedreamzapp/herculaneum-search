"""ink3d: crop-local 3D ink detection for Herculaneum scroll CT (Vesuvius Challenge 3D Ink Detection Prize)."""
import os

for _name in ("OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_name, "6")  # same thread count as the frozen runs; set before numpy/torch/numba load

__version__ = "1.0.0"
