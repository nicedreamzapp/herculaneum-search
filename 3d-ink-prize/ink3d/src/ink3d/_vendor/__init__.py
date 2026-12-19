"""Third-party code copied unchanged (MIT, licenses in LICENSES/) except for import paths.

dinovol_2/        ScrollPrize/villa dinovol/dinovol_2 @ f182f60b (only the backbone modules atlas-mini-h needs)
atlas_mini_h.py   ScrollPrize/villa vesuvius/.../atlas_winding/atlas_mini_h.py @ f182f60b
triton_kernels.py ScrollPrize/villa vesuvius/.../winding_models/triton_kernels.py @ f182f60b
dinovol_2 uses absolute imports (``from dinovol_2.ops import ...``), so this folder goes on sys.path.
"""
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.insert(0, _here)
