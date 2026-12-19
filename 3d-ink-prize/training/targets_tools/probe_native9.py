"""Which scale lines the fine map up with the SV grid? Compare against argus-v3's native 9.362 um prediction (made on the SV itself)."""
import sys, glob, numpy as np, tifffile
sys.path.insert(0, __import__('os').path.dirname(__file__))
from build_targets import *
ents = entries()
for name in sys.argv[1:]:
    e = [x for x in ents if name in x['sv']][0]
    seg = e['sv'].split('/')[2]
    a9 = glob.glob(f"{TRAIN}/s3/{e['scroll']}/segments/{seg}/ink-detection/*argus-v3*.tif")[0]
    P = tifffile.imread(a9, maxworkers=1).astype(np.float32) / 255.0
    for mode in ('exact', 'canvas'):
        r = build(e, mode)
        H, W = r['H'], r['W']
        assert P.shape == (H, W), (P.shape, H, W)
        out = []
        for qy in (0, 1):
            for qx in (0, 1):
                sl = (slice(qy * H // 2, (qy + 1) * H // 2), slice(qx * W // 2, (qx + 1) * W // 2))
                T, Q, M = r['tgt'][sl], P[sl], r['msk'][sl]
                def corr(dy, dx):
                    t = np.roll(T, (dy, dx), (0, 1))[M]; q = Q[M]
                    return float(np.corrcoef(t, q)[0, 1])
                c = {(dy, dx): corr(dy, dx) for dy in range(-4, 5) for dx in range(-4, 5)}
                b = max(c, key=c.get)
                out.append((round(c[(0, 0)], 3), round(c[b], 3), b))
        print(name, mode, 'quadrants corr(0,0), best, shift:', out, flush=True)
