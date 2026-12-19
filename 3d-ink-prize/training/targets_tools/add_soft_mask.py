"""reader-v2's supervision mask drops every pixel whose fine-map mean is in (64/255, 0.5): exactly the
ambiguous edge band where a continuous target carries information. mask_soft.npy = reader-v2 mask plus
those band pixels, keeping only band components that touch the supervised area (so regions reader-v2
excluded for other reasons stay out)."""
import glob, json, os, numpy as np
from scipy import ndimage as ndi
from multiprocessing import Pool
LO = 64 / 255
def one(d):
    t = np.load(d + 'target.npy').astype(np.float32); m = np.load(d + 'mask.npy') > 0
    band = (t > LO + 1e-3) & (t < 0.5)
    lab, n = ndi.label(band)
    touch = np.unique(lab[ndi.binary_dilation(m, iterations=1) & band])
    keep = np.isin(lab, touch[touch > 0])
    ms = m | keep
    np.save(d + 'mask_soft.npy', ms.astype(np.uint8))
    meta = json.load(open(d + 'meta.json'))
    meta['mask_soft'] = 'mask.npy plus reader-v2 unsupervised band pixels (64/255 < target < 0.5) connected to the supervised area'
    meta['mask_soft_px'] = int(ms.sum()); meta['band_px_added'] = int((ms & ~m).sum())
    meta['in_mask_max_below_0p5'] = round(float(t[m & (t < 0.5)].max()), 4)
    json.dump(meta, open(d + 'meta.json', 'w'), indent=1)
    return d.split('/')[-2], int(m.sum()), int((ms & ~m).sum())
if __name__ == '__main__':
    ds = sorted(glob.glob(os.path.expanduser('~/vesuvius-3d-ink/data/targets/PHerc*/*/')))
    with Pool(4) as p:
        r = p.map(one, ds)
    tot_m = sum(x[1] for x in r); tot_b = sum(x[2] for x in r)
    print(len(r), 'segments; band px added / mask px = %.3f' % (tot_b / tot_m))
