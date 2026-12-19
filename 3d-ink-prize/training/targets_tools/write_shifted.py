"""Write shifted copies (target_shift.npy, mask_soft_shift.npy, mask_shift.npy) for train + held_out segments.
Shift per scroll = median argus-v3 best shift from data/sharp/shift/*_target.json (Task A, 12/17). Originals untouched.
Convention: new = label moved DOWN dy, RIGHT dx (zero fill at the edge, mask 0 there)."""
import json, os, glob, numpy as np
R = os.path.expanduser('~/vesuvius-3d-ink/data/targets')
SH = {'PHerc0139': (-3, -6), 'PHerc0814': (-6, -5), 'PHerc0500P2': (-1, -4)}
sp = json.load(open(f'{R}/split.json'))
def mv(a, dy, dx):
    o = np.zeros_like(a); H, W = a.shape
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    o[yd, xd] = a[ys, xs]; return o
for seg in sp['train'] + sp['held_out']:
    d = glob.glob(f'{R}/*/{seg}')[0]; sc = d.split('/')[-2]; dy, dx = SH[sc]
    for n in ('target', 'mask_soft', 'mask'):
        np.save(f'{d}/{n}_shift.npy', mv(np.load(f'{d}/{n}.npy'), dy, dx))
    m = json.load(open(f'{d}/meta.json')); m['shift_dydx'] = [dy, dx]; m['shift_note'] = 'target_shift/mask_soft_shift/mask_shift = originals moved down dy, right dx (Task A, argus-v3 vs volume, per-scroll median); see data/targets/SHIFT_NOTE.md'
    json.dump(m, open(f'{d}/meta.json', 'w'), indent=1)
    print(seg, sc, dy, dx, flush=True)
