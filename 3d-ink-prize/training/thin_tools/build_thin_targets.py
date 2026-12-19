"""Thin-stroke targets (12/18 night): target_thin_shift.npy per train + held_out segment.
core = fine 2.4 um ink map >= THR (stroke core only), area-averaged to the 9.362 um target grid with the SAME canvas-ratio
rule as build_targets.py / meta.json, then moved by the same per-scroll shift as target_shift.npy (meta shift_dydx).
Values = fraction of each 9 um pixel covered by stroke core (0..1, no background floor). Writes ONLY new files:
target_thin_shift.npy + meta_thin.json next to the old targets. Never touches target*.npy / mask*.npy / meta.json."""
import os, sys, json, glob, time, numpy as np, tifffile
R = os.path.expanduser('~/vesuvius-3d-ink')
sys.path.insert(0, f'{R}/data/targets/tools')
from build_targets import resample  # same exact area-averaging (banded sparse matrices)
THR = float(os.environ.get('THR', '0.8'))

def mv(a, dy, dx):  # identical to write_shifted.py: label moved DOWN dy, RIGHT dx, zero fill
    o = np.zeros_like(a); H, W = a.shape
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    o[yd, xd] = a[ys, xs]; return o

def job(seg):
    t0 = time.time()
    d = glob.glob(f'{R}/data/targets/*/{seg}')[0]
    out = f'{d}/target_thin_shift.npy'
    assert not os.path.basename(out) in ('target.npy', 'target_shift.npy')
    m = json.load(open(f'{d}/meta.json'))
    src = tifffile.imread(f"{R}/{m['fine_ink_map']}", maxworkers=1)
    if src.ndim == 3: src = src[..., 0]
    assert list(src.shape) == m['fine_map_shape'], (seg, src.shape)
    core = np.where(src >= int(round(THR * 255)), np.uint8(255), np.uint8(0)); del src
    H, W = m['target_shape']; sy, sx = m['scale_fine_px_per_target_px']
    t = resample(core, H, W, sy, sx); del core
    dy, dx = m['shift_dydx']
    t = mv(t, dy, dx).astype(np.float16)
    np.save(out, t)
    old = np.load(f'{d}/target_shift.npy', mmap_mode='r'); mk = np.load(f'{d}/mask_shift.npy', mmap_mode='r') > 0
    info = dict(segment=seg, file='target_thin_shift.npy', core_threshold=THR, source=m['fine_ink_map'],
                rule='area mean of (fine >= THR) over each 9.362 um px, canvas ratio scale (meta.json), then shift_dydx like target_shift.npy',
                shift_dydx=[dy, dx], scale_fine_px_per_target_px=[sy, sx],
                old_ge05_px_in_mask=int(((np.asarray(old) >= 0.5) & mk).sum()), thin_ge05_px_in_mask=int(((t >= 0.5) & mk).sum()),
                old_sum_in_mask=float(np.asarray(old, np.float32)[mk].sum()), thin_sum_in_mask=float(t.astype(np.float32)[mk].sum()),
                secs=round(time.time() - t0, 1))
    json.dump(info, open(f'{d}/meta_thin.json', 'w'), indent=1)
    return info

if __name__ == '__main__':
    import multiprocessing as mp
    sp = json.load(open(f'{R}/data/targets/split.json'))
    segs = sys.argv[1:] or (sp['train'] + sp['held_out'])
    with mp.get_context('spawn').Pool(int(os.environ.get('NPROC', '6'))) as p:
        for r in p.imap_unordered(job, segs):
            print(r['segment'], 'old>=.5', r['old_ge05_px_in_mask'], 'thin>=.5', r['thin_ge05_px_in_mask'],
                  f"ratio {r['thin_ge05_px_in_mask'] / max(1, r['old_ge05_px_in_mask']):.2f}", r['secs'], 's', flush=True)
    print('ALLDONE', len(segs))
