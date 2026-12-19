"""Build continuous 9.362 um ink targets from raw fine-scan (2.2-2.4 um) ink maps.

Exact area averaging with the scale s = 9.362 / fine_um (non-integer), done with banded sparse
weight matrices so every output pixel is the area-weighted mean of the fine pixels it covers.
Reads only; writes only under data/targets/.  CPU only.
"""
import os, sys, json, glob, re, time
import numpy as np, scipy.sparse as sp, tifffile, zarr

ROOT = os.path.expanduser('~/vesuvius-3d-ink')
TRAIN = f'{ROOT}/data/train'
OUT = f'{ROOT}/data/targets'
LBL = f'{TRAIN}/reader-v2-labels/extracted/reader-v2-labels'
UM9 = 9.362


def area_matrix(n_out, n_src, s, off=0.0):
    """(n_out x n_src) sparse matrix; row i averages source interval [i*s+off, (i+1)*s+off)."""
    rows, cols, vals = [], [], []
    for i in range(n_out):
        a, b = i * s + off, (i + 1) * s + off
        k0, k1 = int(np.floor(a)), int(np.ceil(b))
        for k in range(max(k0, 0), min(k1, n_src)):
            w = min(b, k + 1) - max(a, k)
            if w > 0:
                rows.append(i); cols.append(k); vals.append(w / s)
    return sp.csr_matrix((vals, (rows, cols)), shape=(n_out, n_src), dtype=np.float32)


def resample(src_u8, H, W, sy, sx, oy=0.0, ox=0.0, strip=256):
    A = area_matrix(H, src_u8.shape[0], sy, oy)
    Bt = area_matrix(W, src_u8.shape[1], sx, ox).T.tocsr()  # (Wsrc x W)
    out = np.zeros((H, W), np.float32)
    for r0 in range(0, H, strip):
        r1 = min(H, r0 + strip)
        As = A[r0:r1]
        cols = As.indices
        if cols.size == 0:
            continue
        k0, k1 = cols.min(), cols.max() + 1
        X = src_u8[k0:k1].astype(np.float32) * (1.0 / 255.0)
        tmp = As[:, k0:k1] @ X            # (rows x Wsrc)
        out[r0:r1] = (Bt.T @ tmp.T).T     # (rows x W)
    return out


def find_label_dir(obj, seg):
    d = f'{LBL}/{obj}'
    pre = seg.split('-')[0]
    hits = [x for x in os.listdir(d) if x.split('-')[0] == pre and seg.startswith(x[:len(x)])] or \
           [x for x in os.listdir(d) if x.split('-')[0] == pre]
    assert len(hits) == 1, (obj, seg, hits)
    return f'{d}/{hits[0]}'


def load_label(ldir):
    ink = zarr.open(glob.glob(ldir + '/*_inklabels.zarr')[0], mode='r')['0']
    sup = zarr.open(glob.glob(ldir + '/*_supervision_mask.zarr')[0], mode='r')['0']
    return ink, sup


def dice(a, b, m=None):
    if m is not None:
        a, b = a & m, b & m
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else float('nan')


def fine_um_of(name):
    return float(re.search(r'-(\d+\.\d+)um-', name).group(1))


def entries():
    plan = json.load(open(f'{TRAIN}/plan.json'))
    return [e for e in plan if e['src'] == 'reader-v2-labels']


def build(e, scale_mode='canvas'):
    seg = e['sv'].split('/')[2]
    scroll = e['scroll']
    od = f'{OUT}/{scroll}/{seg}'
    tm = f"{TRAIN}/s3/{e['tm']}"
    fum = fine_um_of(os.path.basename(tm))
    sv = zarr.open(f"{TRAIN}/s3/{e['sv']}", mode='r')['0']
    _, H, W = sv.shape
    ldir = find_label_dir(e['obj'], seg)
    ink, sup = load_label(ldir)
    assert ink.shape == sv.shape == sup.shape, (ink.shape, sv.shape, sup.shape)
    t0 = time.time()
    src = tifffile.imread(tm, maxworkers=1)
    if src.ndim == 3:
        src = src[..., 0]
    s = UM9 / fum
    sy = sx = s
    if scale_mode == 'canvas':
        sy, sx = src.shape[0] / H, src.shape[1] / W
    tgt = resample(src, H, W, sy, sx)
    lab = ink[14] >= 128
    msk = sup[14] > 0
    d = dice(tgt >= 0.5, lab, msk)
    return dict(seg=seg, scroll=scroll, od=od, tm=tm, fum=fum, s=s, sy=sy, sx=sx, src_shape=list(src.shape),
                H=H, W=W, ldir=ldir, tgt=tgt, lab=lab, msk=msk, dice=d, secs=time.time() - t0)


def save(r, e):
    os.makedirs(r['od'], exist_ok=True)
    np.save(f"{r['od']}/target.npy", r['tgt'].astype(np.float16))
    np.save(f"{r['od']}/mask.npy", r['msk'].astype(np.uint8))
    tgt, lab, msk = r['tgt'], r['lab'], r['msk']
    meta = dict(
        segment=r['seg'], scroll=r['scroll'], obj=e['obj'],
        surface_volume=f"data/train/s3/{e['sv']}",
        fine_ink_map=os.path.relpath(r['tm'], ROOT), fine_um=r['fum'], target_um=UM9,
        scale_fine_px_per_target_px=[r['sy'], r['sx']], scale_rule='canvas ratio = fine_map_shape / target_shape per axis (origin-aligned, area-weighted mean); reproduces reader-v2 labels exactly when thresholded. Nominal 9.362/fine_um ratio drifts 3+ px across the canvas and is NOT used.', nominal_voxel_ratio=r['s'],
        fine_map_shape=r['src_shape'], target_shape=[r['H'], r['W']], target_dtype='float16 0..1 (fine map uint8 / 255, area-averaged)',
        reader_v2_label_dir=os.path.relpath(r['ldir'], ROOT), mask='reader-v2 supervision_mask[z=14] > 0 (1 = label valid)',
        label_layer=14,
        dice_target_ge_0p5_vs_reader_v2_label_in_mask=round(r['dice'], 4),
        flag_low_dice=bool(not (r['dice'] >= 0.8)),
        mask_px=int(msk.sum()), reader_v2_ink_px_in_mask=int((lab & msk).sum()),
        target_ink_px_ge_0p5_in_mask=int(((tgt >= 0.5) & msk).sum()),
        target_soft_ink_sum_in_mask=float(tgt[msk].sum()),
        build_seconds=round(r['secs'], 1),
    )
    json.dump(meta, open(f"{r['od']}/meta.json", 'w'), indent=1)
    return meta


def job(e):
    try:
        r = build(e); m = save(r, e)
        return dict(segment=m['segment'], scroll=m['scroll'], dice=m['dice_target_ge_0p5_vs_reader_v2_label_in_mask'], secs=m['build_seconds'], ink=m['reader_v2_ink_px_in_mask'], mask=m['mask_px'], soft=m['target_soft_ink_sum_in_mask'])
    except Exception as ex:
        return dict(segment=e['sv'].split('/')[2], error=repr(ex))


if __name__ == '__main__':
    import multiprocessing as mp
    ents = entries()
    if sys.argv[1] == 'probe':
        for name in sys.argv[2:]:
            e = [x for x in ents if name in x['sv']][0]
            for mode in ('exact', 'canvas'):
                r = build(e, mode)
                # quadrant offset check at 9 um grid: dice per quadrant for shifts -3..3
                H, W = r['H'], r['W']
                res = []
                for qy in (0, 1):
                    for qx in (0, 1):
                        sl = (slice(qy * H // 2, (qy + 1) * H // 2), slice(qx * W // 2, (qx + 1) * W // 2))
                        T, L, M = r['tgt'][sl] >= 0.5, r['lab'][sl], r['msk'][sl]
                        best = max(((dice(np.roll(T, (dy, dx), (0, 1)), L, M), dy, dx) for dy in range(-3, 4) for dx in range(-3, 4)))
                        res.append((round(dice(T, L, M), 3), round(best[0], 3), best[1], best[2]))
                print(name, mode, 'src', r['src_shape'], 'HW', H, W, 'sy %.4f sx %.4f' % (r['sy'], r['sx']), 'dice %.4f' % r['dice'], 'quadrants(d0,best,dy,dx)', res, '%.0fs' % r['secs'], flush=True)
    elif sys.argv[1] == 'all':
        with mp.Pool(4) as pool:
            res = pool.map(job, ents, chunksize=1)
        json.dump(res, open(f'{OUT}/build_results.json', 'w'), indent=1)
        for x in res: print(json.dumps(x), flush=True)
    elif sys.argv[1] == 'one':
        e = [x for x in ents if sys.argv[2] in x['sv']][0]
        r = build(e); m = save(r, e)
        print(json.dumps({k: m[k] for k in ('segment', 'dice_target_ge_0p5_vs_reader_v2_label_in_mask', 'build_seconds')}), flush=True)
