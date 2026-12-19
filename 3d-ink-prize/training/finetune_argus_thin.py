import shutil
"""THIN-TARGET COPY (12/18 night) of finetune_argus.py. Only differences: --thin trains on target_thin_shift.npy
(stroke core fine>=0.8, area-averaged, shifted; built by train_thin/tools/build_thin_targets.py) with floor --thin-floor
(default 0: the core map has no background level), default --out train_thin, verify_z_bounds check on every volume read.
Index, sampling, validation (AUC vs target_shift.npy >= 0.5) and loss weights are unchanged so the AUC compares 1:1.

Fine-tune argus-v3 (MIT) on native 9.362 um surface volumes -> continuous fine-scan ink targets.

Data  : data/targets/split.json 'train' segments only (all in data/train/TRAIN_MANIFEST.md, verify_z_bounds OK).
        NEVER held_out / human_eval for training, never any PHerc0841 data.
Input : 17 layers (6..22 of 28, centred on label layer 14, +-2 z jitter in training), robust-MAD normalised (recto's
        robust_mad_normalize_slab, the same as our inference), zoomed ZOOM=1.18 in-plane (Phase 0 winner), CROP px.
Target: (target - 0.13) / 0.87 clipped 0..1 (target_shift.npy when --shifted and present), loss on mask_soft only.
Loss  : BCE + soft Dice + soft clDice (soft-skeleton) so strokes join.
Val   : every epoch on the held_out split (fixed crops): AUC (raw target >= 0.5 vs prob inside mask.npy) + soft Dice;
        PNGs of 2 fixed held-out crops + the 4 human_eval sheets under train/val/. Best checkpoint by held-out AUC.
Resume: train/ckpt/last.pt (model, opt, sched, step, total_steps, best). Touches train/DONE at the end.
Budget: --deadline ISO time; total steps chosen from the measured step time of the first steps, then frozen.
"""
import os, sys, json, time, math, glob, argparse, random, datetime as dt
import numpy as np

ROOT = os.path.expanduser('~/vesuvius-3d-ink')
sys.path.insert(0, f'{ROOT}/repos/vesuvius-3d-recto-stos/src')
sys.path.insert(0, ROOT)
from verify_z_bounds import check as zcheck  # reserved-region guard (raises on any GP scan)
import torch
import torch.nn.functional as F
import zarr

TGT, SEGS = f'{ROOT}/data/targets', f'{ROOT}/data/train/s3'
HUM = f'{ROOT}/data/train/ink_9um/labels/native9-scrollprizeorg-21slices'
SHARP = f'{ROOT}/data/sharp'
HUMAN_SHEETS = ['w035', 'w039', 'w040', 'w041']  # eval only, never trained on
FLOOR = 0.13

p = argparse.ArgumentParser()
p.add_argument('--device', default='mps')
p.add_argument('--out', default=f'{ROOT}/train_thin')
p.add_argument('--crop', type=int, default=384)
p.add_argument('--zoom', type=float, default=1.18)
p.add_argument('--batch', type=int, default=8)
p.add_argument('--workers', type=int, default=4)
p.add_argument('--lr', type=float, default=5e-5)
p.add_argument('--steps-per-epoch', type=int, default=1000)
p.add_argument('--max-steps', type=int, default=40000)
p.add_argument('--steps', type=int, default=0, help='fixed total steps (overrides deadline budget)')
p.add_argument('--deadline', default='', help='ISO local time training must end by, e.g. 2026-12-18T06:45')
p.add_argument('--measure-steps', type=int, default=30)
p.add_argument('--val-crops', type=int, default=64)
p.add_argument('--render-size', type=int, default=768)
p.add_argument('--shifted', action='store_true', help='use target_shift.npy where present')
p.add_argument('--thin', action='store_true', help='TRAIN on target_thin_shift.npy (val stays on target_shift.npy)')
p.add_argument('--thin-floor', type=float, default=0.0)
p.add_argument('--w-bce', type=float, default=1.0)
p.add_argument('--w-dice', type=float, default=0.5)
p.add_argument('--w-cl', type=float, default=0.5)
p.add_argument('--cl-iters', type=int, default=10)
p.add_argument('--smoke', action='store_true', help='tiny CPU run: 2 steps, 2 val crops, small renders, out=train/smoke')
p.add_argument('--threads', type=int, default=4)
p.add_argument('--warmup', type=int, default=200)
p.add_argument('--eval-only', action='store_true')
p.add_argument('--freeze-up', action='store_true', help='freeze the decoder ConvTranspose2d (checkerboard source)')
p.add_argument('--freeze-decoder', action='store_true', help='train encoder + depth stem only')
p.add_argument('--opt', default='adamw', choices=['adamw', 'sgd'])
p.add_argument('--wd', type=float, default=1e-4)
p.add_argument('--stop-below', type=int, default=0, help='auto-stop after N validations in a row below baseline AUC')
A = p.parse_args()
if A.smoke:
    A.out = f'{ROOT}/train/smoke'; A.steps = A.steps or 2; A.val_crops = 2; A.render_size = 160; A.steps_per_epoch = A.steps
torch.set_num_threads(A.threads)
OUT = A.out
os.makedirs(f'{OUT}/ckpt', exist_ok=True); os.makedirs(f'{OUT}/val', exist_ok=True)
LOG = open(f'{OUT}/train.log', 'a', buffering=1)


def log(*a):
    s = time.strftime('%m-%d %H:%M:%S ') + ' '.join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + '\n')


SPLIT = json.load(open(f'{TGT}/split.json'))
FORBID = set(SPLIT['held_out']) | set(SPLIT['human_eval'])
TRAIN_SEGS = [s for s in SPLIT['train'] if s not in FORBID]
assert not (set(TRAIN_SEGS) & FORBID)
_manifest = open(f'{ROOT}/data/train/TRAIN_MANIFEST.md').read()
for s in TRAIN_SEGS + SPLIT['held_out']:
    assert s in _manifest, f'{s} not in TRAIN_MANIFEST.md'
assert not any('0841' in s for s in TRAIN_SEGS)


def scroll_of(seg):
    return [d.split('/')[-3] for d in glob.glob(f'{SEGS}/*/segments/{seg}')][0]


def vol_path(seg):
    zcheck(scroll_of(seg), 4, 25)  # layers 4..24 read; training scrolls are not GP scans
    return glob.glob(f'{SEGS}/{scroll_of(seg)}/segments/{seg}/surface-volumes/9.362um*.zarr')[0]


NATIVE = int(round(A.crop / A.zoom))           # native px read per crop (325 for 384 @ 1.18)
NATIVE += NATIVE % 2


def tgt_file(scroll, seg, name='target'):
    d = f'{TGT}/{scroll}/{seg}'
    if A.shifted and os.path.exists(f'{d}/{name}_shift.npy'):
        return f'{d}/{name}_shift.npy'
    return f'{d}/{name}.npy'


def build_index(segs, name):
    """valid crop corners (native px) per segment: 16-px grid blocks with mask_soft coverage >= 0.5 over the crop."""
    cache = f'{OUT}/index_{name}_{NATIVE}{"_shift" if A.shifted else ""}.json'
    if os.path.exists(cache):
        return _np_index(json.load(open(cache)))
    idx = {}
    for seg in segs:
        sc = scroll_of(seg)
        m = np.load(tgt_file(sc, seg, 'mask_soft'), mmap_mode='r')
        t = np.load(tgt_file(sc, seg), mmap_mode='r')
        g = 32
        ms = np.asarray(m[::g, ::g]) > 0
        ts = np.asarray(t[::g, ::g], np.float32) >= 0.5
        k = NATIVE // g
        from scipy.ndimage import uniform_filter
        cov = uniform_filter(ms.astype(np.float32), k, mode='constant')
        ink = uniform_filter((ts & ms).astype(np.float32), k, mode='constant')
        H, W = m.shape
        ys, xs = np.where(cov >= 0.5)
        cy, cx = ys * g - NATIVE // 2, xs * g - NATIVE // 2
        ok = (cy >= 0) & (cx >= 0) & (cy + NATIVE <= H) & (cx + NATIVE <= W)
        idx[seg] = {'scroll': sc, 'yx': np.stack([cy[ok], cx[ok]], 1).tolist(), 'ink': ink[ys[ok], xs[ok]].round(3).tolist(), 'HW': [H, W]}
        log(f'index {name} {seg}: {int(ok.sum())} crop corners')
    json.dump(idx, open(cache, 'w'))
    return _np_index(idx)


def _np_index(idx):
    for v in idx.values():
        v['yx'] = np.asarray(v['yx'], np.int32).reshape(-1, 2); v['ink'] = np.asarray(v['ink'], np.float32)
    return idx


def robust_mad(slab):
    from recto_stos.crop_recto_bridge import robust_mad_normalize_slab
    return robust_mad_normalize_slab(slab)


def zoom2d(x, size, mode='bilinear'):  # x (C, h, w) float32 np -> (C, size, size)
    t = torch.from_numpy(np.ascontiguousarray(x))[None]
    if mode == 'nearest':
        return F.interpolate(t, size=(size, size), mode='nearest')[0].numpy()
    return F.interpolate(t, size=(size, size), mode=mode, align_corners=False)[0].numpy()


class Crops(torch.utils.data.Dataset):
    """random training crops; scroll-balanced, half of the draws from inkier corners."""
    def __init__(self, idx, n, seed=0):
        self.idx, self.n, self.seed = idx, n, seed
        self.by_scroll = {}
        for s, v in idx.items():
            if len(v['yx']):
                self.by_scroll.setdefault(v['scroll'], []).append(s)
        self._z = {}

    def __len__(self):
        return self.n

    def vol(self, seg):
        if seg not in self._z:
            tfile = (f"{TGT}/{self.idx[seg]['scroll']}/{seg}/target_thin_shift.npy" if A.thin else tgt_file(self.idx[seg]['scroll'], seg))
            self._z[seg] = (zarr.open(vol_path(seg), mode='r')['0'],
                            np.load(tfile, mmap_mode='r'),
                            np.load(tgt_file(self.idx[seg]['scroll'], seg, 'mask_soft'), mmap_mode='r'))
        return self._z[seg]

    def __getitem__(self, i):
        rng = random.Random(self.seed * 1000003 + i)
        sc = rng.choice(sorted(self.by_scroll))
        seg = rng.choice(self.by_scroll[sc])
        v = self.idx[seg]
        if rng.random() < 0.5:
            ink = v['ink']; cand = np.where(ink >= 0.05)[0]
            j = int(rng.choice(cand)) if len(cand) else rng.randrange(len(v['yx']))
        else:
            j = rng.randrange(len(v['yx']))
        y, x = (int(q) for q in v['yx'][j])
        y += rng.randint(-8, 8); x += rng.randint(-8, 8)
        H, W = v['HW']; y = min(max(0, y), H - NATIVE); x = min(max(0, x), W - NATIVE)
        vol, t, m = self.vol(seg)
        dz = rng.randint(-2, 2)
        slab = np.asarray(vol[6 + dz:23 + dz, y:y + NATIVE, x:x + NATIVE]).astype(np.float32)
        fl = A.thin_floor if A.thin else FLOOR
        tg = np.clip((np.asarray(t[y:y + NATIVE, x:x + NATIVE], np.float32) - fl) / (1 - fl), 0, 1)
        mk = (np.asarray(m[y:y + NATIVE, x:x + NATIVE]) > 0).astype(np.float32)
        img = zoom2d(robust_mad(slab), A.crop)
        tg = zoom2d(tg[None], A.crop)[0]; mk = zoom2d(mk[None], A.crop, 'nearest')[0]
        k = rng.randrange(4)
        img, tg, mk = np.rot90(img, k, (1, 2)), np.rot90(tg, k), np.rot90(mk, k)
        if rng.random() < 0.5: img, tg, mk = img[:, :, ::-1], tg[:, ::-1], mk[:, ::-1]
        if rng.random() < 0.5: img, tg, mk = img[:, ::-1], tg[::-1], mk[::-1]
        img = img * rng.uniform(0.9, 1.1) + rng.uniform(-0.1, 0.1)
        if rng.random() < 0.3:
            img = img + np.random.default_rng(rng.randrange(1 << 30)).normal(0, 0.05, img.shape).astype(np.float32)
        return (torch.from_numpy(np.ascontiguousarray(img, np.float32))[None],
                torch.from_numpy(np.ascontiguousarray(tg, np.float32))[None],
                torch.from_numpy(np.ascontiguousarray(mk, np.float32))[None])


# ---------------- losses ----------------
def soft_erode(x):
    return torch.minimum(-F.max_pool2d(-x, (3, 1), 1, (1, 0)), -F.max_pool2d(-x, (1, 3), 1, (0, 1)))


def soft_dilate(x):
    return F.max_pool2d(x, 3, 1, 1)


def soft_skel(x, iters):
    x1 = soft_dilate(soft_erode(x)); skel = F.relu(x - x1)
    for _ in range(iters):
        x = soft_erode(x); x1 = soft_dilate(soft_erode(x)); d = F.relu(x - x1)
        skel = skel + F.relu(d - skel * d)
    return skel


def losses(logit, tg, mk):
    pr = torch.sigmoid(logit)
    bce = (F.binary_cross_entropy_with_logits(logit, tg, reduction='none') * mk).sum() / mk.sum().clamp_min(1)
    inter = (pr * tg * mk).sum((1, 2, 3)); den = ((pr + tg) * mk).sum((1, 2, 3))
    dice = (1 - (2 * inter + 1) / (den + 1)).mean()
    pm, tm = pr * mk, tg * mk
    sp, st = soft_skel(pm, A.cl_iters), soft_skel(tm, A.cl_iters)
    tprec = ((sp * tm).sum((1, 2, 3)) + 1) / (sp.sum((1, 2, 3)) + 1)
    tsens = ((st * pm).sum((1, 2, 3)) + 1) / (st.sum((1, 2, 3)) + 1)
    cl = (1 - 2 * tprec * tsens / (tprec + tsens)).mean()
    return A.w_bce * bce + A.w_dice * dice + A.w_cl * cl, {'bce': float(bce), 'dice': float(dice), 'cl': float(cl)}


def auc(score, lab):
    o = np.argsort(score, kind='mergesort'); r = np.empty(len(score)); r[o] = np.arange(1, len(score) + 1)
    # ties: average ranks
    s_sorted = score[o]; _, first, cnt = np.unique(s_sorted, return_index=True, return_counts=True)
    for f, c in zip(first, cnt):
        if c > 1: r[o[f:f + c]] = f + (c + 1) / 2
    npos = lab.sum(); nneg = len(lab) - npos
    return float((r[lab].sum() - npos * (npos + 1) / 2) / max(1, npos * nneg))


# ---------------- inference helpers ----------------
@torch.no_grad()
def predict_native(model, vol, y0, x0, h, w, dev):
    """prob map (h, w) at native px for a region; zoom A.zoom, tiles A.crop stride A.crop/2, area-shrink back."""
    pad = 32
    Y0, X0 = max(0, y0 - pad), max(0, x0 - pad)
    Y1, X1 = min(vol.shape[1], y0 + h + pad), min(vol.shape[2], x0 + w + pad)
    slab = robust_mad(np.asarray(vol[6:23, Y0:Y1, X0:X1]).astype(np.float32))
    hh, ww = Y1 - Y0, X1 - X0
    H2, W2 = max(A.crop, int(round(hh * A.zoom))), max(A.crop, int(round(ww * A.zoom)))
    big = F.interpolate(torch.from_numpy(slab)[None], size=(H2, W2), mode='bilinear', align_corners=False)[0]
    acc = torch.zeros(H2, W2); n = torch.zeros(H2, W2); T, S = A.crop, A.crop // 2
    ys = list(range(0, H2 - T + 1, S)); xs = list(range(0, W2 - T + 1, S))
    if ys[-1] != H2 - T: ys.append(H2 - T)
    if xs[-1] != W2 - T: xs.append(W2 - T)
    win = torch.from_numpy(np.outer(np.hanning(T + 2)[1:-1], np.hanning(T + 2)[1:-1]).astype(np.float32))
    for y in ys:
        for x in xs:
            o = torch.sigmoid(model(big[None, None, :, y:y + T, x:x + T].to(dev)))[0, 0].float().cpu()
            acc[y:y + T, x:x + T] += o * win; n[y:y + T, x:x + T] += win
    pr = (acc / n.clamp_min(1e-6))[None, None]
    pr = F.interpolate(pr, size=(hh, ww), mode='area')[0, 0].numpy()
    return pr[y0 - Y0:y0 - Y0 + h, x0 - X0:x0 - X0 + w]


def to_u8(a, lo=None, hi=None):
    a = np.asarray(a, np.float32)
    lo = np.percentile(a, 1) if lo is None else lo; hi = np.percentile(a, 99.5) if hi is None else hi
    return (np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def save_panel(path, tiles, title):
    from PIL import Image, ImageDraw
    h, w = tiles[0].shape
    im = Image.new('L', (w * len(tiles) + 4 * (len(tiles) - 1), h + 18), 0)
    for i, t in enumerate(tiles):
        im.paste(Image.fromarray(t), (i * (w + 4), 18))
    ImageDraw.Draw(im).text((4, 2), title, fill=255)
    im.save(path)


def fixed_val(idx_val, n, seed=123):
    """deterministic held-out crops (native corners), spread over segments, half inky."""
    rng = random.Random(seed); out = []
    segs = sorted(s for s in idx_val if len(idx_val[s]['yx']))
    for i in range(n):
        s = segs[i % len(segs)]; v = idx_val[s]; ink = np.asarray(v['ink'])
        cand = np.where(ink >= 0.08)[0] if i % 2 == 0 and (ink >= 0.08).any() else np.arange(len(ink))
        out.append((s, *(int(q) for q in v['yx'][int(rng.choice(cand))])))
    return out


def render_targets(idx_val):
    """2 fixed held-out windows (inkiest 0139 + inkiest 0814 held-out) and the 4 human sheets (report crop_yx)."""
    R = A.render_size; outs = []
    for want in ('PHerc0139', 'PHerc0814'):
        best = None
        for s, v in sorted(idx_val.items()):
            if v['scroll'] != want or not len(v['yx']): continue
            j = int(np.argmax(v['ink'])); y, x = (int(q) for q in v['yx'][j])
            if best is None or v['ink'][j] > best[0]: best = (float(v['ink'][j]), s, y, x)
        if best:
            _, s, y, x = best; H, W = idx_val[s]['HW']
            y = min(max(0, y + NATIVE // 2 - R // 2), H - R); x = min(max(0, x + NATIVE // 2 - R // 2), W - R)
            outs.append(('heldout_' + s.split('-')[1][:12], s, y, x, 'target'))
    for short in HUMAN_SHEETS:
        f = glob.glob(f'{SHARP}/report_PHerc0139_{short}.json')
        if not f: continue
        r = json.load(open(f[0])); cy, cx, win = r['crop_yx']
        c = R // 2
        outs.append(('human_' + short, r['seg'], cy + win // 2 - c, cx + win // 2 - c, 'human'))
    return outs


def run_val(model, dev, vals, renders, epoch):
    model.eval(); t0 = time.time()
    scores, labs, dsum = [], [], []
    cache = {}
    for (s, y, x) in vals:
        sc = scroll_of(s)
        if s not in cache:
            cache[s] = (zarr.open(vol_path(s), mode='r')['0'], np.load(tgt_file(sc, s), mmap_mode='r'),
                        np.load(tgt_file(sc, s, 'mask'), mmap_mode='r'), np.load(tgt_file(sc, s, 'mask_soft'), mmap_mode='r'))
        vol, t, m, ms = cache[s]
        pr = predict_native(model, vol, y, x, NATIVE, NATIVE, dev)
        tt = np.asarray(t[y:y + NATIVE, x:x + NATIVE], np.float32); mm = np.asarray(m[y:y + NATIVE, x:x + NATIVE]) > 0
        mso = np.asarray(ms[y:y + NATIVE, x:x + NATIVE]) > 0
        sel = mm[::2, ::2]
        scores.append(pr[::2, ::2][sel]); labs.append(tt[::2, ::2][sel] >= 0.5)
        tr = np.clip((tt - FLOOR) / (1 - FLOOR), 0, 1)
        dsum.append((2 * (pr * tr)[mso].sum() + 1, (pr + tr)[mso].sum() + 1))
    sc_, lb_ = np.concatenate(scores), np.concatenate(labs)
    if len(sc_) > 3_000_000:
        k = np.random.default_rng(0).choice(len(sc_), 3_000_000, replace=False); sc_, lb_ = sc_[k], lb_[k]
    a = auc(sc_.astype(np.float64), lb_) if 0 < lb_.sum() < len(lb_) else float('nan')
    sd = float(sum(d[0] for d in dsum) / sum(d[1] for d in dsum))
    hfs = []
    for (name, s, y, x, kind) in renders:
        vol = zarr.open(vol_path(s), mode='r')['0']; R = A.render_size
        pr = predict_native(model, vol, y, x, R, R, dev)
        hfs.append(checker(pr))
        layer = to_u8(np.asarray(vol[14, y:y + R, x:x + R]))
        if kind == 'target':
            lab = np.load(tgt_file(scroll_of(s), s), mmap_mode='r')[y:y + R, x:x + R]
            lab = to_u8(np.clip((np.asarray(lab, np.float32) - FLOOR) / (1 - FLOOR), 0, 1), 0, 1)
        else:
            short = name.split('_')[1]
            lab = to_u8(np.asarray(zarr.open(f'{HUM}/{short}/{short}_inklabels.zarr', mode='r')['0'][14, y:y + R, x:x + R]) > 0, 0, 1)
        save_panel(f'{OUT}/val/e{epoch:03d}_{name}.png', [layer, lab, to_u8(pr, 0, 1)],
                   f'epoch {epoch} {name}: layer14 | {"target" if kind == "target" else "human label"} | prediction')
    model.train()
    hf = float(np.mean(hfs)) if hfs else float('nan')
    log(f'VAL epoch {epoch}: AUC {a:.4f} softDice {sd:.4f} checker {hf:.5f} ({len(vals)} crops, {time.time() - t0:.0f}s)')
    return a, sd, hf


def checker(pr):
    """mean |2x2 checkerboard filter| on the native-res prob map (grain energy), x1000 later in the table"""
    k = pr[:-1, :-1] - pr[1:, :-1] - pr[:-1, 1:] + pr[1:, 1:]
    return float(np.abs(k).mean())


def write_progress(**k):
    tmp = f'{OUT}/progress.json.tmp'; json.dump(k, open(tmp, 'w'), indent=1); os.replace(tmp, f'{OUT}/progress.json')


def main():
    dev = torch.device(A.device)
    from recto_stos.crop_recto_bridge import load_whitelisted_25d_reader
    model, info = load_whitelisted_25d_reader(f'{ROOT}/weights/readers/argus-v3.pth', device='cpu')
    model.to(dev).train()
    log(f'start device={dev} crop={A.crop} native={NATIVE} zoom={A.zoom} batch={A.batch} lr={A.lr} shifted={A.shifted} thin={A.thin} thin_floor={A.thin_floor} '
        f'train_segs={len(TRAIN_SEGS)} held_out={len(SPLIT["held_out"])}')
    idx_tr = build_index(TRAIN_SEGS if not A.smoke else TRAIN_SEGS[:2], 'train' if not A.smoke else 'smoke_train')
    idx_va = build_index(SPLIT['held_out'] if not A.smoke else SPLIT['held_out'][:1], 'val' if not A.smoke else 'smoke_val')
    log('train crop corners', sum(len(v['yx']) for v in idx_tr.values()), 'val', sum(len(v['yx']) for v in idx_va.values()))
    vals = fixed_val(idx_va, A.val_crops)
    renders = render_targets(idx_va)
    if A.smoke: renders = renders[:1] + [r for r in renders if r[0].startswith('human')][:1]
    if A.freeze_up or A.freeze_decoder:
        dec = model.network.shared_decoder
        for prm in (dec.parameters() if A.freeze_decoder else dec.transpconvs.parameters()):
            prm.requires_grad_(False)
    params = [q for q in model.parameters() if q.requires_grad]
    log(f'trainable params {sum(q.numel() for q in params)} / {sum(q.numel() for q in model.parameters())} opt={A.opt} warmup={A.warmup} '
        f'w_bce={A.w_bce} w_dice={A.w_dice} w_cl={A.w_cl} freeze_up={A.freeze_up} freeze_decoder={A.freeze_decoder}')
    opt = (torch.optim.SGD(params, lr=A.lr, momentum=0.99, nesterov=True, weight_decay=A.wd) if A.opt == 'sgd'
           else torch.optim.AdamW(params, lr=A.lr, weight_decay=A.wd))
    st = {'step': 0, 'epoch': 0, 'total_steps': A.steps or 0, 'best_auc': -1.0, 'history': []}
    last = f'{OUT}/ckpt/last.pt'
    if os.path.exists(last):
        ck = torch.load(last, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); st = ck['state']
        log(f'RESUMED from step {st["step"]} epoch {st["epoch"]} total {st["total_steps"]} best_auc {st["best_auc"]:.4f}')
    elif not A.smoke:
        a0, d0, h0 = run_val(model, dev, vals, renders, 0)
        st['history'].append({'epoch': 0, 'step': 0, 'val_auc': a0, 'val_dice': d0, 'checker': h0, 'note': 'argus-v3 baseline'})
        st['baseline_auc'] = a0; st['best_auc'] = a0   # best.pt is only written if a val beats the untouched baseline
        st['below'] = 0
        if A.eval_only:
            log('EVAL-ONLY done'); os._exit(0)

    def lr_at(s):
        T = max(1, st['total_steps'] or A.max_steps); w = min(A.warmup, T // 2)
        return A.lr * (s / max(1, w) if s < w else 0.5 * (1 + math.cos(math.pi * (s - w) / max(1, T - w))))

    ds = Crops(idx_tr, 10 ** 8, seed=st['step'] + 7)
    dl = torch.utils.data.DataLoader(ds, batch_size=A.batch, num_workers=A.workers, persistent_workers=A.workers > 0,
                                     prefetch_factor=4 if A.workers > 0 else None)
    it = iter(dl); t_start = time.time(); t_meas = None; run_loss = []
    deadline = dt.datetime.fromisoformat(A.deadline).timestamp() if A.deadline else None
    while True:
        if st['total_steps'] and st['step'] >= st['total_steps']:
            break
        img, tg, mk = next(it)
        img, tg, mk = img.to(dev), tg.to(dev), mk.to(dev)
        for g in opt.param_groups: g['lr'] = lr_at(st['step'])
        loss, parts = losses(model(img), tg, mk)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        st['step'] += 1; run_loss.append(float(loss))
        if st['step'] == 3: t_meas = time.time()  # skip warm-up steps
        if not st['total_steps'] and t_meas and st['step'] == 3 + A.measure_steps:
            if dev.type == 'mps': torch.mps.synchronize()
            step_t = (time.time() - t_meas) / A.measure_steps
            n_val = len(vals) + 0  # val cost ~ measured at first epoch; reserve 8 % for val + checkpoints
            left = (deadline - time.time()) if deadline else A.max_steps * step_t
            T = int(min(A.max_steps, max(A.steps_per_epoch, left * 0.92 / step_t)))
            T = (T // A.steps_per_epoch) * A.steps_per_epoch or A.steps_per_epoch
            st['total_steps'] = T; st['step_time'] = step_t
            log(f'MEASURED step time {step_t:.3f}s (batch {A.batch}); total_steps {T} = {T // A.steps_per_epoch} epochs; '
                f'expected end {time.strftime("%m-%d %H:%M", time.localtime(time.time() + (T - st["step"]) * step_t / 0.92))}')
        if st['step'] % 50 == 0 or A.smoke:
            el = time.time() - t_start
            log(f'step {st["step"]}/{st["total_steps"] or "?"} loss {np.mean(run_loss[-50:]):.4f} {parts} lr {lr_at(st["step"]):.2e}')
            sp = st.get('step_time') or (el / max(1, len(run_loss)))
            eta = time.time() + max(0, (st['total_steps'] or A.max_steps) - st['step']) * sp / 0.92
            write_progress(epoch=st['epoch'], step=st['step'], total_steps=st['total_steps'], val_auc=(st['history'][-1]['val_auc'] if st['history'] else None),
                           best_auc=st['best_auc'], baseline_auc=st.get('baseline_auc'), loss=round(float(np.mean(run_loss[-50:])), 4),
                           step_time=round(sp, 3), eta=time.strftime('%Y-%m-%d %H:%M', time.localtime(eta)), updated=time.strftime('%H:%M:%S'))
        end_epoch = st['step'] % A.steps_per_epoch == 0
        if end_epoch:
            st['epoch'] += 1
            a, d, h = run_val(model, dev, vals, renders, st['epoch'])
            st['history'].append({'epoch': st['epoch'], 'step': st['step'], 'val_auc': a, 'val_dice': d, 'checker': h,
                                  'train_loss': float(np.mean(run_loss[-A.steps_per_epoch:]))})
            if a == a and a > st['best_auc']:
                st['best_auc'] = a
                torch.save({'model': model.state_dict(), 'epoch': st['epoch'], 'step': st['step'], 'val_auc': a, 'val_dice': d,
                            'config': vars(A), 'base': 'argus-v3 (MIT)'}, f'{OUT}/ckpt/best.pt')
                log(f'BEST epoch {st["epoch"]} AUC {a:.4f}')
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'state': st}, last + '.tmp'); os.replace(last + '.tmp', last)
            if st['step'] % 1000 < A.steps_per_epoch: shutil.copy(last, f"{OUT}/ckpt/snap_{st['step']:05d}.pt")  # 12/17 night: keep a version every ~1000 steps for the 20-cube test
            json.dump(st['history'], open(f'{OUT}/history.json', 'w'), indent=1)
            if st.get('baseline_auc') is not None and A.stop_below:
                st['below'] = st.get('below', 0) + 1 if not (a >= st['baseline_auc']) else 0
                torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'state': st}, last + '.tmp'); os.replace(last + '.tmp', last)
                if st['below'] >= A.stop_below:
                    log(f'AUTO-STOP: val AUC below baseline {st["baseline_auc"]:.4f} at {st["below"]} validations in a row')
                    open(f'{OUT}/STOPPED_WORSE', 'w').write(time.strftime('%Y-%m-%d %H:%M') + f' step {st["step"]} auc {a:.4f}\n')
                    write_progress(epoch=st['epoch'], step=st['step'], total_steps=st['total_steps'], val_auc=a, best_auc=st['best_auc'],
                                   baseline_auc=st['baseline_auc'], eta='stopped_worse', updated=time.strftime('%H:%M:%S'))
                    os._exit(0)
            if deadline and time.time() > deadline + 3600:
                log('past deadline + 1 h: stopping early'); break
    write_progress(epoch=st['epoch'], step=st['step'], total_steps=st['total_steps'], val_auc=(st['history'][-1]['val_auc'] if st['history'] else None),
                   best_auc=st['best_auc'], baseline_auc=st.get('baseline_auc'), eta='done', updated=time.strftime('%H:%M:%S'))
    log('FINISHED', json.dumps({k: st[k] for k in ('step', 'epoch', 'best_auc')}))
    open(f'{OUT}/DONE', 'w').write(time.strftime('%Y-%m-%d %H:%M') + '\n')
    os._exit(0)  # don't wait on persistent workers


if __name__ == '__main__':
    main()
