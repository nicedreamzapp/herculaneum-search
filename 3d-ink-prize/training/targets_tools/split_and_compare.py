import os, sys, json, glob, numpy as np, zarr
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(__file__))
from build_targets import *
metas = {m['segment']: m for m in (json.load(open(f)) for f in glob.glob(f'{OUT}/*/*/meta.json'))}
plan = json.load(open(f'{TRAIN}/plan.json'))
# ---- split
held = []
for s in metas:
    if metas[s]['scroll'] == 'PHerc0139' and any(f'-w{n}_' in s for n in ('047', '055', '056', '057', '058', '059')):
        held.append(s)
def top(scroll, k):
    c = sorted([m for m in metas.values() if m['scroll'] == scroll], key=lambda m: -m['reader_v2_ink_px_in_mask'])
    return [m['segment'] for m in c[:k]]
held += top('PHerc0814', 1) + top('PHerc0500P2', 2)
human = [e['sv'].split('/')[2] for e in plan if e['src'] == 'ink_9um-native9']
train = sorted(s for s in metas if s not in held)
split = dict(
    note='Targets: data/targets/<scroll>/<seg>/target.npy (float16 0..1) + mask.npy. held_out = never train, check every night. '
         'human_eval = the 5 ink_9um human-drawn native 9.362 um PHerc0139 labels (no target built here; never train on them). '
         'PHerc0139 w047 was asked for but is not in the downloaded set.',
    train=train, held_out=sorted(held), human_eval=sorted(human),
    held_out_by_scroll={sc: sorted(s for s in held if metas[s]['scroll'] == sc) for sc in ('PHerc0139', 'PHerc0814', 'PHerc0500P2')},
    counts=dict(train=len(train), held_out=len(held), human_eval=len(human)))
json.dump(split, open(f'{OUT}/split.json', 'w'), indent=1)
print(json.dumps(split['counts']), json.dumps(split['held_out_by_scroll']))

# ---- compare PNGs
os.makedirs(f'{OUT}/compare', exist_ok=True)
C = 1500
def gray(a): return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
for scroll in ('PHerc0139', 'PHerc0814', 'PHerc0500P2'):
    seg = top(scroll, 1)[0]
    m = metas[seg]; e = [x for x in plan if seg in x['sv']][0]
    tgt = np.load(f"{OUT}/{scroll}/{seg}/target.npy").astype(np.float32)
    msk = np.load(f"{OUT}/{scroll}/{seg}/mask.npy") > 0
    lab = zarr.open(glob.glob(f"{ROOT}/{m['reader_v2_label_dir']}/*_inklabels.zarr")[0], mode='r')['0']
    H, W = tgt.shape
    # pick the crop: fully supervised, ink fraction closest to 0.18 (text-like, not solid blobs), on a 250 px stride
    best = None
    for y in range(0, H - C, 250):
        for x in range(0, W - C, 250):
            mm = msk[y:y + C, x:x + C]
            if mm.mean() < 0.85: continue
            f = (tgt[y:y + C, x:x + C][mm] >= 0.5).mean()
            sc = abs(f - 0.15)
            if best is None or sc < best[0]: best = (sc, y, x, f)
    if best is None:
        fr = [(msk[y:y + C, x:x + C].mean(), y, x) for y in range(0, H - C, 250) for x in range(0, W - C, 250)]
        _, y, x = max(fr); best = (0, y, x, 0)
    _, y, x, f = best
    L = lab[14, y:y + C, x:x + C].astype(np.float32)
    T = tgt[y:y + C, x:x + C] * 255
    sv = zarr.open(f"{TRAIN}/s3/{e['sv']}", mode='r')['0'][14, y:y + C, x:x + C].astype(np.float32)
    lo, hi = np.percentile(sv, [1, 99.5]); S = (sv - lo) / max(hi - lo, 1) * 255
    gap = 12
    z = 375; zy = zx = (C - z) // 2  # 4x zoom of the centre
    Z = lambda a: gray(a[zy:zy + z, zx:zx + z]).resize((C, C), Image.NEAREST)
    canvas = Image.new('L', (3 * C + 2 * gap, 2 * C + gap + 40), 128)
    for i, a in enumerate((L, T, S)):
        canvas.paste(gray(a), (i * (C + gap), 40))
        canvas.paste(Z(a), (i * (C + gap), 40 + C + gap))
    d = ImageDraw.Draw(canvas)
    d.text((10, 10), f'{scroll} {seg}  crop y={y} x={x} {C}px @9.362um (row 2 = 4x zoom of centre {z}px).  LEFT reader-v2 binary label | MIDDLE our continuous target | RIGHT surface volume layer 14', fill=255)
    p = f'{OUT}/compare/{scroll}_{seg}_y{y}_x{x}.png'
    canvas.save(p, optimize=True)
    # numbers: how much of the target mass is in partial pixels
    tc, lc, mc = tgt[y:y + C, x:x + C], L >= 128, msk[y:y + C, x:x + C]
    print(p, 'ink frac %.3f' % f, 'binary px', int(lc.sum()), 'soft sum %.0f' % tc.sum(),
          'px 0.05-0.5: %d  px>=0.5: %d  px>=0.9: %d' % (((tc > 0.05) & (tc < 0.5)).sum(), (tc >= 0.5).sum(), (tc >= 0.9).sum()), flush=True)
