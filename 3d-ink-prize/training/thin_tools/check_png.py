import sys, os, glob, json, numpy as np, zarr
from PIL import Image, ImageDraw
from scipy.ndimage import uniform_filter
R = os.path.expanduser('~/vesuvius-3d-ink'); W = 400
os.makedirs(f'{R}/train_thin/check', exist_ok=True)
for seg in sys.argv[1:]:
    d = glob.glob(f'{R}/data/targets/*/{seg}')[0]; sc = d.split('/')[-2]
    old = np.load(f'{d}/target_shift.npy', mmap_mode='r'); thin = np.load(f'{d}/target_thin_shift.npy', mmap_mode='r')
    g = 16; co = np.asarray(old[::g, ::g], np.float32); k = W // g
    dens = uniform_filter((co >= 0.5).astype(np.float32), k) ; dens[(dens > 0.45)] = 0  # inky but not solid
    y, x = np.unravel_index(np.argmax(dens), dens.shape); y = max(0, y * g - W // 2); x = max(0, x * g - W // 2)
    vol = zarr.open(glob.glob(f'{R}/data/train/s3/{sc}/segments/{seg}/surface-volumes/9.362um*.zarr')[0], mode='r')['0']
    lay = np.asarray(vol[14, y:y + W, x:x + W], np.float32); lo, hi = np.percentile(lay, [1, 99.5])
    tiles = [np.clip((lay - lo) / (hi - lo), 0, 1),
             np.clip((np.asarray(old[y:y + W, x:x + W], np.float32) - 0.13) / 0.87, 0, 1),
             np.asarray(thin[y:y + W, x:x + W], np.float32)]
    names = ['layer 14', 'OLD target_shift (normalised, as trained 12/17)', 'THIN target_thin_shift (core >= 0.8)']
    im = Image.new('L', (3 * W + 8, W + 18), 0); dr = ImageDraw.Draw(im)
    for i, t in enumerate(tiles):
        im.paste(Image.fromarray((t * 255).astype(np.uint8)), (i * (W + 4), 18)); dr.text((i * (W + 4) + 4, 3), names[i], fill=255)
    im = im.resize((im.width * 2, im.height * 2), Image.NEAREST)
    p = f'{R}/train_thin/check/{sc}_{seg.split("-")[1][:24]}_y{y}_x{x}.png'; im.save(p); print(p)
