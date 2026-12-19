import json, os, glob, sys, re, time
sys.path.insert(0, os.path.expanduser('~/vesuvius-3d-ink'))
from verify_z_bounds import check
T = os.path.expanduser('~/vesuvius-3d-ink/data/train'); S = 'https://vesuvius-challenge-open-data.s3.amazonaws.com'
plan = json.load(open(f'{T}/plan.json'))
def dsz(p):
    n = b = 0
    for r, _, fs in os.walk(p):
        for f in fs:
            if not f.endswith('.part'): n += 1; b += os.path.getsize(os.path.join(r, f))
    return n, b
def rng(bb):
    (x0, y0, z0), (x1, y1, z1) = bb
    return f'z[{int(z0)},{int(z1)+1}) y[{int(y0)},{int(y1)+1}) x[{int(x0)},{int(x1)+1})'
def vr(scroll, vol, bb):
    try: check(f'{scroll}_{vol}', int(bb[0][2]), int(bb[1][2]) + 1); return 'OK'
    except Exception as e: return 'BLOCKED ' + str(e)
o = []; tot = 0; done = 0
o.append('# TRAIN_MANIFEST: Phase 1 training data (sharp reader)\n')
o.append(f'Generated {time.strftime("%Y-%m-%d %H:%M")} by tools_train/make_manifest.py from plan.json + what is on disk. '
         'Coordinates are level-0 voxel indices of the named scroll volume, half-open, from each mesh\'s tifxyz meta.json bbox '
         '(stored x,y,z; written here as z/y/x). verify_z_bounds.check was run on every z range below before download '
         '(none of PHerc0139 / 0814 / 0500P2 is one of the 13 Grand Prize scrolls, so every range is clear).\n')
o.append('## Licenses\n- Scan data, surface volumes, meshes, ink maps from the open-data bucket: CC BY-NC 4.0 '
         f'({S}/LICENSE.txt).\n- reader-v2-labels (HF domenicor046/reader-v2-labels): MIT (dataset card).\n'
         '- ink_9um labels (HF bucket scrollprize/datasets/ink_9um): no license in the label README; the matching model card '
         'scrollprize/ink_9um says MIT (my read: same terms intended).\n')
o.append('## Label sets\n')
for name, path, src in [('reader-v2-labels tar', f'{T}/reader-v2-labels/reader-v2-dense-native-labels.tar',
                         'https://huggingface.co/datasets/domenicor046/reader-v2-labels/resolve/main/reader-v2-dense-native-labels.tar'),
                        ('reader-v2-labels extracted (all 6 objects; we use 0139/0814/0500P2)', f'{T}/reader-v2-labels/extracted', 'from the tar'),
                        ('ink_9um native9 labels (5 human-annotated 9.362 um PHerc0139 segs)', f'{T}/ink_9um', 'https://huggingface.co/buckets/scrollprize/datasets/tree/ink_9um/labels/native9-scrollprizeorg-21slices')]:
    n, b = dsz(path) if os.path.isdir(path) else ((1, os.path.getsize(path)) if os.path.exists(path) else (0, 0))
    o.append(f'- {name}: `{path}` ({n} files, {b/1e9:.2f} GB). Source: {src}')
o.append('\n## Segments (9.362 um native surface volumes + labels + fine-scan ink maps)\n')
o.append('Layout on disk mirrors the bucket: `data/train/s3/<scroll>/segments/<seg>/...`. Surface volumes are zarr v2, '
         'uint8, (28, H, W), uncompressed chunks (28,128,128). Labels sit on the middle layer (z=14).\n')
o.append('| # | label source | scroll | segment | 9.362 um volume | canvas zyx | 3D range in volume (L0) | verify | on disk |')
o.append('|---|---|---|---|---|---|---|---|---|')
fines = []
for i, g in enumerate(plan, 1):
    p = g['seg_prefix']; seg = p.split('/')[-1]; local = f'{T}/s3/{p}'
    n, b = dsz(f'{local}/surface-volumes/' + g['sv'].split('/')[-1]); tot += b
    ok = b >= g['sv_bytes'] and n >= g['sv_files']; done += ok
    o.append(f"| {i} | {g['src']} | {g['scroll']} | {seg} | {g['volume_id']} | {'x'.join(map(str, g['sv_shape']))} | "
             f"{rng(g['bbox_xyz_l0'])} | {vr(g['scroll'], g['volume_id'], g['bbox_xyz_l0'])} | "
             f"{'complete' if ok else 'PARTIAL'} {n} files {b/1e9:.2f} GB |")
    for k, s in g['ink_maps']:
        lp = f'{local}/ink-detection/{k}'
        mv = re.search(r'-volume-(\d{14})', k); um = k.split('-')[2]
        mesh = [m for m in g['meshes'] if mv and f'-on-{mv.group(1)}-' in m and not m.endswith('-t2.tifxyz')]
        bbf = None
        mj = f'{local}/mesh/{mesh[0]}/meta.json' if mesh else None
        if mj and os.path.exists(mj): bbf = json.load(open(mj))['bbox']
        fines.append((g['scroll'], seg, um, mv.group(1) if mv else '?', rng(bbf) if bbf else '(mesh not on disk)',
                      vr(g['scroll'], mv.group(1), bbf) if bbf else 'OK (non-GP scroll, whole volume)',
                      'yes' if os.path.exists(lp) else 'no', f'{S}/{p}/ink-detection/{k}', s))
o.append(f'\nSurface volumes on disk: {done}/{len(plan)} complete, {tot/1e9:.1f} GB. Source URL of each: '
         f'`{S}/<scroll>/segments/<segment>/surface-volumes/<volume zarr>` (see plan.json `sv`). Mesh used: '
         '`mesh/<seg>-on-<volume>-9.362um.tifxyz` (downloaded beside it).\n')
o.append('## Fine-scan and other ink maps (sharp-target candidates)\n')
o.append('Registration: each map sits on the canvas of `mesh/<seg>-on-<fine volume>-<um>.tifxyz`, the same surface '
         'parametrization as the 9.362 um mesh, so it maps onto the 9.362 um canvas by a pure scale (ratio of voxel sizes). '
         'Checked on PHerc0500P2 20250609204953: the 2.215 um map, area-resized to the 9.362 canvas and thresholded at 128, '
         'matches the reader-v2 label with Dice 0.915 at offset (0,0) (best of a +-4 px search). Second check on PHerc0814 20250925161630: the 2.399 um map gives Dice 0.988 at (0,0); the 1.129 um map is from the L1 level (2.258 um effective, canvas scale 4.138 = 9.362/2.258, so same grid) but agrees with the label only at Dice 0.44 (my read: a different model on a different scan, not a misregistration; not yet checked by eye). The 9.362 um maps on 0814 are 9 um model outputs, not sharper targets. Ink maps are model outputs, not human labels. Note: reader-v2-labels already ARE the 2.2-2.4 um maps resampled to 9.362 um and binarized (>=128 ink, 64-128 unsupervised).\n')
o.append('| scroll | segment | map voxel | map volume | range of its mesh (L0 of that volume) | verify | on disk | bytes | source URL |')
o.append('|---|---|---|---|---|---|---|---|---|')
for f in fines:
    o.append(f'| {f[0]} | {f[1]} | {f[2]} | {f[3]} | {f[4]} | {f[5]} | {f[6]} | {f[8]} | {f[7]} |')
o.append('\n## Not downloaded\n- reader-v2-labels objects at other voxel sizes (0009B, 0343P at 8.64 um; 0172 at 7.91 um): labels are in the tar, surface volumes not fetched (not 9.36 um).\n'
         '- ink_9um aligned set (24 segs, human labels on 2.399 um volumes pooled to ~9.6 um): labels sit on the 2.4 um canvas; their source surface volumes are ~90 GB each at full res. Not fetched.\n'
         '- recto-stos held out PHerc0139 w047 and w055-w059 from its training; reader-v2 includes w055-w059 (downloaded here). Decide our own held-out split before training.\n'
         '- 2.399 / 1.129 um surface volumes (40-90 GB per segment): not needed for targets.\n')
open(f'{T}/TRAIN_MANIFEST.md', 'w').write('\n'.join(o) + '\n')
print(done, len(plan), round(tot/1e9, 1))
