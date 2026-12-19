import os
"""Build download plan: per 9.362um labelled segment -> mesh bbox z, verify_z_bounds, file list + sizes."""
import csv, json, sys, urllib.request, concurrent.futures as cf
sys.path.insert(0, os.path.expanduser('~/vesuvius-3d-ink')); sys.path.insert(0, os.path.expanduser('~/vesuvius-3d-ink/tools_train'))
from verify_z_bounds import check
from s3ls import ls, S
T = os.path.expanduser('~/vesuvius-3d-ink/data/train')
rows = [r for r in csv.DictReader(open(f'{T}/reader-v2-labels/manifest.csv')) if r['object'] in ('0139', '0814', '0500P2')]
segs = [dict(src='reader-v2-labels', obj=r['object'], sv=r['surface_volume_s3'], tm=r['teacher_map_s3'], canvas=r['canvas_zyx']) for r in rows]
for s in ['20260317000000-w035_2026031718', '20260302000000-w039_2026030210', '20250831000000-w040_2025083102',
          '20260108000000-w041_2026010816', '20260115000000-w044_2026011522']:
    segs.append(dict(src='ink_9um-native9', obj='0139', sv=f'PHerc0139/segments/{s}/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr', tm=None, canvas=None))
def J(u): return json.loads(urllib.request.urlopen(u, timeout=60).read())
def one(g):
    p = g['sv'].split('/surface-volumes/')[0]; g['seg_prefix'] = p
    g['scroll'] = p.split('/')[0]; vol = g['sv'].split('-volume-')[1][:14]; g['volume_id'] = vol
    _, mesh = ls(p + '/mesh/', '/')
    g['meshes'] = [m.split('/')[-2] for m in mesh]
    m9 = [m for m in g['meshes'] if m.endswith(f'-on-{vol}-9.362um.tifxyz')]
    g['mesh9'] = m9[0] if m9 else None
    if m9:
        bb = J(f'{S}/{p}/mesh/{m9[0]}/meta.json')['bbox']; g['bbox_xyz_l0'] = bb
        z0, z1 = int(bb[0][2]) , int(bb[1][2]) + 1
    else:
        z0, z1 = None, None
    g['z_range_l0'] = [z0, z1]
    try:
        check(f"{g['scroll']}_{vol}", z0 if z0 is not None else 0, z1 if z1 else 10**6); g['verify'] = f'OK [{z0},{z1})' if z0 is not None else 'OK (whole volume, no bbox)'
    except Exception as e:
        g['verify'] = 'BLOCKED ' + str(e)
    keys, _ = ls(g['sv'] + '/'); g['sv_files'] = len(keys); g['sv_bytes'] = sum(s for _, s in keys)
    za = J(f"{S}/{g['sv']}/0/.zarray"); g['sv_shape'] = za['shape']
    if g['tm']:
        k, _ = ls(g['tm']); g['tm_bytes'] = k[0][1] if k else None
        tv = g['tm'].split('-volume-')[1][:14]; g['tm_volume_id'] = tv
        mt = [m for m in g['meshes'] if f'-on-{tv}-' in m and not m.endswith('-t2.tifxyz')]
        g['mesh_teacher'] = mt[0] if mt else None
        if mt:
            bb = J(f'{S}/{p}/mesh/{mt[0]}/meta.json')['bbox']; g['teacher_bbox_xyz_l0'] = bb
            try:
                check(f"{g['scroll']}_{tv}", int(bb[0][2]), int(bb[1][2]) + 1); g['teacher_verify'] = f'OK [{int(bb[0][2])},{int(bb[1][2])+1})'
            except Exception as e:
                g['teacher_verify'] = 'BLOCKED ' + str(e)
    _, inkd = ls(p + '/ink-detection/', '/'); ik, _ = ls(p + '/ink-detection/', '/')
    g['ink_maps'] = [(k.split('/')[-1], s) for k, s in ik]
    return g
with cf.ThreadPoolExecutor(8) as ex:
    out = list(ex.map(one, segs))
json.dump(out, open(f'{T}/plan.json', 'w'), indent=1)
for g in out:
    print(g['src'], g['scroll'], g['seg_prefix'].split('/')[-1], g['sv_shape'], round(g['sv_bytes']/1e9, 2), g['z_range_l0'], g['verify'][:40], g.get('teacher_verify', '')[:30], len(g['ink_maps']))
print('TOTAL sv GB', round(sum(g['sv_bytes'] for g in out)/1e9, 1), 'teacher GB', round(sum(g.get('tm_bytes') or 0 for g in out)/1e9, 2))
