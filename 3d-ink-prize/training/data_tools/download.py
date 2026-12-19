"""Resumable downloader for Phase 1 training data. Every file's source volume z range is checked
with verify_z_bounds before it is fetched; a BLOCKED check aborts that segment."""
import json, os, re, sys, time, urllib.request, urllib.parse, concurrent.futures as cf, subprocess
sys.path.insert(0, os.path.expanduser('~/vesuvius-3d-ink')); sys.path.insert(0, os.path.expanduser('~/vesuvius-3d-ink/tools_train'))
from verify_z_bounds import check
from s3ls import ls, S
T = os.path.expanduser('~/vesuvius-3d-ink/data/train')
HFB = 'https://huggingface.co/buckets/scrollprize/datasets/resolve/'
CAP = 150e9
log = open(f'{T}/download.log', 'a', buffering=1)
def L(*a): log.write(time.strftime('%H:%M:%S ') + ' '.join(map(str, a)) + '\n')
def du():
    return int(subprocess.run(['du', '-sk', T], capture_output=True, text=True).stdout.split()[0]) * 1024
def get(url, dest, size=None, tries=6):
    if size is not None and os.path.exists(dest) and os.path.getsize(dest) == size: return 0
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + '.part'; have = os.path.getsize(part) if os.path.exists(part) else 0
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={'Range': f'bytes={have}-'} if have else {})
            with urllib.request.urlopen(req, timeout=120) as r:
                if have and r.status != 206: have = 0
                with open(part, 'ab' if have else 'wb') as f:
                    while True:
                        b = r.read(1 << 20)
                        if not b: break
                        f.write(b)
            if size is not None and os.path.getsize(part) != size: raise IOError(f'size {os.path.getsize(part)} != {size}')
            os.replace(part, dest); return size or os.path.getsize(dest)
        except Exception as e:
            L('retry', attempt, url, e); time.sleep((30 + 30 * min(attempt, 4)) if '429' in str(e) else 2 + 3 * attempt)
            have = os.path.getsize(part) if os.path.exists(part) else 0
    raise IOError('failed ' + url)
def s3_tree(prefix, dest_root):
    keys, _ = ls(prefix)
    jobs = [(f'{S}/{urllib.parse.quote(k)}', os.path.join(dest_root, k), s) for k, s in keys]
    with cf.ThreadPoolExecutor(64) as ex:
        list(ex.map(lambda j: get(*j), jobs))
    return sum(s for _, s in keys), len(keys)
def zcheck(scroll, vol, z0, z1):
    check(f'{scroll}_{vol}', z0, z1)  # raises if reserved
    L('verify OK', scroll, vol, z0, z1)
def main():
    plan = json.load(open(f'{T}/plan.json'))
    order = {'PHerc0500P2': 0, 'PHerc0814': 1, 'PHerc0139': 2}
    plan.sort(key=lambda g: (g['src'] != 'reader-v2-labels', order[g['scroll']]))
    # 1) labels
    hf = 'https://huggingface.co/datasets/domenicor046/reader-v2-labels/resolve/main/reader-v2-dense-native-labels.tar'
    L('labels tar'); get(hf, f'{T}/reader-v2-labels/reader-v2-dense-native-labels.tar', 1102336000)
    d = f'{T}/reader-v2-labels/extracted'
    if not os.path.exists(d + '/.done'):
        os.makedirs(d, exist_ok=True); subprocess.run(['tar', '-xf', f'{T}/reader-v2-labels/reader-v2-dense-native-labels.tar', '-C', d], check=True)
        open(d + '/.done', 'w').close()
    L('labels done')
    # 2) per segment: 9.362 surface volume, meshes, ink maps
    for g in plan:
        sc, p = g['scroll'], g['seg_prefix']
        root = f'{T}/s3'
        try:
            zcheck(sc, g['volume_id'], *g['z_range_l0'])
            if du() + g['sv_bytes'] > CAP:
                L('STOP: would exceed 150 GB cap at', p); return
            L('seg start', p, round(g['sv_bytes'] / 1e9, 2), 'GB')
            s3_tree(p + '/mesh/' + g['mesh9'] + '/', root)
            for m in g['meshes']:
                mv = re.search(r'-on-(\d{14})-([\d.]+)um', m)
                if not mv or m.endswith('-t2.tifxyz') or mv.group(2) == '9.362': continue
                # fine-scan meshes: only for volumes that have an ink map here
                if not any(mv.group(1) in k for k, _ in g['ink_maps']): continue
                bb = json.loads(urllib.request.urlopen(f'{S}/{p}/mesh/{m}/meta.json', timeout=60).read())['bbox']
                zcheck(sc, mv.group(1), int(bb[0][2]), int(bb[1][2]) + 1)
                s3_tree(p + '/mesh/' + m + '/', root)
            for k, s in g['ink_maps']:
                mv = re.search(r'-volume-(\d{14})', k)
                if mv:
                    mm = [m for m in g['meshes'] if f'-on-{mv.group(1)}-' in m and not m.endswith('-t2.tifxyz')]
                    if mm:
                        bb = json.loads(urllib.request.urlopen(f'{S}/{p}/mesh/{mm[0]}/meta.json', timeout=60).read())['bbox']
                        zcheck(sc, mv.group(1), int(bb[0][2]), int(bb[1][2]) + 1)
                    else:
                        zcheck(sc, mv.group(1), 0, 10**6)
                get(f'{S}/{urllib.parse.quote(p + "/ink-detection/" + k)}', f'{root}/{p}/ink-detection/{k}', s)
            b, n = s3_tree(g['sv'] + '/', root)
            L('seg done', p, n, 'files', round(b / 1e9, 2), 'GB; total on disk', round(du() / 1e9, 1), 'GB')
        except Exception as e:
            L('SEG FAILED', p, repr(e))
    try:
        # ink_9um native9 labels (HF bucket, paginated)
        url = 'https://huggingface.co/api/buckets/scrollprize/datasets/tree/ink_9um/labels/native9-scrollprizeorg-21slices?recursive=true&limit=1000'
        files = []
        while url:
            with urllib.request.urlopen(url, timeout=60) as r:
                files += json.loads(r.read()); link = r.headers.get('Link', '')
            m = re.search(r'<([^>]+)>; rel="next"', link); url = m.group(1) if m else None
        files = [f for f in files if f.get('type') == 'file']
        L('ink_9um native9 label files', len(files))
        get(HFB + 'ink_9um/README.md', f'{T}/ink_9um/README.md')
        with cf.ThreadPoolExecutor(3) as ex:
            list(ex.map(lambda f: get(HFB + urllib.parse.quote(f['path']), f'{T}/{f["path"]}', f['size'], 40), files))
        L('ink_9um labels done')
    except Exception as e:
        L('INK_9UM LABELS FAILED', repr(e))
    L('ALL DONE total', round(du() / 1e9, 1), 'GB')
if __name__ == '__main__':
    main()
