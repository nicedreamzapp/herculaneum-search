#!/usr/bin/env python3
"""Full PHerc0841 benchmark (all 219 incrop cubes): incrop + recto-stos on MPS, one scorer, with and without blending.

Resumable: every stage skips work already on disk. Progress: runs/full-0841/progress.txt (one line).
  STAGE <n>/4 <name> | cube <i>/219 | done <k> | eta_min <m>      then DONE, or FAILED <reason>
Run 2026-12-16.
"""
import json, subprocess, sys, time, traceback, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path.home() / "vesuvius-3d-ink"
RUN = ROOT / "runs" / "full-0841"
REPOS = ROOT / "repos"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPOS / "vesuvius-3d-recto-stos" / "scripts"))
from verify_z_bounds import check  # noqa: E402

VOL_ID = "20250821151531"
VOL_URL = ("https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0841/volumes/"
           "20250821151531-9.366um-1.2m-113keV-masked.zarr")
ZARR = ROOT / "data" / "p0841_full.zarr"
SIDE, VOX_UM, N_STAGES = 256, 9.366, 4
ORIGINS_FILE = REPOS / "incrop-3d-ink/benchmark/origins_PHerc0841.json"
PROG = RUN / "progress.txt"


def origins():
    return [tuple(int(v) for v in o) for o in json.loads(ORIGINS_FILE.read_text())]


def cname(o):
    return "z{}_y{}_x{}".format(*o)


def progress(stage, name, i, n, done, t0, done0):
    rate = (time.time() - t0) / max(done - done0, 1)
    eta = (n - done) * rate / 60 if done > done0 else -1
    PROG.write_text(f"STAGE {stage}/{N_STAGES} {name} | cube {i}/{n} | done {done} | eta_min {eta:.0f}\n")


# ---------- stage 1: mirror the CT chunks of all cubes (level 0, raw 128^3 chunks) ----------
def mirror():
    os_ = origins()
    for o in os_:
        check(f"PHerc0841_{VOL_ID}", o[0], o[0] + SIDE)
    for f in (".zattrs", ".zgroup", "0/.zarray"):
        p = ZARR / f
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(urllib.request.urlopen(f"{VOL_URL}/{f}").read())
    za = json.loads((ZARR / "0/.zarray").read_text())
    assert za["chunks"] == [128, 128, 128] and za["compressor"] is None
    at = json.loads((ZARR / ".zattrs").read_text())
    at["multiscales"][0]["datasets"] = at["multiscales"][0]["datasets"][:1]
    (ZARR / ".zattrs").write_text(json.dumps(at))
    chunks = sorted({(cz, cy, cx) for o in os_
                     for cz in range(o[0] // 128, (o[0] + SIDE) // 128)
                     for cy in range(o[1] // 128, (o[1] + SIDE) // 128)
                     for cx in range(o[2] // 128, (o[2] + SIDE) // 128)})
    todo = [c for c in chunks if not (ZARR / "0/{}/{}/{}".format(*c)).exists()]
    print(f"mirror: {len(chunks)} chunks ({len(chunks) * 2 / 1024:.1f} GB), {len(todo)} to fetch", flush=True)

    def get(c):
        p = ZARR / "0/{}/{}/{}".format(*c)
        p.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(4):
            try:
                tmp = p.with_suffix(".part")
                tmp.write_bytes(urllib.request.urlopen(f"{VOL_URL}/0/{c[0]}/{c[1]}/{c[2]}", timeout=120).read())
                tmp.rename(p)
                return
            except urllib.error.HTTPError as e:
                if e.code in (403, 404):
                    return  # chunk absent in source (all fill value)
            except Exception:
                time.sleep(3)

    t0, done = time.time(), len(chunks) - len(todo)
    with ThreadPoolExecutor(16) as ex:
        for k, _ in enumerate(ex.map(get, todo), 1):
            if k % 25 == 0 or k == len(todo):
                progress(1, "download-ct", done + k, len(chunks), done + k, t0, done)


# ---------- stage 2: incrop (its own CLI; skips finished cubes itself) ----------
def run_incrop():
    out = RUN / "incrop_out"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [str(ROOT / ".venv/bin/python"), str(REPOS / "incrop-3d-ink/incrop_3d_ink.py"),
           "--volume", str(ZARR), "--volume-id", VOL_ID, "--voxel-um", str(VOX_UM),
           "--origins", str(ORIGINS_FILE), "--out", str(out), "--device", "mps", "--villa", str(REPOS / "villa")]
    n = len(origins())
    log = open(RUN / "incrop.log", "a")
    t0 = time.time()
    done0 = len(list((out / "cubes").glob("*.npz"))) if (out / "cubes").exists() else 0
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(REPOS / "incrop-3d-ink"))
    while p.poll() is None:
        k = len(list((out / "cubes").glob("*.npz"))) if (out / "cubes").exists() else 0
        progress(2, "incrop", min(k + 1, n), n, k, t0, done0)
        time.sleep(15)
    if p.returncode != 0:
        raise RuntimeError(f"incrop exited {p.returncode}; see incrop.log")
    # export per-cube probabilities as float16 npy
    pdir = RUN / "probs" / "incrop"
    pdir.mkdir(parents=True, exist_ok=True)
    for o in origins():
        f = out / "cubes" / "cube_{}_{}_{}.npz".format(*o)
        dst = pdir / f"{cname(o)}.npy"
        if dst.exists() or not f.exists():
            continue
        with np.load(f) as z:
            ink = np.zeros((SIDE,) * 3, np.float16)
            if "values" in z.files:
                m = np.unpackbits(z["mask_bits"]).astype(bool).reshape(SIDE, SIDE, SIDE)
                ink[m] = z["values"]
        np.save(dst, ink)


# ---------- stage 3: recto-stos (argus-v3, step 4, flip TTA, MPS) ----------
def read_cube(o):
    import zarr
    check(f"PHerc0841_{VOL_ID}", o[0], o[0] + SIDE)
    a = zarr.open_array(str(ZARR / "0"), mode="r")
    return np.asarray(a[o[0]:o[0] + SIDE, o[1]:o[1] + SIDE, o[2]:o[2] + SIDE], dtype=np.uint8)


def run_recto():
    import torch
    from recto_stos import crop_recto_bridge as crb
    from recto_stos import bridge_distill_3d as bd3
    umb = crb.UmbilicusCurve.load(REPOS / "vesuvius-3d-recto-stos/configs/umbilicus/PHerc0841__20250821151531.json")
    readers, _, _ = bd3.load_teacher_25d_readers(["argus-v3"], cache_dir=ROOT / "weights/readers",
                                                 device="mps", allow_partial_fallback=False)
    pdir = RUN / "probs" / "recto"
    pdir.mkdir(parents=True, exist_ok=True)
    os_ = origins()
    n = len(os_)
    done0 = sum((pdir / f"{cname(o)}.npy").exists() for o in os_)
    t0, done, times = time.time(), done0, []
    for i, o in enumerate(os_, 1):
        dst = pdir / f"{cname(o)}.npy"
        if dst.exists():
            continue
        progress(3, "recto-stos", i, n, done, t0, done0)
        ct = read_cube(o)
        t1 = time.time()
        res = bd3.infer_multiaxis_poisson_crop_bridge_3d(
            ct, crop_origin_zyx=o, voxel_um=VOX_UM, umbilicus=umb, reader_models=readers, reader_weights=None,
            foliation_step_vox=4.0, foliation_axes="auto", depth_offsets=(0.0,), leaf_batch_size=16,
            tta_flips=True, device="mps")
        torch.mps.synchronize()
        np.save(dst, np.asarray(res.prob_dhw, dtype=np.float16))
        times.append(time.time() - t1)
        done += 1
        with open(RUN / "recto_timing.csv", "a") as f:
            f.write(f"{cname(o)},{times[-1]:.1f}\n")
        if done % 10 == 0:
            torch.mps.empty_cache()


# ---------- stage 4: score, unblended and Hann-blended, one scorer ----------
def auc(pos, neg):
    from scipy.stats import rankdata
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def hann(loc):
    w = np.sin(np.pi * (loc + 0.5) / SIDE) ** 2
    return w.prod(-1)


def score():
    from scipy import ndimage
    pts = dict(np.load(ROOT / "runs/2026-12-16-5cube/points.npz"))
    zyx, ink, seg = pts["zyx"].astype(np.float64), pts["ink"].astype(bool), pts["seg"]
    os_ = origins()
    centre = zyx[:, 4]
    res, csv = {}, ["pipeline,cube,points,ink_frac,auc_band_max"]
    for name in ("incrop", "recto"):
        pdir = RUN / "probs" / name
        npt = len(zyx)
        wsum = np.zeros(npt); vsum = np.zeros((npt, 9)); best_w = np.full(npt, -1.0)
        best_v = np.zeros((npt, 9)); owner = np.full(npt, -1)
        for ci, o in enumerate(os_):
            progress(4, f"score-{name}", ci + 1, len(os_), ci, time.time(), ci)
            f = pdir / f"{cname(o)}.npy"
            if not f.exists():
                continue
            o_ = np.array(o)
            inside = np.all((zyx >= o_) & (zyx <= o_ + SIDE - 1), axis=(1, 2))
            if not inside.any():
                continue
            vol = np.load(f).astype(np.float32)
            loc = zyx[inside] - o_
            v = ndimage.map_coordinates(vol, loc.reshape(-1, 3).T, order=1, mode="nearest").reshape(loc.shape[:2])
            w = hann(centre[inside] - o_)
            idx = np.where(inside)[0]
            wsum[idx] += w; vsum[idx] += w[:, None] * v
            better = w > best_w[idx]
            best_w[idx[better]] = w[better]; best_v[idx[better]] = v[better]; owner[idx[better]] = ci
        cov = owner >= 0
        blended = (vsum[cov] / np.maximum(wsum[cov], 1e-9)[:, None]).max(1)
        single = best_v[cov].max(1)
        lab, sg = ink[cov], seg[cov]

        def segmean(b):
            vals = [auc(b[(sg == s) & lab], b[(sg == s) & ~lab]) for s in np.unique(sg)
                    if ((sg == s) & lab).sum() >= 20 and ((sg == s) & ~lab).sum() >= 20]
            return float(np.nanmean(vals)) if vals else float("nan")

        per = []
        for ci, o in enumerate(os_):
            m = owner[cov] == ci
            if (lab[m]).sum() >= 20 and (~lab[m]).sum() >= 20:
                a = auc(single[m & lab], single[m & ~lab])
                per.append(a)
                csv.append(f"{name},{cname(o)},{int(m.sum())},{lab[m].mean():.3f},{a:.4f}")
        t = {}
        if name == "recto" and (RUN / "recto_timing.csv").exists():
            s = [float(l.split(",")[1]) for l in (RUN / "recto_timing.csv").read_text().split()]
            t = {"s_per_cube": round(float(np.mean(s)), 1)}
        res[name] = {"points_covered": int(cov.sum()), "of_points": int(len(zyx)),
                     "pooled_auc_unblended": round(auc(single[lab], single[~lab]), 4),
                     "pooled_auc_blended": round(auc(blended[lab], blended[~lab]), 4),
                     "segmean_auc_unblended": round(segmean(single), 4),
                     "segmean_auc_blended": round(segmean(blended), 4),
                     "per_cube_auc": {"n": len(per), "mean": round(float(np.mean(per)), 4),
                                      "min": round(float(np.min(per)), 4), "p10": round(float(np.percentile(per, 10)), 4),
                                      "median": round(float(np.median(per)), 4), "max": round(float(np.max(per)), 4),
                                      "below_0.5": int(np.sum(np.array(per) < 0.5))}, **t}
    (RUN / "per_cube.csv").write_text("\n".join(csv) + "\n")
    (RUN / "scores.json").write_text(json.dumps(res, indent=1))
    lines = ["# Full PHerc0841 benchmark (219 incrop cubes), 2026-12-16, M5 MPS", "",
             "Scorer: villa PR #2877 points (60,213), band max -4..+4 along the normal, Mann-Whitney AUC.",
             "Unblended = each point read from the cube where it sits most centrally. Blended = Hann-weighted average",
             "of every cube covering the point (allowed by the prize rules).", "",
             "| Pipeline | Points covered | AUC unblended | AUC blended | Seg-mean blended | Per-cube mean (min..max, <0.5) |",
             "|---|---|---|---|---|---|"]
    for k, r in res.items():
        p = r["per_cube_auc"]
        lines.append(f"| {k} | {r['points_covered']}/{r['of_points']} | {r['pooled_auc_unblended']} | "
                     f"{r['pooled_auc_blended']} | {r['segmean_auc_blended']} | {p['mean']} ({p['min']}..{p['max']}, "
                     f"{p['below_0.5']} cubes) |")
    lines += ["", "Published: incrop 0.86 (own strip benchmark), recto-stos 0.8117 (PR #2877, all points, A100)."]
    (RUN / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    RUN.mkdir(parents=True, exist_ok=True)
    try:
        mirror()
        run_incrop()
        run_recto()
        score()
        PROG.write_text("DONE\n")
    except Exception as e:
        traceback.print_exc()
        PROG.write_text(f"FAILED {type(e).__name__}: {str(e)[:200]}\n")
        sys.exit(1)
