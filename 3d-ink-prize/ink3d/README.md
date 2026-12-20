# ink3d

Crop-local 3D ink detection for Herculaneum scroll CT, our entry for the Vesuvius Challenge 3D Ink Detection Prize.

## What it does

The scan is processed in 256^3 crops. For each crop the code finds the papyrus sheets (mean of the m7 surface model and the atlas-mini-h surface band, cutoff 0.35, sheet normals from the atlas, winding direction from the umbilicus), flattens each sheet, zooms it in plane so the reader sees 7.937 um pixels (1.18x on a 9.366 um scan, 1.0885x on 8.64 um), and reads ink with argus-v3 (horizontal-flip averaging, median/MAD normalisation). The ink is written back onto that sheet only. Crops start on a stride of 128 voxels and are blended with a 3D Hann window. A crop uses nothing outside itself except the umbilicus file. All settings are fixed in code; there are no tuning flags. The zoom follows the scan's voxel size (below).

## Install

Python 3.11 or newer (the frozen results were produced on Python 3.14.5, macOS arm64). Dependencies in `pyproject.toml` are lower bounds (the exact versions of the frozen run are listed there in a comment).

    cd 3d-ink-prize/ink3d
    pip install -e .
    pip install -e ".[remote]"    # only if --volume is an http(s) URL (adds fsspec)
    pip install -e ".[cuda]"      # optional, adds triton for fused kernels on NVIDIA GPUs

## Usage

    ink3d preflight --volume <OME-Zarr folder or URL> [--umbilicus <file>] [region flags]
    ink3d predict --volume <OME-Zarr folder or URL> --umbilicus <file> --out <out.zarr> [options]
    ink3d umbilicus --volume <OME-Zarr folder or URL> --out <umbilicus.json>   (scans without an official one)
    ink3d fetch-weights

Flags of `predict`:

| Flag | Meaning |
|---|---|
| `--volume` | required. OME-Zarr scan (v2 or v3), local folder or URL: the group (preferred) or one level array. uint8 is used as is; other types get a validated conversion (Data types below). |
| `--umbilicus` | required, level-0 voxel coordinates. The scroll centre is taken per z slice; if the region leaves the file's z range a loud warning is printed and the end point is held. JSON (`{"centre_yx": [y, x]}`, `{"points_zyx": [...]}`, `{"points_xyz": [...]}`, `control_points`, or a list of `[z,y,x]` or `{"z","y","x"}`) or a text/CSV file with z, y, x per line. |
| `--out` | required. Output folder; rerunning with the same folder resumes. |
| `--z-start`, `--z-end` | z range in voxels of the level read, end exclusive. Default: whole volume (refused on a judged scan, see Reserved regions). |
| `--y-start`, `--y-end`, `--x-start`, `--x-end` | optional y and x limits. Default: whole plane. |
| `--level` | `auto` (default): the pyramid level whose voxel size is in 7.5-9.765 um (a 256-voxel crop may not exceed 2.5 mm, so coarser levels are refused), nearest 9.366 um. A number picks that level, but a level outside 7.5-9.765 um is refused with the list of levels and their sizes. |
| `--voxel-um` | level-0 voxel size in um. Default: from the scan metadata (OME-Zarr scale with a micrometer unit, then the volume name such as `-8.640um-`, then `metadata.json` samplePixelSize); if none is found, the run stops and asks for it. It sets the reader zoom. |
| `--intensity-window LO HI` | non-uint8 scans only: map LO..HI linearly onto 17..182 (see Data types). |
| `--i-am-the-judge` | allow the reserved top third of the 13 judged scans. For the prize judges only. |
| `--device` | `auto` (default), `cuda`, `mps` or `cpu`. |
| `--precision` | `auto` (default: fp16 on CUDA and MPS, fp32 on CPU), `fp32` (reference output), `fp16`, `bf16` (autocast around the model forwards only) or `tf32` (CUDA only). Part of the crop cache key. |

Whole volume:

    ink3d predict --volume /data/PHerc0841.zarr --umbilicus umbilicus.json --out ink.zarr

z-ROI (z 4000 to 4512 here; a region must be at least 256 voxels long on each axis):

    ink3d predict --volume /data/PHerc0841.zarr --umbilicus umbilicus.json \
        --z-start 4000 --z-end 4512 --out ink_roi.zarr

Judges, on a reserved region of a judged scan (the 8.64 um zoom and the level are picked from the metadata):

    ink3d preflight --volume https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr \
        --umbilicus PHerc1447_umbilicus.json --z-start 16384 --z-end 16896 --i-am-the-judge
    ink3d predict  (same flags) --out ink_1447.zarr

Tiling: 256^3 crops on a stride of 128 anchored at voxel 0 of the scan, plus one crop flush with each far edge of the region.

Output: an OME-Zarr v2 group. Array `0` is float32, same shape and coordinates as the scan, chunks 128^3, Blosc zstd. Values are ink probability 0..1 on recto-surface voxels and 0 elsewhere (no sheet, or outside the requested region). All-zero chunks are not written. Per-crop results are also kept in `<out>/crops/` (`cube_Z_Y_X.npz`) and a timing log in `<out>/crops.log`.

Resume: a crop whose file is already complete and carries the same cache key (weights + settings, see Scan checks) is skipped on rerun, and files are written atomically, so an interrupted run can be restarted with the same command. The blending step is run again at the end.

Empty crops: a crop that is all zeros is saved as an empty result without loading the models or touching the GPU.

## Scan checks (zoom, level, data types, reserved regions, umbilicus, cache)

Run `ink3d preflight` first. It reads metadata plus six 128^3 blocks from the legal part of the region (no GPU) and prints the levels and their voxel sizes, the level it would use, the zoom, the reserved-region check, the umbilicus z coverage, nonzero-voxel percentiles next to PHerc0841's (17/90/182), the intensity rule, the crop count and a runtime estimate at 33 s (M5) and an estimated 17 s (A100) per crop (large runs; see Hardware and speed).

- **Zoom.** `scale = 1.18 * voxel_um / 9.366`, so the reader always sees 9.366 / 1.18 = 7.937 um per pixel, the pixel size tuned on PHerc0841. On PHerc0841 this is exactly 1.18 (outputs identical to the frozen runs); 9.362 um scans get 1.1795 (the same 453-pixel grid); 8.64 um scans get 1.0885. We did not use `voxel_um / 7.9`: at 9.366 um it gives 1.1856, a 455-pixel grid instead of 453, which changes the frozen output. The zoom and its source are printed and stored in the output `.zattrs` under `ink3d`.
- **Level.** Chosen by physical voxel size, never by index alone (see `--level`). Region flags are in voxels of the level read; the reserved check converts them to level 0.
- **Data types.** uint8 is passed through untouched (all 13 judged scans are uint8). For other types the rule is fitted on the legal sample and never a blind cast: integer data whose values are all <= 255 is cast exactly; uint16 data that is all multiples of 257 is divided by 257, all multiples of 256 is shifted right 8 (both exact inverses of uint8 expansions); anything else (uint16 or float) is mapped linearly so the sample's nonzero p1 and p99 land on PHerc0841's uint8 p1 and p99 (17 and 182), 0 stays 0 (masked background) and other values are clipped to 1..255. The fit is rejected if the sample's median then lands more than 25 grey levels from PHerc0841's 90 (the histogram shape is too different); `--intensity-window LO HI` overrides it.
- **Reserved regions.** The CLI knows the 13 judged scans (by the 14-digit volume id in the path or URL, or by the exact level-0 shape, so a renamed copy is still recognised) and refuses any region that reaches the reserved top third (z >= floor(2Z/3)) or any other scan of those scrolls, and says the largest legal `--z-end`. The judges must run on exactly those regions, so `--i-am-the-judge` lifts the refusal; it prints a banner and is recorded in the output metadata. `preflight` only reads blocks that end below the reserved start.
- **Umbilicus.** The centre is interpolated per z slice of each crop (the earlier code used one centre at the crop's middle z). A constant `centre_yx` gives the same numbers as before. Outside the file's z range the end point is held, and the run prints how many z slices of the region that affects. For a scan with no official umbilicus, `ink3d umbilicus` estimates one from whole low-res (16x) z slices that lie entirely below the reserved start (byte-range reads, no reserved voxel downloaded): per slice it picks the point the sheet normals converge on, smooths the picks in z and extrapolates into the unread z range by decaying to the mean centre. Against the 8 official files: mean 442 voxels (max 1,450) where it read, mean 878 (max 2,023) in the extrapolated reserved z.
- **Crop cache.** Each crop file stores a key: sha256 of the pinned weight digests, every setting that changes a crop (zoom, band cutoff, layers, level, intensity rule, umbilicus file, version). A rerun skips a crop only if its key matches; otherwise it is recomputed (and the run says how many). `<out>/crops/settings.json` holds the key and its inputs. Crop files written before this change have no key and are recomputed.

## Official run
The official judged run uses fp16 on CUDA, with the same settings on every scan:

    ink3d predict --volume <scan.zarr> --umbilicus <umbilicus file> --out ink.zarr --device cuda --precision fp16

`--precision fp32` is available and gives output identical to the earlier fp32-only code (max difference <= 1e-6).
Voxel sizes above 9.765 um are refused (a 256-voxel crop may not exceed 2.5 mm); there is no crop-shrinking option.

## Weights

On first use (`ink3d predict`, or `ink3d fetch-weights` ahead of time) about 1.5 GB is downloaded into `$INK3D_WEIGHTS` (default `~/.cache/ink3d`) from pinned Hugging Face revisions, and each file is checked by sha256 before use. The files are atlas-mini-h (MIT), the DINOvol backbone under it, the m7 surface model (Apache-2.0) and argus-v3 (MIT). Nothing is trained or changed by us. Sources, hashes, licenses and the vendored code list are in [../WEIGHTS.md](../WEIGHTS.md).

## Hardware and speed

About 33 s per 256^3 crop on an Apple M5 (MPS) in a large run (56 s before the 12/19 speed changes): neighbouring crops reuse the atlas windows they share (exact; `--cache-gb`, default 8, about 10 of 27 windows recomputed per crop), all-zero m7 windows are computed once, and crops a pyramid level 8x coarser shows empty are not read (`--no-lowres-skip` to turn off). The output is unchanged (PHerc0841: max abs diff 3e-7, identical masks). Before those changes, on CUDA a free Colab Tesla T4 (Python 3.13, torch 2.14.1+cu130) took about 75 s per crop (the first crop about 155 s, with model loading and reading the scan over http). With `--precision fp32` every model runs in full fp32 on every device (no bf16/fp16 autocast, TF32 off on CUDA), so CUDA matches MPS: on the 2-cube test the sheet counts are identical, 99.9998% of ink voxels are shared, correlation 0.999997, mean abs difference 2e-5.

The default since 12/19 is fp16 on CUDA and MPS (about 18.5 s per crop on the M5, 1.8x faster): on labelled PHerc0841 (sheet 213127) cl-F1@6 0.2420 fp32 vs 0.2362 fp16, AUC 0.7932 vs 0.7937. A100 fp16 is estimated at 4 to 9 s per crop from the fp32 estimate and tensor-core assumptions, not measured. Use `--precision fp32` to reproduce the scored results.

## Verification

`compare_frozen.py` compares ink3d per-crop outputs with the frozen research pipeline outputs:

    python compare_frozen.py <ink3d out folder> <z,y,x> [<z,y,x> ...]

It prints sheet counts, ink voxel counts, maximum absolute difference and correlation per cube. On 2 PHerc0841 cubes (12/19, after the MPS m7 repeat-until-agree fix) cube 14080_3328_3840 matches the frozen output to 3e-7 with an identical mask, and cube 14080_3200_3840 differs in 63 of 5.4 million ink voxels, most likely a bad m7 pass in the frozen research run (m7 on MPS was occasionally wrong before the fix; ink3d now reruns each m7 window on MPS until two passes agree bit for bit). The script reads the frozen outputs from `~/vesuvius-3d-ink/runs/m7/out_avg35argus118/cubes`, which is not part of this package.

## Results

PHerc0841, PR #2877 scorer (band max -4..+4). On the 219 cubes we ran (incrop's crop origins, covering 25,072 of the 60,213 benchmark points, 42%): 3-segment mean AUC 0.7815, pooled AUC 0.849, mean per-cube AUC 0.772. The 3-segment mean is the statistic recto-stos publishes (0.8117 on all points); our pooled 0.849 is not comparable with it. On the 20-cube test set (also used to choose the settings, so a selected number): pooled AUC 0.874, per-cube AUC 0.780. See ../WRITEUP.md for the like-for-like tables and known issues.

## Credits

- stos (ScrollPrize/villa)
- vesuvius-3d-recto-stos (ericnyt)
- incrop-3d-ink (Grudgeboy)
- Lift9 (andreBurnt)
- argus-v3 (ruiconte)
- reader-v3 (domenicor046)
- m7 surface model
- DINOvol

Vendored code and its licenses are listed in WEIGHTS.md and kept in `src/ink3d/_vendor/LICENSES/`.

## License

MIT for our code.
