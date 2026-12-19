# ink3d

Crop-local 3D ink detection for Herculaneum scroll CT, our entry for the Vesuvius Challenge 3D Ink Detection Prize.

## What it does

The scan is processed in 256^3 crops. For each crop the code finds the papyrus sheets (mean of the m7 surface model and the atlas-mini-h surface band, cutoff 0.35, sheet normals from the atlas, winding direction from the umbilicus), flattens each sheet, zooms it 1.18x in plane, and reads ink with argus-v3 (horizontal-flip averaging, median/MAD normalisation). The ink is written back onto that sheet only. Crops start on a stride of 128 voxels and are blended with a 3D Hann window. A crop uses nothing outside itself except the umbilicus file. All settings are fixed in code; there are no tuning flags.

## Install

Python 3.11 or newer (the frozen results were produced on Python 3.14.5, macOS arm64). Dependencies in `pyproject.toml` are lower bounds (the exact versions of the frozen run are listed there in a comment).

    cd 3d-ink-prize/ink3d
    pip install -e .
    pip install -e ".[remote]"    # only if --volume is an http(s) URL (adds fsspec)
    pip install -e ".[cuda]"      # optional, adds triton for fused kernels on NVIDIA GPUs

## Usage

    ink3d predict --volume <OME-Zarr folder or URL> --umbilicus <file> --out <out.zarr> [options]
    ink3d fetch-weights

Flags of `predict`:

| Flag | Meaning |
|---|---|
| `--volume` | required. OME-Zarr scan (v2 or v3), local folder or URL. Must be uint8. |
| `--umbilicus` | required. JSON (`{"centre_yx": [y, x]}`, `{"points_zyx": [...]}`, `{"points_xyz": [...]}`, `control_points`, or a list of `[z,y,x]` or `{"z","y","x"}`) or a text/CSV file with z, y, x per line. |
| `--out` | required. Output folder; rerunning with the same folder resumes. |
| `--z-start`, `--z-end` | z range, end exclusive. Default: whole volume. |
| `--y-start`, `--y-end`, `--x-start`, `--x-end` | optional y and x limits. Default: whole plane. |
| `--level` | pyramid level to read (the one nearest 8-9.4 um). Default `0`. |
| `--voxel-um` | written to the output metadata only; it does not change the 1.18x zoom, which is tuned for 9.37 um scans (see Known issues in ../WRITEUP.md). |
| `--device` | `auto` (default), `cuda`, `mps` or `cpu`. |

Whole volume:

    ink3d predict --volume /data/PHerc0841.zarr --umbilicus umbilicus.json --out ink.zarr

z-ROI (z 4000 to 4512 here; a region must be at least 256 voxels long on each axis):

    ink3d predict --volume /data/PHerc0841.zarr --umbilicus umbilicus.json \
        --z-start 4000 --z-end 4512 --out ink_roi.zarr

Tiling: 256^3 crops on a stride of 128 anchored at voxel 0 of the scan, plus one crop flush with each far edge of the region.

Output: an OME-Zarr v2 group. Array `0` is float32, same shape and coordinates as the scan, chunks 128^3, Blosc zstd. Values are ink probability 0..1 on recto-surface voxels and 0 elsewhere (no sheet, or outside the requested region). All-zero chunks are not written. Per-crop results are also kept in `<out>/crops/` (`cube_Z_Y_X.npz`) and a timing log in `<out>/crops.log`.

Resume: a crop whose file is already complete is skipped on rerun, and files are written atomically, so an interrupted run can be restarted with the same command. The blending step is run again at the end.

Empty crops: a crop that is all zeros is saved as an empty result without loading the models or touching the GPU.

## Weights

On first use (`ink3d predict`, or `ink3d fetch-weights` ahead of time) about 1.5 GB is downloaded into `$INK3D_WEIGHTS` (default `~/.cache/ink3d`) from pinned Hugging Face revisions, and each file is checked by sha256 before use. The files are atlas-mini-h (MIT), the DINOvol backbone under it, the m7 surface model (Apache-2.0) and argus-v3 (MIT). Nothing is trained or changed by us. Sources, hashes, licenses and the vendored code list are in [../WEIGHTS.md](../WEIGHTS.md).

## Hardware and speed

About 54 s per 256^3 crop on an Apple M5 (MPS). Tested on CUDA: a free Colab Tesla T4 (Python 3.13, torch 2.14.1+cu130) takes about 75 s per crop (the first crop about 155 s, with model loading and reading the scan over http). Every model runs in full fp32 on every device (no bf16/fp16 autocast, TF32 off on CUDA), so CUDA matches MPS: on the 2-cube test the sheet counts are identical, 99.9998% of ink voxels are shared, correlation 0.999997, mean abs difference 2e-5.

## Verification

`compare_frozen.py` compares ink3d per-crop outputs with the frozen research pipeline outputs:

    python compare_frozen.py <ink3d out folder> <z,y,x> [<z,y,x> ...]

It prints sheet counts, ink voxel counts, maximum absolute difference and correlation per cube. On 2 PHerc0841 cubes the outputs matched the frozen pipeline to 3e-7. The script reads the frozen outputs from `~/vesuvius-3d-ink/runs/m7/out_avg35argus118/cubes`, which is not part of this package.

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
