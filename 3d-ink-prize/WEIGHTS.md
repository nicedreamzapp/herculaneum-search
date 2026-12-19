# Weights used by ink3d

All files are downloaded once by `ink3d fetch-weights` (or on the first `ink3d predict`) into `$INK3D_WEIGHTS`
(default `~/.cache/ink3d`), from pinned Hugging Face revisions, and checked by sha256 before use. About 1.5 GB is
downloaded. No weights are trained or changed by us; the same files and settings are used for every scroll.

| File | Role | Source (pinned revision) | sha256 | License |
|---|---|---|---|---|
| `atlas-mini-h.safetensors` (103 MB) | recto surface band + normals (decoder and last backbone blocks) | https://huggingface.co/AlexSychovUN/atlas-mini-h-allowed/resolve/0a1df90a37f9c93fb75cebde00498dd961ba8b25/atlas-mini-h.safetensors | d08057e3e56edddb9e074e906c6e3e8c666eb333bdb0698c87c338f118b91926 | MIT (model card) |
| `dinovol_teacher_backbone.pt` (256 MB, extracted) | DINOvol backbone under atlas-mini-h; only the teacher backbone tensors are range-read from the 2.6 GB checkpoint, no pickle code runs | https://huggingface.co/scrollprize/g256_compassrope_qknorm_step_781000/resolve/b84d07080a77ae12a76df6bd3e5a46a6e302b0ae/g256_compass_qknorm_checkpoint_step_781000.pt | tensor digest e18b358fdefa82ac1940ced74c8487f281099f667bed4872d9105856e918f116 (names, dtypes, shapes, values) | Vesuvius Challenge (scrollprize) release; the model card has no license tag; the code that defines it (ScrollPrize/villa dinovol) is MIT |
| `m7/fold_0/checkpoint_best.pth` (820 MB) | m7 surface model (nnU-Net v2 ResEnc-L 3d_fullres, 1st place Kaggle Surface Detection); only `network_weights` are kept, saved as `m7/m7_network.safetensors` | https://huggingface.co/scrollprize/surface_m7_nnunet/resolve/cd83ccf7e1d58b70bd9074a9a7e158cd2c894f20/fold_0/checkpoint_best.pth | 17465b77591b794638e671f1a9f79c4cf1e79821f302e6fc235e3725e5da7d7e | Apache-2.0 |
| `m7/plans.json` (11 KB) | m7 architecture and CT normalization | https://huggingface.co/scrollprize/surface_m7_nnunet/resolve/cd83ccf7e1d58b70bd9074a9a7e158cd2c894f20/plans.json | 5358b6973982815b727384d8ed3d6ef86db047c07ff00d85f8ae390f07c49fbc | Apache-2.0 |
| `argus-v3.pth` (273 MB) | 2.5D ink reader (17 layers) | https://huggingface.co/ruiconte/argus-v3/resolve/dc8eaad65adda3722a8c57d93fb5cb98811e845b/argus-v3.pth | 2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3 | MIT |

## Vendored code (in `ink3d/src/ink3d/`, licenses in `_vendor/LICENSES/`)

| Code | From | License |
|---|---|---|
| `pipeline.py` surface/sheet/splat functions | Grudgeboy/incrop-3d-ink `incrop_3d_ink.py` @ 1d6c2bb2 (copied unchanged) | MIT |
| `weights.py` range-read backbone extraction | incrop-3d-ink `fetch_weights.py` @ 1d6c2bb2 | MIT |
| `argus.py` reader network + robust-MAD normalization | ericnyt/vesuvius-3d-recto-stos `crop_recto_bridge.py` @ c322b77e | MIT |
| `_vendor/atlas_mini_h.py`, `_vendor/triton_kernels.py`, `_vendor/dinovol_2/` | ScrollPrize/villa @ f182f60b (import path changed; `atlas_mini_h.py` runs fp32 instead of bf16 autocast and prefers the fp32 "efficient" attention kernel) | MIT |
