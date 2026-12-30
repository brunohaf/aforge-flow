# Improvements plan

Status (2026-12-30): the simplification is finished on `chore/pruning`. Phase 1 is done locally except
for the Dependabot PRs. Next: phase 2.1.

Goal: point aforge at a set of images and get clean cutouts in high-quality WebP, for free, using
dependencies and model licenses we can stand behind.

Work in order. Phases 1 and 2 fix existing defects, phase 3 decides the models, phase 4 adds the
new feature.

## Phase 1: Dependencies

- [x] Update pillow to 13, transformers to 5.27, setuptools, certifi and filelock. Pillow 13 needed
      rembg 2.0.91.
- [x] Turn off transformers' hub kernels (`use_kernels=False`). Since 5.25 it downloads unpinned code
      from the Hub at load time, and that broke Qwen2.5-VL.
- [x] Ignore CVE-2026-137940 in `security.yml`: it has no fix and needs `ImageMath`, which no installed
      package uses. Remove the ignore when Pillow fixes it.
- [ ] Triage the Dependabot PRs. The simplification makes #9 (fastapi), #17 (pydantic) and #23
      (frontend) obsolete, and this phase covers #8 (pillow) and #20 (ML stack).
- [ ] After merging, apply the branch ruleset again (see `CONTRIBUTING.md`). Until then it waits for the
      removed `analyze (javascript-typescript)` check and blocks every PR.

On Python 3.12 and newer, the lock file picks a beta of numba (0.63.0b1). Python 3.11, which the project
uses, gets a stable one.

## Phase 2: Output quality

### 2.1 Preserve soft alpha

`alpha_sharpening` defaults to `0.5`, which makes alpha at or below 25% transparent and at or
above 75% opaque (`sharpen_alpha` in `src/aforge_flow/background.py`). This
damages ghosts, smoke and fine hair.

- [ ] Choose the default by category: off or low for `spirit` and `portrait`, current value
      elsewhere. An explicit user value must still win.
- [ ] Test that a soft alpha gradient survives for `spirit`.

### 2.2 Fix WebP encoding

In `_optimize_image` (`src/aforge_flow/optimize.py`), `image.save()` gets no WebP `method`, and
`lossless` writes lossy quality 95.

- [ ] Set `method` for WebP.
- [ ] Make `--compression lossless` produce real lossless WebP. Files will be larger, so note the
      behavior change in `CHANGELOG.md`.
- [ ] Update the Compression section in `README.md`.
- [ ] Test that visible pixels and alpha survive a lossless WebP round trip.

### 2.3 State model licenses

Decided 2026-12-30: the output will never be used commercially, so RMBG-2.0 (CC BY-NC 4.0) can stay
the default. Other users of this MIT repo still need to know that commercial use requires an
agreement with BRIA.

- [x] Add the RMBG-2.0 license to the README models section and a note beside the MIT license.
- [ ] Add the licenses of the BiRefNet and ISNet models.

Verify: `make check` passes, and before/after cutouts of a ghost, a hair-heavy portrait and an item
look right on both light and dark backgrounds.

## Phase 3: Model comparison

Build a set of about 30 images we have rights to, covering creatures, items, vehicles, portraits, spirits
and busy backgrounds. Record quality, time per image and peak VRAM. Machines: RTX 3060
(12 GB VRAM, 32 GB RAM) and RTX 4070 Laptop (8 GB).

### Background removal

| Candidate | License | Integration |
|---|---|---|
| `bria-rmbg` (baseline) | CC BY-NC 4.0 | Current default |
| `birefnet-general` | MIT | Already in `REMBG_MODELS` |
| `birefnet-dynamic` | Check the model card | In upstream rembg; may need an upgrade |
| `ben3` | MIT + DINOv3 License | In upstream rembg; may need an upgrade |
| `BiRefNet_HR-matting` | MIT | New adapter; 2048px, may not fit in 8 GB |
| `BiRefNet-V2-DIS5K` | MIT + DINOv3 License | New adapter; ONNX available, about 1.8 GiB at 1024px. Test for `item` |
| RMBG-3.0 | CC BY-NC 4.0 | Gated. 28.5 GiB peak; needs quantization or offloading on 12 GB |

Sources: [RMBG-3.0 model card](https://huggingface.co/briaai/RMBG-3.0),
[BiRefNet-V2 repo](https://github.com/ZhengPeng7/BiRefNet-V2). Their quality scores are self-reported,
and BiRefNet-V2 has no general-use or matting weights yet.

- [ ] Compare the candidates that rembg supports first.
- [ ] Build the `BiRefNet_HR-matting` adapter only if those fail on hair or translucency. Its
      Transformers route needs `trust_remote_code=True`, so pin and review the revision.
- [ ] Compare `BiRefNet-V2-DIS5K` with `birefnet-dis` and `bria-rmbg` on items and vehicles.
- [ ] Try RMBG-3.0 on the RTX 3060. First accept the terms of
      [RMBG-3.0](https://huggingface.co/briaai/RMBG-3.0) and
      [Fibo-2.0-dev](https://huggingface.co/briaai/Fibo-2.0-dev) and run `hf auth login`. The transformer
      is 16.2 GB and the Fibo text encoder 8.9 GB, so it needs 4-bit or 8-bit weights or CPU offloading
      (untested). It runs on diffusers (`BriaFibo2Pipeline`), a new dependency.
- [ ] Consider the paid RMBG-3.0 API only if the local models fail on our images. The API is paid and uploads the
      artwork, so it would be opt-in and never a default.
- [ ] Update `REMBG_MODELS` and `MODEL_BY_CATEGORY` with the winners.

### Naming and classification

Qwen names files and resolves uncertain classifications. It does not remove backgrounds.

- [ ] Compare Qwen2.5-VL-3B (baseline) with Qwen3-VL-4B-Instruct and Qwen3.5-4B, both Apache-2.0.
- [ ] Check 4-bit loading on Windows: the `classify` extra installs `bitsandbytes` only on Linux,
      and a 4B model in fp16 probably will not fit in 8 GB.
- [ ] For Qwen3.5, disable thinking; captions are capped at 24 new tokens.
- [ ] Pin the chosen model in `HF_REVISIONS`.

Verify: results are recorded, and a default changes only if the new model is visibly better or has
a license we need.

## Phase 4: Image fetching

Add `aforge fetch`: read a text file of image URLs we have rights to and download them into the
input folder. The existing `process` command then does the cutout and WebP conversion.

- [ ] Accept HTTPS only, and reject private and loopback addresses, including after redirects.
- [ ] Enforce a timeout, a size limit and image validation.
- [ ] Skip files already downloaded, and report failures without stopping the batch.
- [ ] Test success, redirect, oversized, non-image and repeated downloads.

Verify: `aforge fetch` followed by `aforge process` turns a URL list into transparent WebP files,
and a second run downloads nothing.

### Pinterest: blocked

Do not build this without Pinterest's permission. Its
[developer guidelines](https://policy.pinterest.com/en/developer-guidelines) say apps "may not store
any information accessed through" the API, and they prohibit unauthorized scraping. Downloading pins
to disk appears to break the first rule. Artists may also hold copyright in the pinned images.

If permission is granted:

- `GET /v5/boards/{board_id}/pins` lists boards the account owns or group boards shared with it.
- It needs the `boards:read` and `pins:read` scopes.
- The largest documented pin image is `1200x`, not the original.
- OAuth access tokens last 30 days, so automation needs the refresh-token flow. A single token in an
  env var will expire.

## Open decisions

1. Should doubtful cutouts be flagged for manual review? No model is perfect on every image. Decide
   after phase 3 shows how often they fail.
2. Is it worth asking Pinterest for permission, or is a URL list enough?

## Not planned yet

- `fix/gpu-acceleration` has two features that are not on this branch: MP4 encoding with `h264_nvenc`,
  and keeping the original when the encode is larger. Port them or drop them.
- Interrupted FFmpeg runs leave a partial file that the next run skips as done.
- When the output folder is inside the input folder, a second run also processes earlier output.
- Release binary: a tag-triggered build that attaches one `aforge` executable per OS (Windows and Linux
  x64) with checksums to the GitHub release. On first run it installs its own environment and models, and
  falls back to the CPU. Not researched. A bundle with CUDA PyTorch is probably too large for a release
  asset, so start by checking a small launcher that sets up the locked uv environment. FFmpeg must be
  on `PATH` or downloaded, and the version comes from package metadata, which a frozen build must include.
