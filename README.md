<p align="center">
  <img src="docs/assets/aforge-flow-logo.png" alt="aforge-flow logo" width="220">
</p>

<h1 align="center">aforge-flow</h1>

<p align="center">
  <b>GPU-accelerated artwork pipeline: category-aware background removal, optimization,
  meaningful names and zero-shot classification.</b><br>
  Built for tabletop RPG / VTT art libraries, and useful for any batch of web assets.
</p>

<p align="center">
  <a href="https://github.com/brunohaf/aforge-flow/actions/workflows/ci.yml"><img src="https://github.com/brunohaf/aforge-flow/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+"></a>
  <a href="https://docs.astral.sh/uv/"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json" alt="uv"></a>
  <img src="https://img.shields.io/badge/CUDA-optional-76B900.svg?logo=nvidia&logoColor=white" alt="CUDA optional">
  <img src="https://img.shields.io/badge/status-alpha-orange.svg" alt="Status: alpha">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
</p>

<p align="center">
  <a href="#installation">Installation</a> •
  <a href="#usage">Usage</a> •
  <a href="#background-removal-models">Models</a> •
  <a href="#classification">Classification</a> •
  <a href="#development">Development</a>
</p>

## Features

- **Background removal** with a segmentation model picked by subject: BRIA RMBG-2.0 for figures,
  BiRefNet-DIS for single objects, BiRefNet-Portrait for faces and hair.
- **Optimization** of images to WebP, PNG or JPEG, and of video to WebM, MP4 or MKV.
- **Renaming** that keeps meaningful names (`Brain in a Jar.png` becomes `brain-jar-1.png`) and asks
  Qwen2.5-VL about the rest, such as numeric IDs and hashes.
- **Classification** into the 14 D&D creature types with SigLIP 2, from the image content alone.

Every command reads the input folder recursively and mirrors its structure in the output folder. It
processes byte-identical files once and skips outputs that already exist. One bad file does not stop
the rest, but the exit code is then 1.

## Installation

| Tool                                                          | Needed for                                              |
| ------------------------------------------------------------- | ------------------------------------------------------- |
| [uv](https://docs.astral.sh/uv/getting-started/installation/) | Required. Installs Python 3.11 and the dependencies     |
| [FFmpeg](https://ffmpeg.org/download.html)                    | Video only                                              |
| NVIDIA driver with CUDA 13 support                            | Optional. Without it, everything runs on the CPU        |
| GNU make, [direnv](https://direnv.net)                        | Optional. Development shortcuts and `.venv` activation  |

```bash
git clone https://github.com/brunohaf/aforge-flow.git
cd aforge-flow
uv sync --frozen --all-extras
uv run aforge --help
```

Background removal and optimization work without extras. The `classify` extra adds classification
and the captioning that `rename` uses for junk names. The `dev` extra adds the test and lint tools.

On Windows and Linux, uv installs CUDA 13 builds of PyTorch (see `[tool.uv.sources]` in
`pyproject.toml`). Models are downloaded on first use.

## Usage

The default input is `assets/` and the default output is `output/`.

```bash
aforge process                                 # remove backgrounds, then convert to WebP
aforge process --profile tabletop              # the same, plus --rename and --classify
aforge remove-background --category item       # transparent PNGs, using the item model
aforge optimize --image-format png             # pixel-exact PNG recompression
aforge optimize -i videos --video-format mp4
aforge rename -i art -o named                  # copies with meaningful names
aforge classify --vlm-fallback                 # writes <image>.classification.json
```

Run `aforge <command> --help` for every option. Flags you pass always win over the profile, so
`--profile tabletop --no-classify` renames without classifying.

| Command             | Output                                                                  |
| ------------------- | ----------------------------------------------------------------------- |
| `process`           | `output/<subdir>/<name>_nobg_optimized.<ext>`, and the `_nobg.png` file |
| `remove-background` | `output/<subdir>/<name>_nobg.png`                                       |
| `optimize`          | `output/<subdir>/<name>_optimized.<ext>`                                |
| `rename`            | `output/<subdir>/<slug>-<n>.<ext>`                                      |
| `classify`          | `<image>.classification.json`, next to the image                        |

### Compression

`--compression` is `lossless`, `high_quality`, `balanced` (default) or `aggressive`. PNG output is
pixel-exact at every level. WebP, JPEG and video are lossy at every level, including `lossless`.

WebM uses AV1 on GPUs that can encode it (RTX 40 and newer) and VP9 on the CPU otherwise. MP4 and
MKV use H.264 on the CPU.

## Background removal models

| `--category`                                          | Model               | Typical content                      |
| ----------------------------------------------------- | ------------------- | ------------------------------------ |
| `general` (default), `humanoid`, `creature`, `spirit`, `token` | `bria-rmbg` | Figures, creatures, mixed content   |
| `item`                                                | `birefnet-dis`      | Weapons, potions, props              |
| `portrait`                                            | `birefnet-portrait` | Faces and hair                       |

`--model` overrides the category; `aforge remove-background --help` lists the choices. When the GPU
runs out of memory, aforge rebuilds the session once, then processes that image on the CPU.

RMBG-2.0 (`bria-rmbg`) is licensed [CC BY-NC 4.0](https://huggingface.co/briaai/RMBG-2.0):
commercial use needs an agreement with BRIA.

## Classification

Each image gets an asset type (`Portrait` or `Token`) and one of the 14 creature types:

```json
{
  "asset_type": "Token",
  "category": "Undead",
  "confidence": 0.93,
  "model": "siglip2",
  "source": "clip"
}
```

A result is uncertain when its confidence is below `--confidence-threshold` (0.85) or its lead over
the runner-up is below 0.10. With `--vlm-fallback`, Qwen2.5-VL decides those (`"source": "vlm"`).
The class descriptions are in [`taxonomy.py`](src/aforge_flow/taxonomy.py).

## Development

```bash
make deps-install   # uv sync --frozen --all-extras
make check          # lint, format check, mypy and tests with 85% coverage (what CI runs)
make tests-gpu      # real models; needs CUDA and downloads about 13 GB
```

| Path in `src/aforge_flow/`                                 | Content                                        |
| ---------------------------------------------------------- | ---------------------------------------------- |
| `cli.py`                                                   | Commands and profiles                          |
| `config.py`                                                | Run options and their allowed values           |
| `pipeline.py`                                              | Runs the steps, collects failures              |
| `media.py`                                                 | File discovery and output paths                |
| `background.py`, `optimize.py`, `naming.py`, `classify.py` | One step each                                  |
| `models.py`                                                | Device selection, pinned revisions, Qwen2.5-VL |

See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow and releases, and [SECURITY.md](SECURITY.md)
to report vulnerabilities.

## Known issues

- An interrupted FFmpeg run can leave a partial file that the next run treats as done. Delete it or
  use `--no-skip-existing`.
- When the output folder is inside the input folder, a second run also processes the first run's
  output.
- Edge sharpening can damage translucent subjects and fine hair.

## License

[MIT](LICENSE) © Bruno Fonseca. Model weights have their own licenses.
