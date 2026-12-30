# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- `--profile` option for `process`, with a `tabletop` profile that turns on D&D classification and creature-aware naming.
- Makefile with setup and quality targets (`make help`).
- uv project setup with `uv.lock`, CUDA 13 PyTorch wheels on Windows/Linux, and a direnv `.envrc`.
- CI with an 85% coverage gate, security (bandit, pip-audit, gitleaks, dependency review), CodeQL and reviewdog workflows, Dependabot, and issue/PR templates.
- Label-driven releases (`bump:*` labels, action-bumpr). The version is derived from git tags via setuptools-scm.
- Hugging Face downloads pinned to reviewed commits (`HF_REVISIONS`).
- Branch ruleset as code (`.github/rulesets/main.json`).
- End-to-end tests for every CLI workflow.

### Changed
- **Python 3.11+ is required** (rembg >= 2.0.76 needs it). Migration: install Python 3.11+, or let uv install it (`make deps-install`).
- **Conda support removed** (`environment.yml`). Migration: use `make deps-install` / `uv sync`. `pip install -e ".[classify]"` also still works.
- **transformers 5.x** (`>=5.25,<6`) for the `classify` extra. It clears the PYSEC-2026-2288/2289/3929 and CVE-2026-145808 advisories. The model code now passes `dtype=` instead of `torch_dtype=`. Run `make tests-gpu` to validate real models on your hardware.
- An explicit `--model` now overrides the `--category` routing. Before, it was silently ignored.
- **`caption-rename` is now `rename`**, and `--caption-rename` is now `--rename`. The aliases `go`, `pipe` and `optimize-media` are gone.
- **PyTorch is a CUDA 13 build**, to match `onnxruntime-gpu`. Older NVIDIA drivers may need an update.
- The exit code is 1 when a file fails. Byte-identical files count as skipped duplicates, not failures.
- `--gpu` falls back to the CPU with a warning when CUDA is missing.
- Hugging Face weights go to the default Hugging Face cache instead of `./.cache`. You can delete `./.cache`.
- `--vlm-fallback` uses the 3B Qwen2.5-VL model that naming uses, not the 7B one.
- `Config` is a dataclass with renamed fields, and the package no longer exports the enums.
- `make check` also runs mypy, and ruff replaces black.

### Fixed
- Background removal no longer crashes on the GPU: PyTorch and ONNX Runtime use the same CUDA version, and PyTorch loads first.
- `classify` works with transformers 5.20, and pads texts to the length SigLIP 2 was trained on.
- WebM encoding on GPUs without AV1 support (before the RTX 40) uses VP9 instead of failing.
- `process` now runs the optimization step after background removal. Before, the intermediate file's path broke output mirroring.
- Worker exceptions are recorded as failures instead of being silently dropped.

### Removed
- The web UI, with the `web` command and the `web` extra. The unused `video` extra is gone too; video needs only FFmpeg.
- The `recommend` and `info` commands and `--auto-tune`. Set `--workers` yourself.
- The BLIP captioning backend, the alternative CLIP encoders and the embedding cache. Re-running `classify` uses the GPU again.
- The options `--clip-model`, `--vlm-model`, `--batch-size`, `--caption-backend`, `--caption-prompt`, `--caption-vlm-model`, `--hash-threshold`, `--slug-max-words` and `--preserve-source-names` (already the default).
- The `--model` choices `birefnet-hrsod`, `birefnet-cod`, `u2net`, `u2net_human_seg`, `u2net_cloth_seg`, `silueta` and `sam`.
- The Makefile pipeline, web and cleanup targets. Call `aforge` directly.
- Stale package copies from earlier renames (`asset_foundry`, `vtt_asset_forge`, `aforge_foundry`), machine-specific shell scripts and `docs/reference.md`.
