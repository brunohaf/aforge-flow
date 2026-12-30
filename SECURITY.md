# Security Policy

## Reporting a vulnerability

Please **do not open a public issue** for security problems. Report them privately through
[GitHub Security Advisories](https://github.com/brunohaf/aforge-flow/security/advisories/new).
You can expect an acknowledgement within 7 days.

## Attack surface

- Model weights are downloaded on first use. Hugging Face models are pinned to reviewed commits; rembg
  downloads its own models.
- Untrusted input files are decoded by Pillow and FFmpeg (FFmpeg is called with an argument list,
  never through a shell).

## Supported versions

While the project is in alpha, only the latest commit on `main` receives fixes.
