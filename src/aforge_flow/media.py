"""Media file discovery and output paths."""

from pathlib import Path

from aforge_flow.config import Config

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"}
VIDEO_SUFFIXES = {".mp4", ".mkv", ".webm", ".avi", ".mov", ".flv", ".wmv"}


def is_image(path: Path) -> bool:
    """Return whether *path* has a supported image extension."""
    return path.suffix.lower() in IMAGE_SUFFIXES


def is_video(path: Path) -> bool:
    """Return whether *path* has a supported video extension."""
    return path.suffix.lower() in VIDEO_SUFFIXES


def find_media(directory: Path) -> list[Path]:
    """Return every supported, non-hidden file under *directory*, sorted."""
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and not path.name.startswith(".") and (is_image(path) or is_video(path))
    )


def output_path(config: Config, source: Path, name: str) -> Path:
    """Return the path for *name* in the output folder that mirrors *source*'s folder.

    *source* may come from an earlier step, so it can live under the output folder. That
    folder may be nested inside the input folder, so the deepest matching root wins.
    """
    roots = [root for root in (config.input_dir, config.output_dir) if source.is_relative_to(root)]
    deepest = max(roots, key=lambda root: len(root.parts))
    output = config.output_dir / source.relative_to(deepest).parent / name
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def is_done(config: Config, output: Path) -> bool:
    """Return whether *output* can be reused. Empty files are leftovers of a failed run."""
    return config.skip_existing and output.exists() and output.stat().st_size > 0
