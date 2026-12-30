"""The ``aforge`` command line."""

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import click

from aforge_flow import __version__
from aforge_flow.config import (
    COMPRESSION_LEVELS,
    IMAGE_FORMATS,
    MODEL_BY_CATEGORY,
    REMBG_MODELS,
    VIDEO_FORMATS,
    Config,
)
from aforge_flow.pipeline import Summary, run

PROFILES: dict[str, dict[str, bool]] = {
    "default": {},
    "tabletop": {"rename": True, "classify": True},
}
"""``process`` defaults by profile. Flags passed explicitly still win."""


def _apply_profile(ctx: click.Context, _param: click.Parameter, name: str) -> None:
    ctx.default_map = {**(ctx.default_map or {}), **PROFILES[name]}


def _options(*options: Callable) -> Callable:
    """Combine several ``click.option`` decorators into one, keeping their order in --help."""

    def decorate(command: Callable) -> Callable:
        for option in reversed(options):
            command = option(command)
        return command

    return decorate


common_options = _options(
    click.option(
        "-i",
        "--input",
        "input_dir",
        type=click.Path(exists=True, file_okay=False, path_type=Path),
        default="assets",
        show_default=True,
        help="Folder to read, including subfolders.",
    ),
    click.option(
        "-o",
        "--output",
        "output_dir",
        type=click.Path(file_okay=False, path_type=Path),
        default="output",
        show_default=True,
        help="Folder to write to.",
    ),
    click.option("--gpu/--cpu", "use_gpu", default=True, help="Use the GPU if there is one."),
    click.option("--workers", type=click.IntRange(min=1), default=1, show_default=True),
    click.option("--skip-existing/--no-skip-existing", default=True, show_default=True),
    click.option(
        "--log-level",
        type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"]),
        default="INFO",
        show_default=True,
    ),
)

background_options = _options(
    click.option(
        "--category",
        type=click.Choice(list(MODEL_BY_CATEGORY)),
        default="general",
        show_default=True,
        help="Kind of subject; picks the model.",
    ),
    click.option("--model", type=click.Choice(REMBG_MODELS), help="Override the category's model."),
)

format_options = _options(
    click.option(
        "--image-format", type=click.Choice(IMAGE_FORMATS), default="webp", show_default=True
    ),
    click.option(
        "--video-format", type=click.Choice(VIDEO_FORMATS), default="webm", show_default=True
    ),
    click.option(
        "--compression",
        type=click.Choice(COMPRESSION_LEVELS),
        default="balanced",
        show_default=True,
    ),
)

rename_options = click.option(
    "--caption-all-names", is_flag=True, help="Caption every image, even well-named ones."
)

classify_options = _options(
    click.option(
        "--confidence-threshold",
        type=click.FloatRange(0, 1),
        default=0.85,
        show_default=True,
        help="Results below this are uncertain.",
    ),
    click.option("--vlm-fallback", is_flag=True, help="Ask Qwen2.5-VL about uncertain results."),
)


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, "-V", "--version", prog_name="aforge")
def main() -> None:
    """Remove backgrounds, optimize, rename and classify artwork in bulk."""


@main.command()
@click.option(
    "--profile",
    type=click.Choice(list(PROFILES)),
    default="default",
    show_default=True,
    is_eager=True,
    expose_value=False,
    callback=_apply_profile,
    help="'tabletop' turns on --rename and --classify.",
)
@click.option("--background-removal/--no-background-removal", "remove_background", default=True)
@click.option("--media-optimization/--no-media-optimization", "optimize", default=True)
@click.option("--rename/--no-rename", default=False)
@click.option("--classify/--no-classify", default=False)
@background_options
@format_options
@rename_options
@classify_options
@common_options
def process(**options: Any) -> None:
    """Remove backgrounds, then optimize. Can also rename and classify."""
    _run(**options)


@main.command("remove-background")
@background_options
@common_options
def remove_background(**options: Any) -> None:
    """Cut out the subject of each image as a transparent PNG."""
    _run(remove_background=True, **options)


@main.command()
@format_options
@common_options
def optimize(**options: Any) -> None:
    """Convert images and videos to smaller formats."""
    _run(optimize=True, **options)


@main.command()
@rename_options
@common_options
def rename(**options: Any) -> None:
    """Copy images to meaningful names, captioning only junk names."""
    _run(rename=True, **options)


@main.command()
@classify_options
@common_options
def classify(**options: Any) -> None:
    """Tag images with a D&D creature type, in a JSON file next to each image."""
    _run(classify=True, **options)


def _run(*, log_level: str, **options: Any) -> None:
    logging.basicConfig(level=log_level, format="%(levelname)s %(name)s: %(message)s")
    # These log every HTTP request and image chunk at INFO or DEBUG.
    for noisy in ("httpx", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    summary = run(Config(**options))
    _print_summary(summary)
    if summary.failures:
        raise SystemExit(1)


def _print_summary(summary: Summary) -> None:
    click.echo(
        f"\nDone: {len(summary.outputs)}, failed: {len(summary.failures)}, "
        f"duplicates skipped: {len(summary.duplicates)}"
    )
    for source, error in summary.failures.items():
        click.echo(f"  {source}: {error}")

    converted = {src: out for src, out in summary.outputs.items() if out != src}
    if converted:
        before, after = (
            sum(path.stat().st_size for path in paths)
            for paths in (converted.keys(), converted.values())
        )
        click.echo(f"Size: {before / 1024**2:.2f} MB -> {after / 1024**2:.2f} MB")
