"""End-to-end tests of every command, through the real CLI."""

import json
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner, Result
from conftest import make_image
from PIL import Image

from aforge_flow import cli
from aforge_flow import optimize as optimize_module
from aforge_flow.config import MODEL_BY_CATEGORY, REMBG_MODELS, Config
from aforge_flow.pipeline import Summary


def invoke(*args: str) -> Result:
    return CliRunner().invoke(cli.main, args)


def run(*args: str) -> str:
    result = CliRunner().invoke(cli.main, args, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return result.output


@pytest.fixture
def configs(monkeypatch: pytest.MonkeyPatch) -> list[Config]:
    """Record the configuration of each run instead of running it."""
    seen: list[Config] = []
    monkeypatch.setattr(cli, "run", lambda config: seen.append(config) or Summary())
    return seen


# optimize


def test_optimize_png_is_pixel_exact(assets: Path, workdir: Path) -> None:
    run("optimize", "--image-format", "png", "--compression", "lossless")

    with (
        Image.open(assets / "Balhannoth.png") as before,
        Image.open(workdir / "output" / "Balhannoth_optimized.png") as after,
    ):
        assert (after.mode, after.tobytes()) == ("RGBA", before.tobytes())


def test_optimize_mirrors_subfolders(assets: Path, workdir: Path) -> None:
    run("optimize")

    assert (workdir / "output/items/Longsword_optimized.webp").is_file()
    assert len(list((workdir / "output").rglob("*.webp"))) == 3


def test_optimize_jpeg_puts_transparency_on_white(assets: Path, workdir: Path) -> None:
    Image.new("RGBA", (8, 8), (0, 0, 0, 0)).save(assets / "clear.png")

    run("optimize", "--image-format", "jpeg")

    with Image.open(workdir / "output/clear_optimized.jpeg") as image:
        assert image.getpixel((0, 0)) == (255, 255, 255)


def test_existing_output_is_kept_unless_told_otherwise(assets: Path, workdir: Path) -> None:
    output = workdir / "output/Balhannoth_optimized.webp"
    output.parent.mkdir()
    output.write_bytes(b"already done")

    run("optimize")
    assert output.read_bytes() == b"already done"

    run("optimize", "--no-skip-existing")
    assert output.read_bytes() != b"already done"


def test_empty_output_of_a_failed_run_is_redone(assets: Path, workdir: Path) -> None:
    output = workdir / "output/Balhannoth_optimized.webp"
    output.parent.mkdir()
    output.touch()

    run("optimize")

    assert output.stat().st_size > 0


@pytest.mark.parametrize(
    ("video_format", "device", "has_nvenc", "video_codec", "audio_codec"),
    [
        ("webm", "--gpu", True, "av1_nvenc", "libopus"),
        ("webm", "--gpu", False, "libvpx-vp9", "libopus"),
        ("webm", "--cpu", True, "libvpx-vp9", "libopus"),
        ("mp4", "--gpu", True, "libx264", "aac"),
    ],
)
def test_optimize_picks_video_codecs(
    workdir: Path,
    monkeypatch: pytest.MonkeyPatch,
    video_format: str,
    device: str,
    has_nvenc: bool,
    video_codec: str,
    audio_codec: str,
) -> None:
    commands: list[list[str]] = []

    def ffmpeg(command: list[str], **_options: object) -> None:
        commands.append(command)
        Path(command[-1]).write_bytes(b"video")

    monkeypatch.setattr(optimize_module, "has_encoder", lambda _name: has_nvenc)
    monkeypatch.setattr(subprocess, "run", ffmpeg)
    (workdir / "assets").mkdir()
    (workdir / "assets/clip.avi").write_bytes(b"source")

    run("optimize", "--video-format", video_format, device)

    (command,) = commands
    assert command[command.index("-c:v") + 1] == video_codec
    assert command[command.index("-c:a") + 1] == audio_codec
    assert (workdir / f"output/clip_optimized.{video_format}").is_file()


# remove-background


def test_remove_background_writes_transparent_png(
    assets: Path, workdir: Path, fake_rembg: list
) -> None:
    run("remove-background", "--cpu")

    with Image.open(workdir / "output/Balhannoth_nobg.png") as image:
        assert image.getchannel("A").getpixel((0, 0)) == 0
    assert (workdir / "output/items/Longsword_nobg.png").is_file()


@pytest.mark.parametrize(
    ("options", "model"),
    [
        ((), "bria-rmbg"),
        (("--category", "item"), "birefnet-dis"),
        (("--category", "portrait"), "birefnet-portrait"),
        (("--category", "item", "--model", "isnet-anime"), "isnet-anime"),
    ],
)
def test_category_picks_the_model_unless_overridden(
    assets: Path, fake_rembg: list, options: tuple[str, ...], model: str
) -> None:
    run("remove-background", "--cpu", *options)

    assert fake_rembg == [(model, ["CPUExecutionProvider"])]


def test_every_model_name_exists_in_rembg() -> None:
    from rembg.sessions import sessions_class

    known = {session.name() for session in sessions_class}
    assert {*REMBG_MODELS, *MODEL_BY_CATEGORY.values()} <= known


# rename


def test_rename_keeps_meaningful_names_without_asking_the_model(
    assets: Path, workdir: Path, vision_answers: list[str]
) -> None:
    run("rename")

    output = workdir / "output"
    assert (output / "balhannoth-1.png").is_file()
    assert (output / "brain-jar-1.png").is_file()
    assert (output / "items/longsword-1.png").is_file()


def test_rename_captions_junk_names(workdir: Path, vision_answers: list[str]) -> None:
    source = make_image(workdir / "assets/900297781783770851.png")
    vision_answers.append("The Beholder")

    run("rename")

    assert (workdir / "output/beholder-1.png").read_bytes() == source.read_bytes()


def test_caption_all_names_ignores_source_names(workdir: Path, vision_answers: list[str]) -> None:
    make_image(workdir / "assets/Balhannoth.png")
    vision_answers.append("mind-flayer")

    run("rename", "--caption-all-names")

    assert (workdir / "output/mind-flayer-1.png").is_file()


def test_rename_numbers_copies_and_tells_apart_different_pictures(
    workdir: Path, vision_answers: list[str]
) -> None:
    source = make_image(workdir / "assets/a/Goblin.png", seed=1, size=(256, 256))
    with Image.open(source) as image:
        image.save(workdir / "assets/a/Goblin small.webp", quality=95)
    make_image(workdir / "assets/a/goblin_final.png", seed=2)

    run("rename")

    names = {path.name for path in (workdir / "output/a").iterdir()}
    assert names == {"goblin-small-1.webp", "goblin-small-2.png", "goblin-1.png"}


# classify


def test_classify_writes_a_sidecar_next_to_each_image(assets: Path, fake_encoder: None) -> None:
    run("classify")

    assert len(list(assets.rglob("*.classification.json"))) == 3
    result = json.loads((assets / "Balhannoth.png.classification.json").read_text("utf-8"))
    assert result.keys() == {"asset_type", "category", "confidence", "model", "source"}
    assert result["source"] == "clip"


@pytest.mark.parametrize(
    ("answer", "source"), [("Undead.", "vlm"), ("I cannot tell", "clip")], ids=["valid", "invalid"]
)
def test_vlm_fallback_decides_uncertain_results(
    workdir: Path, fake_encoder: None, vision_answers: list[str], answer: str, source: str
) -> None:
    make_image(workdir / "assets/a.png")
    vision_answers.append(answer)

    run("classify", "--vlm-fallback", "--confidence-threshold", "1")

    result = json.loads((workdir / "assets/a.png.classification.json").read_text("utf-8"))
    assert result["source"] == source
    assert (result["category"] == "Undead") or source == "clip"


# process


def test_process_removes_background_then_optimizes(
    assets: Path, workdir: Path, fake_rembg: list
) -> None:
    run("process", "--image-format", "png", "--cpu")

    with Image.open(workdir / "output/Balhannoth_nobg_optimized.png") as image:
        assert image.getchannel("A").getpixel((0, 0)) == 0


def test_process_tabletop_runs_every_step(
    assets: Path,
    workdir: Path,
    fake_rembg: list,
    fake_encoder: None,
    vision_answers: list[str],
) -> None:
    run("process", "--profile", "tabletop", "--cpu")

    output = workdir / "output"
    assert (output / "balhannoth-1_nobg_optimized.webp").is_file()
    assert (output / "balhannoth-1.png.classification.json").is_file()


@pytest.mark.parametrize(
    ("in_dir", "out_dir", "expected"),
    [
        (".", "output", "output/assets/items/Longsword_nobg_optimized.png"),
        ("assets", "assets/out", "assets/out/items/Longsword_nobg_optimized.png"),
    ],
)
def test_output_folder_can_be_inside_the_input_folder(
    assets: Path, workdir: Path, fake_rembg: list, in_dir: str, out_dir: str, expected: str
) -> None:
    run("process", "-i", in_dir, "-o", out_dir, "--image-format", "png", "--cpu")

    assert (workdir / expected).is_file()


@pytest.mark.parametrize(
    ("options", "rename", "classify"),
    [
        ((), False, False),
        (("--profile", "tabletop"), True, True),
        (("--profile", "tabletop", "--no-classify"), True, False),
        (("--no-classify", "--profile", "tabletop"), True, False),
    ],
)
def test_explicit_flags_beat_the_profile(
    assets: Path,
    configs: list[Config],
    options: tuple[str, ...],
    rename: bool,
    classify: bool,
) -> None:
    run("process", *options)

    assert (configs[0].rename, configs[0].classify) == (rename, classify)


# summary and failures


def test_one_bad_file_does_not_stop_the_rest(assets: Path, workdir: Path) -> None:
    (assets / "broken.png").write_bytes(b"not an image")

    result = invoke("optimize", "--workers", "2")

    assert result.exit_code == 1
    assert "Done: 3, failed: 1" in result.output
    assert "broken.png: cannot identify image file" in result.output


def test_identical_files_are_processed_once(assets: Path, workdir: Path) -> None:
    (assets / "copy.png").write_bytes((assets / "Balhannoth.png").read_bytes())

    assert "Done: 3, failed: 0, duplicates skipped: 1" in run("optimize")


def test_empty_input_folder_is_not_an_error(workdir: Path) -> None:
    (workdir / "assets").mkdir()

    assert "Done: 0" in run("process")
