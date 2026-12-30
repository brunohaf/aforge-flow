"""Tests for logic that is hard to reach through the CLI."""

import subprocess
from pathlib import Path

import numpy as np
import pytest
import rembg
import torch
from conftest import make_image
from PIL import Image

from aforge_flow import optimize
from aforge_flow.background import BackgroundRemover, sharpen_alpha
from aforge_flow.classify import nearest
from aforge_flow.config import Config
from aforge_flow.models import torch_device
from aforge_flow.naming import name_prompt, slug_from_name
from aforge_flow.taxonomy import (
    ASSET_TYPE_BY_FORMAT,
    CREATURE_PROMPTS,
    FORMAT_PROMPTS,
    creature_names,
)

# background removal


@pytest.mark.parametrize(
    ("strength", "expected"),
    [(0, [10, 100, 160, 250]), (0.5, [0, 50, 216, 255]), (1, [0, 0, 255, 255])],
)
def test_sharpen_alpha(strength: float, expected: list[int]) -> None:
    alpha = np.array([[10, 100, 160, 250]], dtype=np.uint8)
    image = Image.new("RGBA", (4, 1), "red")
    image.putalpha(Image.fromarray(alpha))

    result = np.asarray(sharpen_alpha(image, strength).getchannel("A"))[0]

    assert np.allclose(result, expected, atol=1)


@pytest.fixture
def remover(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_rembg: list) -> BackgroundRemover:
    """A remover that believes it has a GPU."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    return BackgroundRemover(Config(input_dir=tmp_path, output_dir=tmp_path / "out"))


@pytest.mark.parametrize(
    ("gpu_failures", "devices"), [(1, ["gpu", "gpu"]), (2, ["gpu", "gpu", "cpu"])]
)
def test_out_of_memory_rebuilds_the_session_then_uses_the_cpu(
    remover: BackgroundRemover,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_rembg: list,
    gpu_failures: int,
    devices: list[str],
) -> None:
    used: list[str] = []

    def remove(image: Image.Image, session: str) -> Image.Image:
        used.append(session)
        if len(used) <= gpu_failures:
            raise RuntimeError("CUDA failure 2: out of memory")
        return image.convert("RGBA")

    monkeypatch.setattr(rembg, "remove", remove)

    assert remover(make_image(tmp_path / "a.png")).is_file()
    assert used == devices
    assert len(fake_rembg) == len(devices), "every attempt needs a new session"


def test_other_errors_are_not_retried(
    remover: BackgroundRemover, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def remove(image: Image.Image, session: str) -> Image.Image:
        calls.append(session)
        raise ValueError("bad shape")

    monkeypatch.setattr(rembg, "remove", remove)

    with pytest.raises(ValueError, match="bad shape"):
        remover(make_image(tmp_path / "a.png"))
    assert calls == ["gpu"]


def test_device_falls_back_to_cpu_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert torch_device(use_gpu=True) == "cpu"


# naming


@pytest.mark.parametrize(
    ("stem", "slug"),
    [
        ("Balhannoth_nobg_optimized", "balhannoth"),
        ("Neh-thalggu_nobg", "neh-thalggu"),
        ("Brain in a Jar", "brain-jar"),
        ("one two three four five six", "one-two-three-four-five"),
        ("900297781783671446_seheran. mutated human flesh", "seheran-mutated-human-flesh"),
        ("900297781783770851_nobg_optimized", None),
        ("af49b6a5f78957e448ce5b9d29a29369_nobg", None),
        ("nobg_optimized", None),
        ("", None),
    ],
)
def test_slug_from_name(stem: str, slug: str | None) -> None:
    assert slug_from_name(stem) == slug


def test_name_prompt_lists_known_creatures() -> None:
    assert "Aberration: mind-flayer, beholder" in name_prompt()


# classification


def test_nearest_returns_the_closest_class() -> None:
    classes = {"a": np.array([1.0, 0.0]), "b": np.array([0.0, 1.0])}

    label, confidence, margin = nearest(np.array([0.6, 0.8]), classes)

    assert label == "b"
    assert confidence == pytest.approx(1)
    assert margin == pytest.approx(1)


def test_taxonomy_is_consistent() -> None:
    assert len(CREATURE_PROMPTS) == 14
    assert creature_names().keys() == CREATURE_PROMPTS.keys()
    assert ASSET_TYPE_BY_FORMAT.keys() == FORMAT_PROMPTS.keys()


# video


def test_ffmpeg_error_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(command: list[str], **_options: object) -> None:
        raise subprocess.CalledProcessError(1, command, stderr="Invalid data")

    monkeypatch.setattr(subprocess, "run", fail)
    config = Config(input_dir=tmp_path, output_dir=tmp_path / "out", video_format="mp4")

    with pytest.raises(RuntimeError, match="Invalid data"):
        optimize.optimize(config, tmp_path / "clip.avi")


@pytest.mark.parametrize(("exit_code", "usable"), [(0, True), (1, False)])
def test_has_encoder_needs_a_successful_test_encode(
    monkeypatch: pytest.MonkeyPatch, exit_code: int, usable: bool
) -> None:
    result = subprocess.CompletedProcess([], exit_code)
    monkeypatch.setattr(subprocess, "run", lambda *_args, **_options: result)

    # __wrapped__ skips the cache, so the fake result does not leak into other tests.
    assert optimize.has_encoder.__wrapped__("av1_nvenc") is usable
