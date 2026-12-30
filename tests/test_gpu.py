"""Real models on a real GPU. The other tests fake them, so only these notice API changes.

Run with ``make tests-gpu``. The first run downloads about 13 GB of weights.
"""

import json
import os
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from aforge_flow.background import BackgroundRemover
from aforge_flow.classify import Classifier
from aforge_flow.config import Config
from aforge_flow.models import VisionModel
from aforge_flow.naming import name_prompt
from aforge_flow.taxonomy import CREATURE_PROMPTS

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not os.environ.get("RUN_GPU_TESTS"), reason="set RUN_GPU_TESTS=1"),
]


@pytest.fixture
def source(tmp_path: Path) -> Path:
    """A red ball on a plain background."""
    image = Image.new("RGB", (512, 512), "lightgray")
    ImageDraw.Draw(image).ellipse((128, 128, 384, 384), fill="firebrick")
    path = tmp_path / "ball.png"
    image.save(path)
    return path


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return Config(input_dir=tmp_path, output_dir=tmp_path / "out")


def test_background_removal_runs_on_the_gpu(source: Path, config: Config) -> None:
    remover = BackgroundRemover(config)
    providers = remover._session.inner_session.get_providers()
    assert providers[0] == "CUDAExecutionProvider"

    with Image.open(remover(source)) as image:
        alpha = image.getchannel("A")
        assert alpha.getpixel((5, 5)) == 0
        assert alpha.getpixel((256, 256)) == 255


def test_classification(source: Path, config: Config) -> None:
    sidecar = Classifier(config, VisionModel(use_gpu=True))(source)

    assert json.loads(sidecar.read_text("utf-8"))["category"] in CREATURE_PROMPTS


def test_vision_model_answers(source: Path) -> None:
    with Image.open(source) as image:
        assert VisionModel(use_gpu=True).ask(image.convert("RGB"), name_prompt())
