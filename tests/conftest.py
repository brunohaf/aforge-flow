"""Fakes for the heavy models. They replace only the model, so everything around it is real."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
import rembg
from PIL import Image

from aforge_flow import classify
from aforge_flow.models import VisionModel


def make_image(path: Path, seed: int = 0, size: tuple[int, int] = (64, 48)) -> Path:
    """Write an RGBA noise image. Each seed gives a different picture."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.random.default_rng(seed).integers(0, 256, (size[1], size[0], 4), dtype=np.uint8)
    Image.fromarray(pixels).save(path)
    return path


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run inside ``tmp_path``, where the default ``assets`` and ``output`` folders resolve."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def assets(workdir: Path) -> Path:
    """Two images in ``assets`` and one in a subfolder."""
    root = workdir / "assets"
    make_image(root / "Balhannoth.png", seed=1)
    make_image(root / "Brain in a Jar.png", seed=2)
    make_image(root / "items" / "Longsword.png", seed=3)
    return root


@pytest.fixture
def fake_rembg(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, list]]:
    """Make the left half transparent. Returns the (model, providers) of each session."""
    sessions: list[tuple[str, list]] = []

    def new_session(model: str, providers: list) -> str:
        sessions.append((model, providers))
        return "cpu" if providers == ["CPUExecutionProvider"] else "gpu"

    def remove(image: Image.Image, session: str) -> Image.Image:
        cutout = image.convert("RGBA")
        cutout.paste((0, 0, 0, 0), (0, 0, cutout.width // 2, cutout.height))
        return cutout

    monkeypatch.setattr(rembg, "new_session", new_session)
    monkeypatch.setattr(rembg, "remove", remove)
    return sessions


class FakeEncoder:
    """Embeddings derived from the content, so equal inputs get equal vectors."""

    def __init__(self, use_gpu: bool) -> None: ...

    def encode_image(self, image: Image.Image) -> np.ndarray:
        return self._vector(image.tobytes())

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vector(text.encode()) for text in texts])

    @staticmethod
    def _vector(content: bytes) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(content).digest()[:4], "big")
        return classify.normalize(np.random.default_rng(seed).standard_normal(16))


@pytest.fixture
def fake_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(classify, "SiglipEncoder", FakeEncoder)


@pytest.fixture
def vision_answers(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Answers the vision model gives, in order. Asking more often fails the test."""
    answers: list[str] = []
    monkeypatch.setattr(VisionModel, "ask", lambda *_args: answers.pop(0))
    return answers
