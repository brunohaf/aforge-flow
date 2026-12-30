"""Zero-shot D&D creature classification from the image content alone.

SigLIP 2 embeds the image and a few descriptions of each class. The class whose average
description is closest to the image wins.
"""

import json
import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from aforge_flow.config import Config
from aforge_flow.models import HF_REVISIONS, SIGLIP_MODEL, VisionModel, torch_device
from aforge_flow.taxonomy import ASSET_TYPE_BY_FORMAT, CREATURE_PROMPTS, FORMAT_PROMPTS

log = logging.getLogger(__name__)

MIN_MARGIN = 0.10
"""A smaller lead over the runner-up is uncertain, even at a high confidence."""

TEMPERATURE = 0.01
"""Close to the logit scale (about 100) that CLIP-family models learn."""

CREATURE_PROMPT = (
    "You are classifying fantasy RPG artwork by Dungeons & Dragons creature type. Choose the "
    "single best matching type from this list: {labels}. Answer with only the one word from "
    "the list."
)


class SiglipEncoder:
    """Embeds images and texts into the same space, as unit vectors."""

    def __init__(self, use_gpu: bool) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        log.info("Loading %s", SIGLIP_MODEL)
        device = torch_device(use_gpu)
        revision = HF_REVISIONS[SIGLIP_MODEL]
        dtype = torch.float16 if device == "cuda" else torch.float32
        self._processor: Any = AutoProcessor.from_pretrained(SIGLIP_MODEL, revision=revision)
        self._model: Any = AutoModel.from_pretrained(
            SIGLIP_MODEL, revision=revision, dtype=dtype, use_kernels=False
        )
        self._model.to(device).eval()

    def encode_image(self, image: Image.Image) -> np.ndarray:
        """Return the embedding of *image*."""
        inputs = self._processor(images=image, return_tensors="pt")
        inputs = inputs.to(self._model.device, self._model.dtype)
        return self._embed(self._model.get_image_features, inputs)[0]

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Return one embedding per text. SigLIP was trained on texts padded to 64 tokens."""
        inputs = self._processor(
            text=texts, padding="max_length", max_length=64, truncation=True, return_tensors="pt"
        )
        return self._embed(self._model.get_text_features, inputs.to(self._model.device))

    @staticmethod
    def _embed(features: Any, inputs: Any) -> np.ndarray:
        import torch

        with torch.no_grad():
            vectors = features(**inputs).pooler_output
        return normalize(vectors.float().cpu().numpy())


class Classifier:
    """Write ``<image>.classification.json`` next to each image."""

    def __init__(self, config: Config, vision_model: VisionModel) -> None:
        self._config = config
        self._vision_model = vision_model
        self._lock = threading.Lock()
        self._encoder = SiglipEncoder(config.use_gpu)
        self._formats = self._class_vectors(FORMAT_PROMPTS)
        self._creatures = self._class_vectors(CREATURE_PROMPTS)

    def __call__(self, source: Path) -> Path:
        """Classify *source* and return the path of the JSON file."""
        with Image.open(source) as opened:
            image = opened.convert("RGB")
        with self._lock:
            vector = self._encoder.encode_image(image)

        image_format, _, _ = nearest(vector, self._formats)
        category, confidence, margin = nearest(vector, self._creatures)
        result = {
            "asset_type": ASSET_TYPE_BY_FORMAT[image_format],
            "category": category,
            "confidence": round(confidence, 4),
            "model": "siglip2",
            "source": "clip",
        }
        uncertain = confidence < self._config.confidence_threshold or margin < MIN_MARGIN
        if uncertain and self._config.vlm_fallback:
            if answer := self._ask_vision_model(image):
                result |= {"category": answer, "confidence": 1.0, "source": "vlm"}

        log.info("%s: %s", source.name, result)
        sidecar = source.with_name(f"{source.name}.classification.json")
        sidecar.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return sidecar

    def _class_vectors(self, prompts: dict[str, list[str]]) -> dict[str, np.ndarray]:
        return {
            label: normalize(self._encoder.encode_texts(texts).mean(axis=0))
            for label, texts in prompts.items()
        }

    def _ask_vision_model(self, image: Image.Image) -> str | None:
        prompt = CREATURE_PROMPT.format(labels=", ".join(CREATURE_PROMPTS))
        answer = self._vision_model.ask(image, prompt).lower()
        return next((label for label in CREATURE_PROMPTS if label.lower() in answer), None)


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale vectors to unit length along the last axis."""
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def nearest(vector: np.ndarray, classes: dict[str, np.ndarray]) -> tuple[str, float, float]:
    """Return the closest class, its probability and its lead over the runner-up."""
    logits = np.stack(list(classes.values())) @ vector / TEMPERATURE
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    second, first = np.argsort(probabilities)[-2:]
    confidence = float(probabilities[first])
    return list(classes)[first], confidence, confidence - float(probabilities[second])
