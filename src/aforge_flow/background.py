"""Background removal with rembg."""

import gc
import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from aforge_flow.config import MODEL_BY_CATEGORY, Config
from aforge_flow.media import is_done, output_path
from aforge_flow.models import torch_device

log = logging.getLogger(__name__)

GPU_ATTEMPTS = 2

OUT_OF_MEMORY_MARKERS = (
    "out of memory",
    "failed to allocate",
    "cuda failure",
    "cudamalloc",
    "cudnn_status",
    "cudamemcpyasync",
    "cudastreamsynchronize",
)
"""Lowercase fragments of ONNX Runtime errors after which the CUDA session is unusable."""

CUDA_OPTIONS = {
    "arena_extend_strategy": "kSameAsRequested",
    "cudnn_conv_algo_search": "HEURISTIC",
}
"""Keeps a 1024x1024 BiRefNet/BRIA inference within 8 GB of VRAM."""


class BackgroundRemover:
    """Write a transparent ``<name>_nobg.png`` for each image."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._model = config.model or MODEL_BY_CATEGORY[config.category]
        self._device = torch_device(config.use_gpu)
        self._lock = threading.Lock()
        self._session: Any = self._new_session(self._device)
        self._cpu_session: Any = None

    def __call__(self, source: Path) -> Path:
        """Remove the background of *source* and return the PNG path."""
        output = output_path(self._config, source, f"{source.stem}_nobg.png")
        if is_done(self._config, output):
            return output
        with Image.open(source) as image, self._lock:
            cutout = self._segment(image)
        sharpen_alpha(cutout, self._config.alpha_sharpening).save(output)
        return output

    def _new_session(self, device: str) -> Any:
        from rembg import new_session

        log.info("Loading %s on %s", self._model, device)
        providers: list[Any] = ["CPUExecutionProvider"]
        if device == "cuda":
            providers.insert(0, ("CUDAExecutionProvider", CUDA_OPTIONS))
        return new_session(self._model, providers=providers)

    def _segment(self, image: Image.Image) -> Image.Image:
        """Cut out the subject, falling back to the CPU when the GPU stays out of memory.

        The model input size is fixed, so shrinking the image would not save memory.
        """
        from rembg import remove

        for _ in range(GPU_ATTEMPTS):
            try:
                if self._session is None:
                    self._session = self._new_session(self._device)
                return remove(image, session=self._session)
            except Exception as error:
                if not is_out_of_memory(error):
                    raise
                log.warning("GPU out of memory, rebuilding the session")
            self._free_gpu()

        log.warning("GPU still out of memory, using the CPU for this image")
        if self._cpu_session is None:
            self._cpu_session = self._new_session("cpu")
        return remove(image, session=self._cpu_session)

    def _free_gpu(self) -> None:
        import torch

        self._session = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def is_out_of_memory(error: Exception) -> bool:
    """Return whether *error* means the GPU ran out of memory or lost its context."""
    message = str(error).lower()
    return any(marker in message for marker in OUT_OF_MEMORY_MARKERS)


def sharpen_alpha(image: Image.Image, strength: float) -> Image.Image:
    """Make the subject solid and shrink the halo around it.

    Alpha outside a band around 50% snaps to transparent or opaque, and a smoothstep keeps
    the edge inside the band anti-aliased. A higher *strength* narrows the band.
    """
    if strength <= 0:
        return image
    half_band = max(0.5 * (1 - strength), 1e-3)
    rgba = np.array(image.convert("RGBA"))
    alpha = rgba[..., 3].astype(np.float32) / 255
    band = np.clip((alpha - (0.5 - half_band)) / (2 * half_band), 0, 1)
    rgba[..., 3] = (band * band * (3 - 2 * band) * 255).astype(np.uint8)
    return Image.fromarray(rgba)
