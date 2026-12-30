"""Hugging Face model loading and device selection."""

import importlib.util
import logging
import threading
from typing import Any

from PIL import Image

log = logging.getLogger(__name__)

SIGLIP_MODEL = "google/siglip2-so400m-patch14-384"
VISION_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"

HF_REVISIONS = {
    SIGLIP_MODEL: "e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
    VISION_MODEL: "66285546d2b821cf421d4f5eb2576359d3770cd3",
}
"""Reviewed commits. Pinning stops a re-pushed ``main`` from swapping the weights."""


def torch_device(use_gpu: bool) -> str:
    """Return ``"cuda"`` when it is wanted and usable, else ``"cpu"``."""
    import torch

    if use_gpu and torch.cuda.is_available():
        return "cuda"
    if use_gpu:
        log.warning("CUDA is not available, using the CPU")
    return "cpu"


class VisionModel:
    """Qwen2.5-VL, loaded on the first question so runs that never ask pay nothing."""

    def __init__(self, use_gpu: bool) -> None:
        self._use_gpu = use_gpu
        self._lock = threading.Lock()
        self._model: Any = None
        self._processor: Any = None

    def ask(self, image: Image.Image, prompt: str) -> str:
        """Return the model's short, deterministic answer to *prompt* about *image*."""
        import torch

        content = [{"type": "image", "image": image}, {"type": "text", "text": prompt}]
        with self._lock:
            if self._model is None:
                self._load()
            inputs = self._processor.apply_chat_template(
                [{"role": "user", "content": content}],
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self._model.device)
            with torch.no_grad():
                output = self._model.generate(**inputs, max_new_tokens=24, do_sample=False)
        answer = output[0, inputs["input_ids"].shape[1] :]
        return self._processor.decode(answer, skip_special_tokens=True).strip()

    def _load(self) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        # Hub kernels are remote code that HF_REVISIONS does not pin.
        options: dict[str, Any] = {
            "revision": HF_REVISIONS[VISION_MODEL],
            "use_kernels": False,
        }
        if torch_device(self._use_gpu) == "cuda":
            options |= {"dtype": torch.float16, "device_map": "auto"}
            if importlib.util.find_spec("bitsandbytes"):
                options["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)

        log.info("Loading %s", VISION_MODEL)
        self._processor = AutoProcessor.from_pretrained(
            VISION_MODEL, revision=HF_REVISIONS[VISION_MODEL]
        )
        self._model = AutoModelForImageTextToText.from_pretrained(VISION_MODEL, **options).eval()
        # Decoding is greedy; clear the sampling defaults so transformers does not warn.
        for option in ("temperature", "top_p", "top_k"):
            setattr(self._model.generation_config, option, None)
