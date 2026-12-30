"""Run options, and the values each option accepts."""

from dataclasses import dataclass
from pathlib import Path

REMBG_MODELS = (
    "bria-rmbg",
    "birefnet-general",
    "birefnet-general-lite",
    "birefnet-dis",
    "birefnet-portrait",
    "birefnet-massive",
    "isnet-general-use",
    "isnet-anime",
    "u2netp",
)

MODEL_BY_CATEGORY = {
    "general": "bria-rmbg",
    "humanoid": "bria-rmbg",
    "creature": "bria-rmbg",
    "spirit": "bria-rmbg",
    "token": "bria-rmbg",
    "item": "birefnet-dis",
    "portrait": "birefnet-portrait",
}

IMAGE_FORMATS = ("webp", "png", "jpeg")
VIDEO_FORMATS = ("webm", "mp4", "mkv")
COMPRESSION_LEVELS = ("lossless", "high_quality", "balanced", "aggressive")


@dataclass(frozen=True, kw_only=True)
class Config:
    """Options for one pipeline run. Field names match the CLI parameter names."""

    input_dir: Path
    output_dir: Path

    rename: bool = False
    remove_background: bool = False
    optimize: bool = False
    classify: bool = False

    category: str = "general"
    model: str | None = None
    """Background removal model; ``None`` picks one by ``category``."""
    alpha_sharpening: float = 0.5
    """0 keeps the model's alpha as is, 1 makes the edge binary."""

    image_format: str = "webp"
    video_format: str = "webm"
    compression: str = "balanced"

    caption_all_names: bool = False
    """Caption every image, even those whose file name is already meaningful."""

    confidence_threshold: float = 0.85
    vlm_fallback: bool = False

    use_gpu: bool = True
    workers: int = 1
    skip_existing: bool = True
