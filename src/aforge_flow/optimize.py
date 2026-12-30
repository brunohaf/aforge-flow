"""Image and video transcoding."""

import subprocess
from functools import cache
from pathlib import Path

from PIL import Image

from aforge_flow.config import Config
from aforge_flow.media import is_done, is_image, output_path

IMAGE_QUALITY = {"lossless": 95, "high_quality": 85, "balanced": 75, "aggressive": 60}

# Each encoder has its own quality scale, and lower is better in all of them.
AV1_CQ = {"lossless": 24, "high_quality": 30, "balanced": 36, "aggressive": 44}
CRF = {"lossless": 18, "high_quality": 22, "balanced": 28, "aggressive": 35}
VP9_CPU_USED = {"lossless": 1, "high_quality": 2, "balanced": 4, "aggressive": 5}
X264_PRESET = {
    "lossless": "slower",
    "high_quality": "slow",
    "balanced": "medium",
    "aggressive": "fast",
}

VIDEO_TIMEOUT_SECONDS = 3600


def optimize(config: Config, source: Path) -> Path:
    """Write ``<name>_optimized.<format>`` for *source* and return its path."""
    suffix = config.image_format if is_image(source) else config.video_format
    output = output_path(config, source, f"{source.stem}_optimized.{suffix}")
    if is_done(config, output):
        return output
    if is_image(source):
        _optimize_image(config, source, output)
    else:
        _optimize_video(config, source, output)
    return output


def _optimize_image(config: Config, source: Path, output: Path) -> None:
    with Image.open(source) as opened:
        image: Image.Image = opened
        if config.image_format == "jpeg" and image.mode == "RGBA":
            image = Image.new("RGB", opened.size, "white")
            image.paste(opened, mask=opened.getchannel("A"))
        image.save(output, quality=IMAGE_QUALITY[config.compression], optimize=True)


def _optimize_video(config: Config, source: Path, output: Path) -> None:
    command = ["ffmpeg", "-i", str(source), *video_options(config), "-y", str(output)]
    try:
        subprocess.run(
            command, check=True, capture_output=True, text=True, timeout=VIDEO_TIMEOUT_SECONDS
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"FFmpeg failed: {error.stderr}") from error


def video_options(config: Config) -> list[str]:
    """Return the FFmpeg codec options. WebM only accepts Opus or Vorbis audio, not AAC."""
    level = config.compression
    if config.video_format != "webm":
        video = f"-c:v libx264 -crf {CRF[level]} -preset {X264_PRESET[level]}"
        return f"{video} -c:a aac -b:a 128k".split()
    if config.use_gpu and has_encoder("av1_nvenc"):
        video = f"-c:v av1_nvenc -preset p5 -rc vbr -cq {AV1_CQ[level]} -b:v 0 -pix_fmt yuv420p"
    else:
        video = (
            f"-c:v libvpx-vp9 -crf {CRF[level]} -b:v 0 -row-mt 1 "
            f"-deadline good -cpu-used {VP9_CPU_USED[level]}"
        )
    return f"{video} -c:a libopus -b:a 128k".split()


@cache
def has_encoder(name: str) -> bool:
    """Return whether FFmpeg can encode with *name* on this machine.

    Encodes one blank frame, because ``ffmpeg -encoders`` also lists NVENC encoders that the
    GPU does not support (AV1 needs an RTX 40 or newer).
    """
    source = "-f lavfi -i color=size=256x256:rate=1 -frames:v 1"
    command = f"ffmpeg -loglevel error {source} -c:v {name} -f null -".split()
    return subprocess.run(command, capture_output=True, timeout=30).returncode == 0
