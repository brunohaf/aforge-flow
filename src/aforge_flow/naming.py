"""Meaningful file names, from the source name or from what the picture shows."""

import logging
import re
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from aforge_flow.config import Config
from aforge_flow.media import is_done, output_path
from aforge_flow.models import VisionModel
from aforge_flow.taxonomy import creature_names

log = logging.getLogger(__name__)

MAX_SLUG_WORDS = 5

MAX_REPLICA_DISTANCE = 5
"""Perceptual hashes (64 bits) that differ by at most this many bits are the same picture."""

FILLER_WORDS = frozenset(
    "a an the of with and is are this that his her their to in on at as it for person man woman "
    "character portrait image picture photo illustration artwork drawing render rendering there "
    "who wearing standing sitting some they".split()
)

PIPELINE_WORDS = frozenset(
    "nobg no bg rembg cutout cutouts alpha transparent optimized optimised optim opt scaled "
    "upscaled resized final copy edit edited v1 v2 webp png jpg jpeg".split()
)
"""Words that tools append to file names."""

NAME_PROMPT = """\
You are naming fantasy tabletop RPG artwork. In 2 to 4 words, give a short Dungeons & Dragons \
style name for the main subject. Prefer fantasy creatures over real-world references. Reply \
with only the name as lowercase hyphen-separated words, no punctuation.

Prefer the closest matching name from this reference list of known creatures (grouped by type). \
If the subject clearly matches one, reply with that exact name. Only if nothing fits, give a \
short 2-4 word name.
{names}"""


@dataclass
class _Picture:
    """A distinct picture and how many copies of it were seen in this run."""

    hash: int
    slug: str
    copies: int = 0


class Renamer:
    """Copy each image to ``<slug>-<n>.<ext>``. Copies of one picture share the slug."""

    def __init__(self, config: Config, vision_model: VisionModel) -> None:
        self._config = config
        self._vision_model = vision_model
        self._lock = threading.Lock()
        self._pictures: list[_Picture] = []

    def __call__(self, source: Path) -> Path:
        """Copy *source* under its new name and return the new path."""
        with Image.open(source) as opened:
            image = opened.convert("RGB")
        with self._lock:
            picture = self._find_or_add(source, image)
            picture.copies += 1
            output = self._next_free_path(source, picture)
            if not is_done(self._config, output):
                shutil.copy2(source, output)
        return output

    def _find_or_add(self, source: Path, image: Image.Image) -> _Picture:
        image_hash = perceptual_hash(image)
        closest = min(self._pictures, key=lambda p: (p.hash ^ image_hash).bit_count(), default=None)
        if closest and (closest.hash ^ image_hash).bit_count() <= MAX_REPLICA_DISTANCE:
            return closest

        slug = None if self._config.caption_all_names else slug_from_name(source.stem)
        if slug is None:
            caption = self._vision_model.ask(image, name_prompt())
            log.info("%s shows: %s", source.name, caption)
            slug = slug_from_caption(caption)
        picture = _Picture(image_hash, self._unused_slug(slug))
        self._pictures.append(picture)
        return picture

    def _unused_slug(self, slug: str) -> str:
        """Tell apart different pictures that got the same slug."""
        used = {picture.slug for picture in self._pictures}
        candidate, number = slug, 2
        while candidate in used:
            candidate, number = f"{slug}-alt{number}", number + 1
        return candidate

    def _next_free_path(self, source: Path, picture: _Picture) -> Path:
        number = picture.copies
        while True:
            name = f"{picture.slug}-{number}{source.suffix}"
            output = output_path(self._config, source, name)
            if self._config.skip_existing or not output.exists():
                return output
            number += 1


def name_prompt() -> str:
    """Return the naming instruction, with the known creature names as a hint."""
    lines = (f"{kind}: {', '.join(names)}" for kind, names in creature_names().items())
    return NAME_PROMPT.format(names="\n".join(lines))


def slug_from_name(stem: str) -> str | None:
    """Return a slug from a file name, or ``None`` if the name says nothing about the picture."""
    words = [w for w in _words(stem) if w not in PIPELINE_WORDS and not _is_machine_id(w)]
    if not any(len(word) >= 3 and not word.isdigit() for word in words):
        return None
    return _join(words) or None


def slug_from_caption(caption: str) -> str:
    """Return a slug from a model's caption."""
    return _join(_words(caption)) or "image"


def perceptual_hash(image: Image.Image) -> int:
    """Return a 64-bit difference hash, which survives resizing and light noise."""
    small = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = np.asarray(small)
    return int.from_bytes(np.packbits(pixels[:, :-1] > pixels[:, 1:]).tobytes(), "big")


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _join(words: list[str]) -> str:
    return "-".join([word for word in words if word not in FILLER_WORDS][:MAX_SLUG_WORDS])


def _is_machine_id(word: str) -> bool:
    """Recognize long numeric IDs and hex digests."""
    return re.fullmatch(r"\d{6,}|[0-9a-f]{16,}", word) is not None
