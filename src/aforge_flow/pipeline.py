"""Run the enabled steps over every file in the input folder."""

import hashlib
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from aforge_flow.background import BackgroundRemover
from aforge_flow.classify import Classifier
from aforge_flow.config import Config
from aforge_flow.media import find_media, is_image
from aforge_flow.models import VisionModel
from aforge_flow.naming import Renamer
from aforge_flow.optimize import optimize

log = logging.getLogger(__name__)


@dataclass
class Summary:
    """What happened to each input file."""

    outputs: dict[Path, Path] = field(default_factory=dict)
    failures: dict[Path, str] = field(default_factory=dict)
    duplicates: list[Path] = field(default_factory=list)


class Pipeline:
    """The enabled steps, with their models loaded."""

    def __init__(self, config: Config) -> None:
        self._config = config
        vision_model = VisionModel(config.use_gpu)
        self._renamer = Renamer(config, vision_model) if config.rename else None
        self._background_remover = BackgroundRemover(config) if config.remove_background else None
        self._classifier = Classifier(config, vision_model) if config.classify else None

    def process(self, source: Path) -> Path:
        """Run every step on *source* and return the last file written."""
        named = self._renamer(source) if self._renamer and is_image(source) else source
        output = named
        if self._background_remover and is_image(source):
            output = self._background_remover(output)
        if self._config.optimize:
            output = optimize(self._config, output)
        if self._classifier and is_image(source):
            self._classifier(named)
        return output


def run(config: Config) -> Summary:
    """Process every media file in the input folder. One bad file never stops the rest."""
    summary = Summary()
    files, summary.duplicates = split_duplicates(find_media(config.input_dir))
    if not files:
        log.warning("No images or videos found in %s", config.input_dir)
        return summary

    pipeline = Pipeline(config)
    with ThreadPoolExecutor(config.workers) as executor, logging_redirect_tqdm():
        futures = {executor.submit(pipeline.process, file): file for file in files}
        for future in tqdm(as_completed(futures), total=len(files), unit="file"):
            source = futures[future]
            try:
                summary.outputs[source] = future.result()
            except Exception as error:
                log.exception("Failed: %s", source)
                summary.failures[source] = str(error)
    return summary


def split_duplicates(files: list[Path]) -> tuple[list[Path], list[Path]]:
    """Separate the first file with each content from its byte-identical copies."""
    seen: set[str] = set()
    unique: list[Path] = []
    duplicates: list[Path] = []
    for path in files:
        with path.open("rb") as content:
            digest = hashlib.file_digest(content, "sha256").hexdigest()
        (duplicates if digest in seen else unique).append(path)
        seen.add(digest)
    return unique, duplicates
