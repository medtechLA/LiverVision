"""Small shared I/O helpers and the configurable output layout."""
from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import math
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(_json_safe(value), indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def write_csv(path, rows):
    require(bool(rows), 'No rows to export')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def create_new_directory(path):
    path = Path(path)
    require(not path.exists(), f'Output already exists: {path}. Inspect it; use a different work directory for a new attempt.')
    path.mkdir(parents=True)
    return path


@dataclasses.dataclass(frozen=True)
class ExperimentPaths:
    """All public output-folder names live here so later renames remain local."""
    root: Path
    dataset: str

    def base(self):
        return Path(self.root).resolve() / self.dataset

    def generator(self, method, fold):
        return self.base() / 'generators' / method / f'fold_{fold}'

    def image_evaluation(self, method, fold):
        return self.base() / 'image_metrics' / method / f'fold_{fold}'

    def masks(self, fold):
        return self.base() / 'masks' / f'fold_{fold}'

    def pool(self, method, fold):
        return self.base() / 'synthetic' / method / f'fold_{fold}'

    def segmenter(self, method, fold):
        return self.base() / 'segmentation' / method / f'fold_{fold}'

    def nnunet(self):
        return self.base() / 'nnunet'

    def results(self):
        return self.base() / 'results'
