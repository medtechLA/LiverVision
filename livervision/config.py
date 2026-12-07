"""Explicit paper presets; data paths and runtime controls stay separate."""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

from livervision.model_settings import GeneratorSettings
from livervision.io import read_json, require

METHODS = ('siamese', 'sdcn', 'adc')
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


@dataclasses.dataclass
class GeneratorConfig:
    dataset_layout: str
    models: dict
    prompt: str
    seed: int = 42
    eval_resolution: int = 256
    kid_subset_size: int = 50
    kid_subsets: int = 50
    val_gen_amount: int = 150
    device: str = 'cuda'
    technical_max_updates: int | None = None


def preset(dataset, config=None):
    path = Path(config) if config else Path(__file__).parent / 'presets' / f'{dataset}.json'
    value = read_json(path)
    require(value['dataset'] == dataset, 'Preset and dataset differ')
    require(set(value['models']) == set(METHODS), 'Expected the three paper generators')
    return value


def generator_config(dataset, fold, weights, *, config=None, device='cuda'):
    require(fold in range(5), 'Fold must be 0..4')
    values = preset(dataset, config)
    models = {}
    fields = {f.name for f in dataclasses.fields(GeneratorSettings)}
    for method, entry in values['models'].items():
        raw = dict(entry['settings'], **entry['fold_overrides'].get(str(fold), {}))
        require(set(raw) <= fields, f'Unknown {method} settings fields: {set(raw)-fields}')
        for key in ('start_ckpt', 'model_config_yaml'):
            if raw.get(key) is not None:
                raw[key] = raw[key].replace('${weights}', str(Path(weights).resolve())).replace('${package}', str(PACKAGE_ROOT))
        models[method] = GeneratorSettings(**raw)
    shared = values['shared']
    return GeneratorConfig(dataset_layout=dataset, models=models,
        prompt=shared['prompt'], seed=shared['seed'], eval_resolution=shared['eval_resolution'],
        kid_subset_size=shared['kid_subset_size'], kid_subsets=shared['kid_subsets'],
        val_gen_amount=shared['val_gen_amount'], device=device)


def scientific_config(run_config):
    value = dataclasses.asdict(run_config)
    for key in ('device', 'technical_max_updates'):
        value.pop(key)
    for model_settings in value['models'].values():
        # Locations are not scientific parameters; file hashes are recorded separately.
        model_settings.pop('start_ckpt', None)
        model_settings.pop('model_config_yaml', None)
    return value


def config_hash(run_config):
    return hashlib.sha256(json.dumps(scientific_config(run_config), sort_keys=True).encode()).hexdigest()
