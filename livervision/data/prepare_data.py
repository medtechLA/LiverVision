"""Portable source manifests, fixed views and RGB segmentation data preparation."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
from PIL import Image

from livervision.data.preprocessing import (
    IMG_EXTS, GeneratorFoldData, ImageMaskPrompt, clean_mask_components, index_pairs,
    is_augmented, liver_crop, mask_fg_threshold,
)
from livervision.io import create_new_directory, read_json, require, write_json, file_sha256
from livervision.splits import patient_id, roles, validate_groups, verify_role_contract

VIEWS = ('generator_train', 'generator_evaluate', 'segmentation')


def load_manifest(path, *, check_files=False):
    path = Path(path).resolve()
    value = read_json(path)
    require(value.get('schema_version') == 1, 'Expected dataset manifest schema_version=1')
    require(value.get('dataset') in ('dsad', 'ols'), 'Unknown dataset')
    groups = validate_groups(value['patient_groups'])
    allowed = {p for group in groups for p in group}
    cases = value['cases']
    require(cases and len(cases) == len({x['case_id'] for x in cases}), 'Empty or duplicate case IDs')
    for row in cases:
        require(re.fullmatch(r'[A-Za-z0-9_-]+', row['case_id']), 'Case IDs must be safe unique identifiers')
        row['patient_id'] = patient_id(row['patient_id'])
        require(row['patient_id'] in allowed, 'Case patient absent from the five groups')
        require(all(type(row.get(v)) is bool for v in VIEWS), 'Declare all three case-view flags explicitly')
        for key in ('image', 'mask', 'rgb_image', 'rgb_label', 'segmentation_image', 'segmentation_label'):
            if row.get(key):
                original = Path(row[key]).expanduser()
                row[key] = str((path.parent / original).resolve() if not original.is_absolute() else original.resolve())
                if check_files:
                    require(Path(row[key]).is_file(), f'Missing {key}: {row[key]}')
    for view in VIEWS:
        present = {x['patient_id'] for x in cases if x[view]}
        require(present == allowed, f'{view} does not cover every supplied patient')
    value['patient_groups'] = groups
    value['_manifest_path'] = str(path)
    value['_manifest_sha256'] = file_sha256(path)
    return value


def index_sources(dataset, root, groups, output):
    """Index native DSAD or OLS pv_png/liver_masks_pv data, without moving it."""
    root = Path(root).resolve()
    groups = validate_groups(groups)
    allowed = {p for group in groups for p in group}
    pairs = []
    unpaired_images = []
    if dataset == 'dsad':
        for pid, values in sorted(index_pairs(root).items()):
            if patient_id(pid) not in allowed:
                continue
            for mask, image in values:
                stem = image.stem
                # Preserve both original naming styles: 03_image16 and
                # liver_03_16 are distinct cases in the published source.
                case = stem if stem.startswith(f'liver_{pid}_') else f'liver_{pid}_{stem}'
                pairs.append((patient_id(pid), case, image, mask, is_augmented(image.name)))
    else:
        # A supplied directory ID is the grouping key. It is not proof of clinical identity.
        for patient in sorted(root.iterdir()):
            if not patient.is_dir():
                continue
            m = re.search(r'(\d+)$', patient.name)
            if not m or patient_id(m[1]) not in allowed:
                continue
            pid = patient_id(m[1])
            sequences = ([patient] if (patient / 'pv_png').is_dir() else
                         [p for p in sorted(patient.iterdir()) if p.is_dir() and re.fullmatch(r'pat\d+_\d+', p.name, re.I)])
            for sequence in sequences:
                image_dir, mask_dir = sequence / 'pv_png', sequence / 'liver_masks_pv'
                if not image_dir.is_dir() or not mask_dir.is_dir():
                    continue
                images = [p for p in sorted(image_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMG_EXTS]
                mask_files = [p for p in sorted(mask_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMG_EXTS]
                require(len(images) == len({p.stem for p in images}), 'Ambiguous source image stem')
                require(len(mask_files) == len({p.stem for p in mask_files}), 'Ambiguous source mask stem')
                masks = {p.stem:p for p in mask_files}
                for image in images:
                    if image.stem not in masks:
                        unpaired_images.append(str(image))
                        continue
                    suffix = re.sub(r'[^A-Za-z0-9_]', '_', sequence.name)
                    case = f'liver_{pid}_{suffix}_{image.stem}'
                    pairs.append((pid, case, image, masks[image.stem], False))
    require(pairs, 'No native image/mask pairs found')
    cases, seen = [], set()
    for pid, case, image, mask, augmented in pairs:
        with Image.open(mask) as im:
            foreground = np.asarray(im.convert('L')) > mask_fg_threshold(dataset)
        has_liver = bool((clean_mask_components(foreground) if dataset == 'ols' else foreground).any())
        digest = hashlib.md5(image.read_bytes()).hexdigest()
        duplicate = (pid, digest) in seen
        if not augmented:
            seen.add((pid, digest))
        cases.append(dict(case_id=case, patient_id=pid, image=str(image), mask=str(mask),
            generator_train=has_liver if dataset == 'ols' else True,
            generator_evaluate=not augmented, selection_usable=has_liver if dataset == 'ols' else True,
            segmentation=not augmented and has_liver and (dataset == 'ols' or not duplicate),
            augmented=augmented, has_liver=has_liver))
    require(not Path(output).exists(), 'Manifest already exists')
    value = dict(schema_version=1, dataset=dataset, patient_groups=groups, cases=cases,
                 unpaired_images=unpaired_images,
                 prepared=False, views_note='Generator evaluation retains originals. Segmentation excludes empty labels and DSAD offline augmentations/exact per-ID duplicates; OLS retains its recorded frame cohort. Inspect against the released cohort manifest for exact historical membership.')
    write_json(output, value)
    load_manifest(output, check_files=True)
    print({v:sum(x[v] for x in cases) for v in VIEWS}, flush=True)


def prepare(manifest, output):
    value = load_manifest(manifest, check_files=True)
    output_dir = create_new_directory(output)
    (output_dir / 'images').mkdir()
    (output_dir / 'labels').mkdir()
    size = 512 if value['dataset'] == 'dsad' else 360
    evidence = []
    for row in value['cases']:
        if not row['segmentation']:
            continue
        image_path = Path(row.get('segmentation_image', row['image']))
        label_path = Path(row.get('segmentation_label', row['mask']))
        with Image.open(image_path) as im:
            rgb = np.asarray(im.convert('RGB'))
        with Image.open(label_path) as im:
            raw = np.asarray(im.convert('L'))
        if row.get('segmentation_label'):
            require(set(np.unique(raw)) <= {0, 1}, 'Prepared segmentation labels must be 0/1')
            label = raw > 0
            require(rgb.shape == (size,size,3) and label.shape == (size,size), 'Prepared grid differs')
        else:
            label = raw > mask_fg_threshold(value['dataset'])
            require(rgb.shape[:2] == label.shape, 'Raw image/mask grid mismatch')
            if value['dataset'] == 'ols':
                label = clean_mask_components(label)
                rgb, label = liver_crop(rgb, label, is_train=False)
            else:
                rgb = np.asarray(Image.fromarray(rgb).resize((size,size), Image.Resampling.LANCZOS))
                label = np.asarray(Image.fromarray(label.astype('uint8')).resize((size,size), Image.Resampling.NEAREST)) > 0
        require(label.any(), 'Segmentation view contains an empty label')
        prepared_image_path, prepared_label_path = output_dir / 'images' / f"{row['case_id']}.png", output_dir / 'labels' / f"{row['case_id']}.png"
        Image.fromarray(rgb).save(prepared_image_path)
        Image.fromarray(label.astype('uint8')).save(prepared_label_path)
        row.update(rgb_image=str(prepared_image_path), rgb_label=str(prepared_label_path))
        evidence.append(dict(case_id=row['case_id'], patient_id=row['patient_id'],
            image_source_sha256=file_sha256(image_path), label_source_sha256=file_sha256(label_path),
            image_sha256=file_sha256(prepared_image_path), label_sha256=file_sha256(prepared_label_path)))
    value = {k:v for k,v in value.items() if not k.startswith('_')}
    value.update(prepared=True, source_manifest_sha256=file_sha256(manifest),
                 rgb_resolution=size, prepared_files=evidence)
    write_json(output_dir / 'dataset.json', value)
    load_manifest(output_dir / 'dataset.json', check_files=True)
    print(dict(prepared=str(output_dir / 'dataset.json'), segmentation_cases=len(evidence)), flush=True)


def fold_records(manifest, fold, role, view):
    value = load_manifest(manifest)
    members = set(roles(value['patient_groups'], fold)[role])
    # Keep manifest order: it is part of native validation selection and RNG batching.
    return [x for x in value['cases'] if x[view] and x['patient_id'] in members
            and (role != 'B' or x.get('selection_usable', True))]


def fold_data(manifest, fold, run_config):
    value = load_manifest(manifest)
    role = roles(value['patient_groups'], fold)
    subsets = [fold_records(manifest,fold,k,v) for k,v in
               [('A','generator_train'),('B','generator_evaluate'),('C','generator_evaluate')]]
    require(all(subsets), 'An empty generator role cannot be trained/evaluated')
    verify_role_contract(role, *[{x['patient_id'] for x in rows} for rows in subsets])
    triples = [[ImageMaskPrompt(Path(x['mask']), Path(x['image']), run_config.prompt) for x in rows] for rows in subsets]
    return GeneratorFoldData(fold_name=f'fold_{fold}', train=triples[0], val=triples[1], test=triples[2])


def segmentation_records(manifest, fold, *, training):
    value = load_manifest(manifest)
    require(value.get('prepared'), 'Run prepare first')
    assignment = roles(value['patient_groups'],fold)
    allowed = set(assignment['A'] + assignment['B'] if training else assignment['C'])
    return [x for x in value['cases'] if x['segmentation'] and x['patient_id'] in allowed]
