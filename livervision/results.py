"""Export paired image scores and equal-patient summaries for external plotting."""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

from livervision.io import ExperimentPaths, create_new_directory, read_json, require, write_json, write_csv


def grouped_means(rows, keys, metrics):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    result = []
    for key, values in sorted(groups.items()):
        entry = dict(zip(keys, key))
        entry['n_images'] = sum(int(v.get('n_images', 1)) for v in values)
        for metric in metrics:
            numbers = [float(v[metric]) for v in values]
            require(all(map(math.isfinite, numbers)), f'Nonfinite {metric}')
            entry[metric] = sum(numbers) / len(numbers)
        result.append(entry)
    return result


def summarize(work, dataset):
    layout = ExperimentPaths(Path(work), dataset)
    output_dir = create_new_directory(layout.results())
    coverage = dict(dataset=dataset, segmentation=[], image_metrics=[])
    for kind, root, metrics, condition in (
        ('segmentation', layout.base()/'segmentation', ['dice','iou','nsd_2px'], 'condition'),
        ('image_metrics', layout.base()/'image_metrics', ['lpips','dreamsim'], 'method'),
    ):
        rows = []
        kid_scores = {}
        for file in sorted(root.glob('*/fold_*/per_image.csv')):
            proof = read_json(file.with_name('complete.json' if kind == 'segmentation' else 'metrics.json'))
            if proof.get('technical_only'):
                continue
            with file.open(newline='') as stream:
                part = list(csv.DictReader(stream))
            require(part, f'Empty completed output: {file}')
            if kind == 'image_metrics':
                key = part[0][condition], int(part[0]['fold'])
                require((proof['dataset'], proof['method'], int(proof['fold']), int(proof['n_images'])) ==
                        (dataset, *key, len(part)), 'Image metric summary and per-image cohort differ')
                require(all(math.isfinite(float(proof[k])) for k in ('kid_mean', 'kid_std')),
                        'Nonfinite completed fold KID')
                kid_scores[key] = dict(kid_mean=float(proof['kid_mean']),
                                       kid_subset_std=float(proof['kid_std']))
            coverage[kind].append(dict(condition=part[0][condition], fold=int(part[0]['fold']), n_images=len(part)))
            rows.extend(part)
        if not rows:
            continue
        keys = ['dataset', condition, 'fold']
        identifiers = [tuple(row[k] for k in keys+['case_id']) for row in rows]
        require(len(identifiers) == len(set(identifiers)), 'Duplicate case result')
        patient = grouped_means(rows, keys+['patient_id'], metrics)
        image_mean = grouped_means(rows, keys, metrics)
        patient_mean = grouped_means(patient, keys, metrics)
        folds = []
        for image, equal_patient in zip(image_mean, patient_mean):
            require(all(image[k] == equal_patient[k] for k in keys), 'Grouping mismatch')
            folds.append(dict(**{k:image[k] for k in keys}, n_images=image['n_images'],
                n_patients=sum(all(p[k] == image[k] for k in keys) for p in patient),
                **{f'image_mean_{m}':image[m] for m in metrics},
                **{f'patient_mean_{m}':equal_patient[m] for m in metrics}))
            if kind == 'image_metrics':
                folds[-1].update(kid_scores[image[condition], int(image['fold'])])
        write_csv(output_dir/f'{kind}_per_image.csv', rows)
        write_csv(output_dir/f'{kind}_per_patient.csv', patient)
        write_csv(output_dir/f'{kind}_per_fold.csv', folds)
        if kind == 'segmentation':
            baseline = {(r['fold'],r['case_id']):r for r in rows if r['condition'] == 'baseline'}
            cohorts = defaultdict(set)
            for row in rows:
                cohorts[row['condition'],row['fold']].add(row['case_id'])
            for (name,fold),cases in cohorts.items():
                require(name == 'baseline' or cases == cohorts['baseline',fold],
                        'Baseline and augmented evaluation cohorts differ')
            deltas = []
            for row in rows:
                if row['condition'] == 'baseline':
                    continue
                key = row['fold'],row['case_id']
                require(key in baseline, 'Augmented result lacks a paired baseline')
                base = baseline[key]
                require(row['patient_id'] == base['patient_id'], 'Patient mismatch')
                deltas.append(dict(**{k:row[k] for k in keys+['case_id','patient_id']},
                    **{f'baseline_{m}':float(base[m]) for m in metrics},
                    **{f'augmented_{m}':float(row[m]) for m in metrics},
                    **{f'delta_{m}':float(row[m])-float(base[m]) for m in metrics}))
            if deltas:
                write_csv(output_dir/'segmentation_paired_deltas.csv', deltas)
    coverage['complete_segmentation_comparison'] = {(x['condition'],x['fold']) for x in coverage['segmentation']} == {
        (method,fold) for method in ('baseline','siamese','sdcn','adc') for fold in range(5)}
    coverage['complete_generator_comparison'] = {(x['condition'],x['fold']) for x in coverage['image_metrics']} == {
        (method,fold) for method in ('siamese','sdcn','adc') for fold in range(5)}
    coverage['patient_ids'] = 'Supplied patient/directory IDs; clinical identity requires data-owner confirmation.'
    references = []
    for file in sorted((layout.base()/'real_reference').glob('fold_*/metrics.json')):
        row = read_json(file)
        if row.get('technical_only'):
            continue
        require(row['dataset'] == dataset, 'Reference dataset differs')
        require(all(math.isfinite(float(row[k])) for k in ('kid_mean', 'kid_std')), 'Nonfinite reference KID')
        references.append(dict(dataset=dataset, fold=int(row['fold']), n_images=int(row['n_images']),
            kid_mean=float(row['kid_mean']), kid_subset_std=float(row['kid_std']),
            reference_split=row['reference_split'], training_split=row['training_split'],
            sampling_seed=row['sampling_seed'], kid_estimator_seed=row['kid_estimator_seed'],
            train_includes_dataset_augmentations=row['train_includes_dataset_augmentations']))
    if references:
        require(len(references) == len({x['fold'] for x in references}), 'Duplicate reference fold')
        write_csv(output_dir/'real_reference_per_fold.csv', references)
    coverage['real_reference_folds'] = [x['fold'] for x in references]
    coverage['complete_real_reference'] = set(coverage['real_reference_folds']) == set(range(5))
    coverage['kid'] = ('Saved fold KID is included in image_metrics_per_fold.csv; subset standard deviation '
                       'is not patient uncertainty. Patient KID is outside this package.')
    write_json(output_dir/'coverage.json', coverage)
    return output_dir
