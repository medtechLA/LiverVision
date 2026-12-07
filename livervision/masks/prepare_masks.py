"""Shared, A-only conditioning masks for the three augmentation methods."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
from PIL import Image

from livervision.config import preset
from livervision.data.prepare_data import load_manifest, segmentation_records
from livervision.io import ExperimentPaths, create_new_directory, read_json, require, write_json, file_sha256
from livervision.splits import patient_id, roles


def prepare_masks(manifest, work, fold, *, artifact=None, new_masks=False, config=None):
    value = load_manifest(manifest)
    dataset = value['dataset']
    settings = preset(dataset, config)['masks']
    assignment = roles(value['patient_groups'], fold)
    real = segmentation_records(manifest, fold, training=True)
    a_cases = [x for x in real if x['patient_id'] in assignment['A']]
    output_dir = ExperimentPaths(Path(work),dataset).masks(fold)
    require(artifact or new_masks or dataset == 'ols',
        'Exact DSAD replay needs --artifact. Use --new-masks only for a new A-only deformation draw.')
    evidence = None
    if artifact:
        artifact = Path(artifact).resolve()
        evidence = read_json(artifact)
        require(evidence['dataset'] == dataset and evidence['fold'] == fold, 'Mask artifact dataset/fold mismatch')
        require(evidence['roles'] == assignment, 'Mask artifact patient roles differ')
        require(evidence['conditioning_resolution'] == settings['conditioning_resolution'], 'Conditioning resolution differs')
        require(len(evidence['cases']) == len(real), 'Need one synthetic mask per real A+B training image')
        statistics = {patient_id(p) for p in evidence.get('statistics_patients', [])}
        require(statistics <= set(assignment['A']), 'Mask statistics include B/C')
        require(not evidence.get('failure_scores_used', False), 'Failure-informed masks are outside this paper protocol')
        if dataset == 'ols':
            require(statistics == set(assignment['A']), 'OLS artifact needs complete A-only fitting ancestry')
        for row in evidence['cases']:
            ancestry = {patient_id(p) for p in row.get('source_patient_ids', [])}
            if dataset == 'dsad':
                require(ancestry and ancestry <= set(assignment['A']), 'DSAD mask ancestry is missing or includes B/C')
    output_dir = create_new_directory(output_dir)
    (output_dir / 'conditioning').mkdir()
    (output_dir / 'labels').mkdir()
    rng = np.random.default_rng(settings['seed'])
    if not artifact and dataset == 'ols':
        from livervision.masks.mask_generation import measure_mask_shape, calibrate_mask_area, generate_mask
        from livervision.masks.shape_statistics import summarize_shape_statistics, settings_from_statistics
        stats = []
        for row in a_cases:
            with Image.open(row['rgb_label']) as im:
                stats.append(measure_mask_shape((np.asarray(im)>0).astype('uint8')*255))
        require(stats, 'No A masks for shape statistics')
        target = summarize_shape_statistics(stats)
        params, fit = calibrate_mask_area(settings_from_statistics(target), target['area_frac']['mean'],
            resolution=360, n=200, seed=42, iters=12)
        write_json(output_dir / 'shape_profile.json', dict(params=dataclasses.asdict(params), target=target, fit=fit,
             statistics_patients=assignment['A'], statistics_cases=[x['case_id'] for x in a_cases],
             failure_scores_used=False, seed=42))
    elif not artifact:
        from livervision.masks.mask_deformation import MaskDeformationSettings, deform_mask, _load_mask
        params = MaskDeformationSettings(**settings['deformation_params'])
        order = rng.permutation(len(a_cases))
    rows = []
    for i in range(len(real)):
        if artifact:
            source = evidence['cases'][i]
            path = Path(source['conditioning'])
            if not path.is_absolute():
                path = artifact.parent / path
            require(file_sha256(path) == source['conditioning_sha256'], 'Conditioning artifact changed')
            with Image.open(path) as im:
                mask = np.asarray(im.convert('L'))
            require(mask.shape == (settings['conditioning_resolution'],)*2, 'Artifact mask grid differs')
            require(set(np.unique(mask)) <= {0,255}, 'Conditioning masks must contain 0/255')
            ancestry = source.get('source_patient_ids', [])
            case = source['case_id']
        elif dataset == 'ols':
            mask = generate_mask(settings['conditioning_resolution'], params, rng)
            ancestry = assignment['A']
            case = f'synth_ols_g{fold}_{i:06d}'
        else:
            source = a_cases[int(order[i % len(order)])]
            mask = deform_mask(_load_mask(Path(source['rgb_label']), settings['conditioning_resolution']), rng, params)
            ancestry = [source['patient_id']]
            case = f'synth_dsad_g{fold}_{i:06d}'
        require(case.replace('_','').isalnum(), 'Unsafe synthetic case ID')
        conditioning_path, label_path = output_dir / 'conditioning' / f'{case}.png', output_dir / 'labels' / f'{case}.png'
        require(not conditioning_path.exists(), 'Duplicate synthetic case ID')
        Image.fromarray(mask).save(conditioning_path)
        label = np.asarray(Image.fromarray(mask).resize((settings['saved_resolution'],)*2, Image.Resampling.NEAREST))>127
        Image.fromarray(label.astype('uint8')).save(label_path)
        if artifact and source.get('label_sha256'):
            require(file_sha256(label_path) == source['label_sha256'], 'Reconstructed artifact label differs')
        rows.append(dict(case_id=case, conditioning=str(conditioning_path), label=str(label_path),
            source_patient_ids=ancestry, conditioning_sha256=file_sha256(conditioning_path), label_sha256=file_sha256(label_path)))
    write_json(output_dir / 'masks.json', dict(dataset=dataset, fold=fold, roles=assignment, cases=rows,
        statistics_patients=assignment['A'] if dataset == 'ols' else [], failure_scores_used=False,
        conditioning_resolution=settings['conditioning_resolution'], saved_resolution=settings['saved_resolution'],
        seed=settings['seed'], input_manifest_sha256=file_sha256(manifest),
        source_artifact_sha256=file_sha256(artifact) if artifact else None,
        exact_paper_masks=bool(artifact), new_deformation_draw=dataset == 'dsad' and not artifact))
    return output_dir / 'masks.json'
