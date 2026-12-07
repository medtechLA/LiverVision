"""RGB nnU-Net datasets and training-only, shared per-fold plans."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from livervision.config import preset
from livervision.data.prepare_data import load_manifest, segmentation_records
from livervision.io import ExperimentPaths, create_new_directory, read_json, require, write_json, file_sha256
from livervision.splits import roles, segmentation_roles

CONDITIONS = ('baseline','siamese','sdcn','adc')


def identity(dataset,condition,fold):
    require(dataset in ('dsad','ols') and condition in CONDITIONS and fold in range(5), 'Invalid segmentation run')
    number = (500 if dataset == 'dsad' else 600) + 4*fold + CONDITIONS.index(condition)
    return number,f'Dataset{number}_{dataset.upper()}_{condition}_fold{fold}'


def environment(layout):
    root = layout.nnunet()
    return dict(os.environ,nnUNet_raw=str(root/'raw'),nnUNet_preprocessed=str(root/'preprocessed'),
        nnUNet_results=str(root/'models'),nnUNet_compile='f',nnUNet_n_proc_DA='4',
        nnUNet_wandb_enabled='0',OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='1')


def prepare_dataset(manifest,work,condition,fold):
    value = load_manifest(manifest,check_files=True)
    dataset = value['dataset']
    layout = ExperimentPaths(Path(work),dataset)
    number,name = identity(dataset,condition,fold)
    real = segmentation_records(manifest,fold,training=True)
    test = segmentation_records(manifest,fold,training=False)
    assignment = roles(value['patient_groups'],fold)
    segmentation_roles(assignment,{x['patient_id'] for x in real},{x['patient_id'] for x in test})
    selected = [{'case_id':x['case_id'],'image':x['rgb_image'],'mask':x['rgb_label'],'synthetic':False} for x in real]
    pool_hash = None
    if condition != 'baseline':
        pool_path = layout.pool(condition,fold)/'pool.json'
        pool = read_json(pool_path)
        require(not pool.get('technical_only') or value.get('technical_only'), 'Technical pool cannot enter a paper dataset')
        require(pool['dataset'] == dataset and pool['fold'] == fold and pool['method'] == condition,'Wrong synthetic pool')
        require(len(pool['cases']) == len(real),'Augmentation must contain +100% synthetic cases')
        masks_path = layout.masks(fold)/'masks.json'
        require(pool['masks_sha256'] == file_sha256(masks_path),'Synthetic masks differ from the shared masks')
        for row in pool['cases']:
            require(file_sha256(row['image']) == row['image_sha256'] and file_sha256(row['mask']) == row['label_sha256'],
                    'Synthetic photo/label changed')
            selected.append(dict(case_id=row['case_id'],image=row['image'],mask=row['mask'],synthetic=True))
        pool_hash = file_sha256(pool_path)
    ids = [x['case_id'] for x in selected]
    require(len(ids) == len(set(ids)) and not set(ids)&{x['case_id'] for x in test},'Duplicate or held-out training case')
    output_dir = create_new_directory(layout.nnunet()/'raw'/name)
    for sub in ('imagesTr','labelsTr'):
        (output_dir/sub).mkdir()
    for row in selected:
        (output_dir/'imagesTr'/f"{row['case_id']}_0000.png").symlink_to(Path(row['image']).resolve())
        (output_dir/'labelsTr'/f"{row['case_id']}.png").symlink_to(Path(row['mask']).resolve())
    write_json(output_dir/'dataset.json',dict(channel_names={'0':'R','1':'G','2':'B'},labels={'background':0,'liver':1},
         numTraining=len(selected),file_ending='.png',overwrite_image_reader_writer='NaturalImage2DIO',dataset_name=name))
    write_json(output_dir/'inputs.json',dict(dataset=dataset,condition=condition,fold=fold,dataset_id=number,name=name,
        roles=assignment,training=selected,test_cases=[x['case_id'] for x in test],
        n_real=len(real),n_synthetic=len(selected)-len(real),source_manifest=str(Path(manifest).resolve()),
        source_manifest_sha256=file_sha256(manifest),pool_sha256=pool_hash,
        monitor='fold=all: training cases only, not held-out validation',final_test_not_in_dataset=True,
        technical_only=bool(value.get('technical_only'))))
    return output_dir


def command(entry,args,env,log):
    invocation = [sys.executable,'-c',
        'from nnunetv2.experiment_planning.plan_and_preprocess_entrypoints import '+entry+'; '+entry+'()',*args]
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('x') as stream:
        subprocess.run(invocation,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)


def plan_dataset(manifest,work,condition,fold,*,config=None,processes=8,technical=False):
    value = load_manifest(manifest)
    layout = ExperimentPaths(Path(work),value['dataset'])
    number,name = identity(value['dataset'],condition,fold)
    source = layout.nnunet()/'raw'/name
    inputs = read_json(source/'inputs.json')
    require(not inputs.get('technical_only') or technical, 'Technical fixtures need technical planning')
    require(inputs['source_manifest_sha256'] == file_sha256(manifest),'Data manifest changed')
    pre = layout.nnunet()/'preprocessed'/name
    require(not pre.exists(),'Existing preprocessing: inspect before retrying')
    env = environment(layout)
    log = layout.segmenter(condition,fold)/'logs'
    args = ['-d',str(number),'--verify_dataset_integrity','-np',str(processes)]
    if condition == 'baseline':
        command('plan_and_preprocess_entry',args+['-c','2d'],env,log/'planning.log')
    else:
        _,base = identity(value['dataset'],'baseline',fold)
        parent = layout.nnunet()/'preprocessed'/base
        proof = read_json(parent/'verified.json')
        require(file_sha256(parent/'nnUNetPlans.json') == proof['plan_sha256'],'Baseline plan changed')
        command('extract_fingerprint_entry',args,env,log/'fingerprint.log')
        inherited = read_json(parent/'nnUNetPlans.json')
        inherited['dataset_name'] = name
        write_json(pre/'nnUNetPlans.json',inherited)
        write_json(pre/'dataset.json',read_json(source/'dataset.json'))
        command('preprocess_entry',['-d',str(number),'-c','2d','-np',str(processes)],env,log/'preprocessing.log')
    plans = read_json(pre/'nnUNetPlans.json')
    nnunet_config = plans['configurations']['2d']
    expected = preset(value['dataset'],config)['segmentation']
    require(len(nnunet_config['normalization_schemes']) == 3,'Plan lost RGB channels')
    if not technical:
        require(nnunet_config['batch_size'] == expected['batch_size'] and nnunet_config['patch_size'] == expected['patch_size'],
                f'Plan differs from executed paper settings: {nnunet_config["batch_size"]}, {nnunet_config["patch_size"]}')
    arrays = pre/nnunet_config['data_identifier']
    for case in inputs['training']:
        require(all((arrays/(case['case_id']+suffix)).is_file() for suffix in ('.b2nd','_seg.b2nd','.pkl')),
                f'Preprocessing incomplete: {case["case_id"]}')
    write_json(pre/'verified.json',dict(plan_sha256=file_sha256(pre/'nnUNetPlans.json'),
        dataset_manifest_sha256=file_sha256(manifest),technical_only=technical,
        batch_size=nnunet_config['batch_size'],patch_size=nnunet_config['patch_size'],channels=3,
        planning='real A+B only; augmented arms inherit the same plan',test_not_used=True))
    return pre
