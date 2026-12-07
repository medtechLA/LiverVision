"""Generator training, initialization, held-out evaluation and RGB pool generation."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from livervision.config import generator_config, config_hash, scientific_config
from livervision.data.prepare_data import load_manifest, fold_data, fold_records
from livervision.data.preprocessing import ImageMaskPrompt
from livervision.io import ExperimentPaths, create_new_directory, read_json, require, write_json, file_sha256, write_csv
from livervision.splits import roles


def adapter_for(method, run_config):
    if method == 'adc':
        from livervision.generators.adc import ADCAdapter
        return ADCAdapter()
    if method == 'siamese':
        from livervision.generators.siamese import SiameseAdapter
        return SiameseAdapter()
    require(method == 'sdcn', 'Unknown generator')
    require(run_config.models['sdcn'].sdcn_train_controlnet and run_config.models['sdcn'].snr_gamma is None,
            'Paper SD-CN jointly trains U-Net/ControlNet with plain MSE')
    from livervision.generators.sdcn import JointSDCNAdapter, OLSSDCNAdapter
    return OLSSDCNAdapter() if run_config.dataset_layout == 'ols' else JointSDCNAdapter()


def seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def checkpoint_files(checkpoint, method):
    checkpoint = Path(checkpoint).resolve()
    if checkpoint.is_file():
        return [checkpoint]
    require(checkpoint.is_dir(), f'Missing checkpoint: {checkpoint}')
    files = sorted(p for p in checkpoint.rglob('*') if p.is_file())
    if method == 'sdcn' and not (checkpoint/'controlnet').is_dir():
        sibling = checkpoint.with_name('last_controlnet' if checkpoint.name == 'last_unet' else 'best_controlnet')
        require(sibling.is_dir(), 'Missing learned ControlNet sibling')
        files += sorted(p for p in sibling.rglob('*') if p.is_file())
    require(files, 'Empty checkpoint')
    return files


def checkpoint_proof(checkpoint, method):
    return [{'path':str(p),'sha256':file_sha256(p)} for p in checkpoint_files(checkpoint,method)]


def train(manifest, work, method, fold, weights, *, config=None, technical_steps=None):
    value = load_manifest(manifest,check_files=True)
    require(not value.get('technical_only') or technical_steps, 'Technical fixtures need a bounded technical run')
    run_config = generator_config(value['dataset'],fold,weights,config=config)
    run_config.technical_max_updates = technical_steps
    output_dir = create_new_directory(ExperimentPaths(Path(work),value['dataset']).generator(method,fold))
    source_weights = run_config.models[method].start_ckpt if method != 'sdcn' else None
    record = dict(dataset=value['dataset'],method=method,fold=fold,roles=roles(value['patient_groups'],fold),
        manifest_sha256=file_sha256(manifest),config=scientific_config(run_config),config_hash=config_hash(run_config),
        initialization_sha256=file_sha256(source_weights) if source_weights else None,
        technical_only=technical_steps is not None,technical_max_updates=technical_steps)
    write_json(output_dir/'run.json',record)
    adapter = adapter_for(method,run_config)
    data = fold_data(manifest,fold,run_config)
    selected = adapter.train(data,run_config,output_dir)
    require(Path(selected).exists(), 'Training ended without a saved checkpoint')
    proof = checkpoint_proof(selected,method)
    write_json(output_dir/'complete.json',dict(**record,selected_checkpoint=str(Path(selected).resolve()),weights=proof,
         final_test_used=False,selection_policy='technical check' if technical_steps else 'lowest validation KID, patience four'))
    return selected


def selected_checkpoint(layout, method, fold, checkpoint=None, *, allow_technical=False):
    if checkpoint:
        path = Path(checkpoint).resolve()
        proof = path.parent/'complete.json'
        if proof.is_file():
            require(allow_technical or not read_json(proof).get('technical_only'),
                    'A technical checkpoint cannot be used as a paper result')
        return path
    record = read_json(layout.generator(method,fold)/'complete.json')
    require(allow_technical or not record['technical_only'], 'A technical checkpoint cannot be used as a paper result')
    return Path(record['selected_checkpoint'])


def png(tensor, path, size=None):
    path = Path(path)
    require(not path.exists(), f'Image already exists: {path}')
    path.parent.mkdir(parents=True,exist_ok=True)
    array = (tensor.detach().cpu().clamp(0,1)*255).round().byte().permute(1,2,0).numpy()
    image = Image.fromarray(array)
    if size:
        image = image.resize((size,size),Image.Resampling.LANCZOS)
    image.save(path)


def evaluate_generator(manifest, work, method, fold, weights, *, checkpoint=None, config=None, technical_cases=None):
    from livervision.generators.validation import evaluate_images
    from livervision.results import grouped_means
    value = load_manifest(manifest,check_files=True)
    layout = ExperimentPaths(Path(work),value['dataset'])
    run_config = generator_config(value['dataset'],fold,weights,config=config)
    require(not value.get('technical_only') or technical_cases, 'Technical fixtures must evaluate A only')
    ckpt = selected_checkpoint(layout,method,fold,checkpoint,allow_technical=bool(technical_cases))
    role = 'A' if technical_cases else 'C'
    records = fold_records(manifest,fold,role,'generator_train' if technical_cases else 'generator_evaluate')
    if technical_cases:
        records = records[:technical_cases]
    require(records,'No evaluation cases')
    output_dir = create_new_directory(layout.image_evaluation(method,fold))
    seed(run_config.seed)
    adapter = adapter_for(method,run_config)
    adapter.load(ckpt,run_config)
    rows = []
    def save_batch(offset, generated, lpips, dreamsim):
        for i,(l,d) in enumerate(zip(lpips,dreamsim)):
            record = records[offset+i]
            path = output_dir/'images'/f"{record['case_id']}.png"
            png(generated[i],path)
            rows.append(dict(dataset=value['dataset'],method=method,fold=fold,case_id=record['case_id'],
                patient_id=record['patient_id'],lpips=l,dreamsim=d,generated_image=str(path),
                generated_sha256=file_sha256(path),source_image=record['image'],source_mask=record['mask']))
    triples = [ImageMaskPrompt(Path(r['mask']),Path(r['image']),run_config.prompt) for r in records]
    # Native ordering is generate-all, then construct/update the metrics. Keeping
    # it also preserves RNG consumption during checkpoint-selection evaluation.
    metrics = evaluate_images(adapter,triples,run_config,n=None,batch_size=4,on_batch=save_batch)
    require(len(rows) == len(records), 'Per-image output coverage differs')
    write_csv(output_dir/'per_image.csv',rows)
    patients = grouped_means(rows,['dataset','method','fold','patient_id'],['lpips','dreamsim'])
    write_csv(output_dir/'per_patient.csv',patients)
    write_json(output_dir/'metrics.json',dict(**metrics,dataset=value['dataset'],method=method,fold=fold,
         role=role,technical_only=bool(technical_cases),metric_inputs='original generated float tensors',
         saved_images='rounded 8-bit RGB PNG; rescoring is not bit-equivalent to float-stream evaluation',
         manifest_sha256=file_sha256(manifest),config_hash=config_hash(run_config),weights=checkpoint_proof(ckpt,method),
         grouping='supplied patient/directory IDs',kid_subset_std_is_not_patient_uncertainty=True))
    return output_dir


def generate_pool(manifest, work, method, fold, weights, *, checkpoint=None, config=None):
    value = load_manifest(manifest)
    layout = ExperimentPaths(Path(work),value['dataset'])
    masks_path = layout.masks(fold)/'masks.json'
    masks = read_json(masks_path)
    require(masks['input_manifest_sha256'] == file_sha256(manifest), 'Mask source dataset changed')
    require(masks['roles'] == roles(value['patient_groups'],fold), 'Mask patient roles changed')
    run_config = generator_config(value['dataset'],fold,weights,config=config)
    ckpt = selected_checkpoint(layout,method,fold,checkpoint,allow_technical=bool(value.get('technical_only')))
    output_dir = create_new_directory(layout.pool(method,fold))
    (output_dir/'images').mkdir()
    (output_dir/'labels').mkdir()
    seed(run_config.seed)
    adapter = adapter_for(method,run_config)
    adapter.load(ckpt,run_config)
    rows=[]
    for offset in range(0,len(masks['cases']),4):
        part = masks['cases'][offset:offset+4]
        batch=[]
        for record in part:
            require(file_sha256(record['conditioning']) == record['conditioning_sha256'], 'Conditioning changed')
            require(file_sha256(record['label']) == record['label_sha256'], 'Synthetic label changed')
            with Image.open(record['conditioning']) as im:
                array = np.asarray(im.convert('L')).copy()
            require(array.shape == (masks['conditioning_resolution'],)*2, 'Conditioning grid changed')
            batch.append(torch.from_numpy(array).float().unsqueeze(0).repeat(3,1,1)/255.)
        with torch.no_grad():
            generated = adapter.generate(torch.stack(batch).to(run_config.device),run_config).detach().cpu()
        require(torch.isfinite(generated).all().item() and generated.shape[1] == 3, 'Invalid RGB output')
        for record,image in zip(part,generated):
            path = output_dir/'images'/f"{record['case_id']}.png"
            label = output_dir/'labels'/f"{record['case_id']}.png"
            png(image,path,masks['saved_resolution'])
            label.symlink_to(Path(record['label']).resolve())
            rows.append(dict(case_id=record['case_id'],image=str(path),mask=str(label),
                image_sha256=file_sha256(path),label_sha256=file_sha256(label)))
        print(f'{method} fold {fold}: {len(rows)}/{len(masks["cases"])} RGB pairs',flush=True)
    write_json(output_dir/'pool.json',dict(dataset=value['dataset'],method=method,fold=fold,cases=rows,
        masks_manifest=str(masks_path),masks_sha256=file_sha256(masks_path),config_hash=config_hash(run_config),
        weights=checkpoint_proof(ckpt,method),seed=run_config.seed,batch_size=4,channels='RGB',
        conditioning_resolution=masks['conditioning_resolution'],saved_resolution=masks['saved_resolution'],
        technical_only=bool(value.get('technical_only'))))
    return output_dir/'pool.json'


def initialize(method, output, weights, *, source=None, config=None, dataset='dsad'):
    """Build the native initialization from the public Stable Diffusion 1.5 weights."""
    require(method in ('adc','siamese'),'SD-CN uses Diffusers pretrained components directly')
    output = Path(output).resolve()
    require(not output.exists(),'Initialization checkpoint already exists')
    public_source = source is None
    if public_source:
        from huggingface_hub import hf_hub_download
        source = hf_hub_download(repo_id='stable-diffusion-v1-5/stable-diffusion-v1-5',
            filename='v1-5-pruned.ckpt')
    source_sha256 = file_sha256(source)
    require(source_sha256 == 'e1441589a6f3c5a53f5f54d0975a18a7feb7cdf0b0dee276dfc3331ae376a053',
        'SD1.5 checkpoint differs from the required public weights')
    run_config = generator_config(dataset,0,weights,config=config,device='cpu')
    seed(run_config.seed)
    if method == 'adc':
        from livervision.generators.adc import _ensure_adc_path
        _ensure_adc_path()
    else:
        from livervision.generators.siamese import _ensure_siamese_path
        _ensure_siamese_path()
    from cldm.model import create_model
    model = create_model(run_config.models[method].model_config_yaml).cpu()
    # The checksum above pins the trusted public checkpoint, including its legacy metadata.
    pretrained = torch.load(source,map_location='cpu',weights_only=False)['state_dict']
    target={}
    for key,value in model.state_dict().items():
        copy_key = 'model.diffusion_'+key[len('control_'):] if key.startswith('control_') else key
        if method == 'adc' and key.startswith('image_control_'):
            copy_key = 'model.diffusion_'+key[len('image_control_'):]
        target[key] = pretrained.get(copy_key,value).clone()
        if method == 'adc' and key.startswith('model.diffusion_model.image_'):
            original = key.replace('image_','',1)
            if original in pretrained:
                target[key] = pretrained[original].clone()
    model.load_state_dict(target,strict=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    torch.save(model.state_dict(),output)
    write_json(output.with_suffix('.json'),dict(method=method,source_sha256=source_sha256,
        output_sha256=file_sha256(output),seed=run_config.seed,
        public_source='stable-diffusion-v1-5/stable-diffusion-v1-5/v1-5-pruned.ckpt' if public_source else None))
