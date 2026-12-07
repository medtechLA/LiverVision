"""Float-stream KID and paired LPIPS/DreamSim, with optional per-image records."""
from __future__ import annotations

import math
from pathlib import Path

import torch

from livervision.io import require


def assert_contract(*tensors):
    for tensor in tensors:
        require(tensor.ndim == 4 and tensor.shape[1] == 3, 'Expected BCHW RGB')
        require(torch.isfinite(tensor).all().item(), 'Nonfinite image values')
        require(float(tensor.min()) >= -1e-3 and float(tensor.max()) <= 1+1e-3, 'Images must be in [0,1]')


def iter_batches(gen, ref, masks, batch_size=8, *, check=True):
    require(len(gen) == len(ref) == len(masks), 'Image/mask pair counts differ')
    if check:
        assert_contract(gen,ref,masks)
    for i in range(0,len(gen),batch_size):
        yield gen[i:i+batch_size],ref[i:i+batch_size],masks[i:i+batch_size]


def evaluate(gen_stream, run_config, *, device=None, on_batch=None):
    from livervision.metrics.lpips import make_lpips
    from livervision.metrics.dreamsim import make_dreamsim, _DEFAULT_CACHE_DIR
    from livervision.metrics.kid import make_kid
    Path(_DEFAULT_CACHE_DIR).mkdir(parents=True,exist_ok=True)
    device = torch.device(device or run_config.device)
    # Keep factory/update/compute order equal to the original scorer: it matters to RNG state.
    lpips = make_lpips().to(device)
    dreamsim = make_dreamsim(device=device)
    kid = make_kid(subset_size=run_config.kid_subset_size, subsets=run_config.kid_subsets).to(device)
    total = 0
    for generated, real, masks in gen_stream:
        generated, real, masks = (x.to(device) for x in (generated,real,masks))
        assert_contract(generated,real,masks)
        require(len(generated) == len(real) == len(masks), 'Unpaired metric batch')
        with torch.no_grad():
            lpips.update(generated,real)
            dreamsim.update(generated,real)
            kid.update(real,real=True)
            kid.update(generated,real=False)
        if on_batch:
            # Original metric states already contain these distances; no extra inference pass.
            lpips_scores = lpips.all_scores[-1].detach().reshape(-1).cpu().tolist()
            dreamsim_scores = dreamsim.last_scores.cpu().tolist()
            require(len(lpips_scores) == len(dreamsim_scores) == len(generated), 'Per-image metric coverage differs')
            on_batch(total,generated,lpips_scores,dreamsim_scores)
        total += len(generated)
    require(total > 0, 'No image pairs to evaluate')
    lpips_mean = float(lpips.compute().item())
    dreamsim_mean = float(dreamsim.compute().item())
    if total >= run_config.kid_subset_size:
        mean, std = kid.compute()
        kid_mean, kid_std = float(mean.item()), float(std.item())
        require(math.isfinite(kid_mean) and math.isfinite(kid_std), 'Nonfinite KID')
    else:
        # A technical tiny input may be scored, but is never a full KID result.
        kid_mean = kid_std = float('nan')
    require(math.isfinite(lpips_mean) and math.isfinite(dreamsim_mean), 'Nonfinite paired distances')
    return dict(kid_mean=kid_mean,kid_std=kid_std,lpips_mean=lpips_mean,
                dreamsim_mean=dreamsim_mean,n_images=total)


def real_reference(manifest, run_config, fold, output):
    """Empirical generator-training A versus held-out C reference, not a lower bound."""
    from livervision.data.prepare_data import fold_data
    from livervision.data.preprocessing import load_eval_tensors
    from livervision.metrics.kid import make_kid
    from livervision.io import create_new_directory, write_json
    data = fold_data(manifest,fold,run_config)
    n = min(len(data.train),len(data.test))
    require(n >= run_config.kid_subset_size, 'Too few cases for the configured reference KID')
    indices = torch.randperm(len(data.train),generator=torch.Generator().manual_seed(0))[:n].tolist()
    train = [data.train[i] for i in indices]
    metric = make_kid(run_config.kid_subset_size,run_config.kid_subsets).to(run_config.device)
    with torch.inference_mode():
        for i in range(0,n,8):
            source,_ = load_eval_tensors(train[i:i+8],run_config.eval_resolution,layout=run_config.dataset_layout)
            reference,_ = load_eval_tensors(data.test[i:i+8],run_config.eval_resolution,layout=run_config.dataset_layout)
            metric.update(reference.to(run_config.device),real=True)
            metric.update(source.to(run_config.device),real=False)
        torch.manual_seed(42+fold)
        mean,std = metric.compute()
    out = create_new_directory(output)
    write_json(out/'metrics.json',dict(dataset=run_config.dataset_layout,fold=fold,kid_mean=float(mean),kid_std=float(std),
        n_images=n,sampling_seed=0,kid_estimator_seed=42+fold,reference_split='C',training_split='A',
        train_includes_dataset_augmentations=run_config.dataset_layout=='dsad',
        note='Empirical train-vs-test reference; not a theoretical minimum.'))
