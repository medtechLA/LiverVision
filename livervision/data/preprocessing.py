"""Native image/mask pairing, generator preprocessing and OLS liver crop."""
from __future__ import annotations
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import scipy.ndimage as ndi
import torch
from PIL import Image
IMG_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
_PATIENT_PATTERNS = ('^(\\d+)_image\\d+', '^(\\d+)_mask\\d+_liver', '^liver_(\\d+)_\\d+')

def get_patient_id(filename: str) -> str | None:
    stem = Path(filename).name.rsplit('.', 1)[0]
    for pattern in _PATIENT_PATTERNS:
        m = re.match(pattern, stem)
        if m:
            return f'{int(m.group(1)):02d}'
    return None

def is_augmented(filename: str) -> bool:
    return '_aug' in Path(filename).name

def _pair_key(filename: str) -> str:
    stem = Path(filename).name.rsplit('.', 1)[0]
    m = re.match('^(\\d+)_image(\\d+)', stem)
    if m:
        return f'{m.group(1)}_{m.group(2)}'
    m = re.match('^(\\d+)_mask(\\d+)_liver', stem)
    if m:
        return f'{m.group(1)}_{m.group(2)}'
    return stem

@dataclass(frozen=True)
class ImageMaskPrompt:
    mask: Path
    image: Path
    prompt: str

@dataclass(frozen=True)
class GeneratorFoldData:
    fold_name: str
    train: list[ImageMaskPrompt]
    val: list[ImageMaskPrompt]
    test: list[ImageMaskPrompt]
    missing: dict[str, list[str]] = field(default_factory=dict)
    dropped: dict[str, int] = field(default_factory=dict)

def _scan(root: Path) -> dict[str, Path]:
    return {_pair_key(p.name): p for p in sorted(root.rglob('*')) if p.suffix.lower() in IMG_EXTS}

def index_pairs(dsad_root: str | Path) -> dict[str, list[tuple[Path, Path]]]:
    root = Path(dsad_root)
    images = _scan(root / 'images')
    masks = _scan(root / 'masks')
    by_patient: dict[str, list[tuple[Path, Path]]] = defaultdict(list)
    for (key, img) in images.items():
        mask = masks.get(key)
        if mask is None:
            continue
        pid = get_patient_id(img.name)
        if pid is None:
            continue
        by_patient[pid].append((mask, img))
    return dict(by_patient)





def spread_subsample(items: list, n: int) -> list:
    if n <= 0 or len(items) <= n:
        return items
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]

def mask_fg_threshold(layout: str='dsad') -> int:
    return 0 if layout == 'ols' else 127
OLS_MIN_AREA = 100
OLS_CROP_SIDE = 360
OLS_PARTIAL_PROB = 0.3
OLS_MARGIN_FRAC = 0.2
OLS_SLIVER_FRAC = 0.05
OLS_SLIVER_MIN_PX = 20

def clean_mask_components(mask_bool: np.ndarray, min_area: int=OLS_MIN_AREA) -> np.ndarray:
    mask_bool = np.asarray(mask_bool, dtype=bool)
    (labels, n) = ndi.label(mask_bool, structure=np.ones((3, 3), dtype=int))
    if n == 0:
        return mask_bool
    counts = np.bincount(labels.ravel())
    keep = np.nonzero(counts >= min_area)[0]
    keep = keep[keep != 0]
    return np.isin(labels, keep)

def liver_crop(image: np.ndarray, mask_bool: np.ndarray, is_train: bool, rng=None, side: int=OLS_CROP_SIDE, partial_prob: float=OLS_PARTIAL_PROB, margin_frac: float=OLS_MARGIN_FRAC, sliver_frac: float=OLS_SLIVER_FRAC, sliver_min_px: int=OLS_SLIVER_MIN_PX) -> tuple[np.ndarray, np.ndarray]:
    mask_bool = np.asarray(mask_bool, dtype=bool)
    (H, W) = mask_bool.shape
    x0_max = W - side
    if x0_max < 0:
        return (image[:side, :side], mask_bool[:side, :side])

    def _crop(x0: int) -> tuple[np.ndarray, np.ndarray]:
        x0 = int(np.clip(x0, 0, x0_max))
        return (image[:side, x0:x0 + side], mask_bool[:side, x0:x0 + side])
    (labels, n) = ndi.label(mask_bool, structure=np.ones((3, 3), dtype=int))
    if n == 0:
        return _crop(x0_max // 2)
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    patch = labels == int(counts.argmax())
    col_hist = patch.sum(axis=0).astype(np.int64)
    total = int(col_hist.sum())
    cols = np.nonzero(col_hist)[0]
    (L, R) = (int(cols[0]), int(cols[-1]))
    Wp = R - L + 1
    if Wp > side:
        centroid = int(round(float((col_hist * np.arange(W)).sum()) / total))
        return _crop(centroid - side // 2)
    (lo, hi) = (max(0, R - side + 1), min(x0_max, L))
    x0_full = int(np.clip(140, lo, hi))
    margin = int(round(margin_frac * Wp))
    if x0_full < 140:
        x0_full = max(lo, x0_full - margin)
    elif x0_full > 140:
        x0_full = min(x0_max, x0_full + margin)
    if not (is_train and rng is not None and (rng.random() < partial_prob)):
        return _crop(x0_full)
    (centered_lo, centered_hi) = (140, 140 + side)
    (poke_left, poke_right) = (L < centered_lo, R >= centered_hi)
    if poke_left or poke_right:
        cut_left = poke_left
    else:
        cut_left = rng.random() < 0.5
    x0_range = np.arange(x0_full, x0_max + 1) if cut_left else np.arange(0, x0_full + 1)
    cum = np.concatenate([[0], np.cumsum(col_hist)])
    vis = (cum[np.minimum(x0_range + side, W)] - cum[x0_range]) / total
    sliver_px = min(max(int(round(sliver_frac * Wp)), sliver_min_px), Wp)
    floor_count = col_hist[R - sliver_px + 1:R + 1].sum() if cut_left else col_hist[L:L + sliver_px].sum()
    v_floor = float(floor_count) / total
    v_target = rng.uniform(min(v_floor, 0.999), 1.0)
    eligible = np.where(vis >= v_floor - 1e-09, np.abs(vis - v_target), np.inf)
    x0 = int(x0_range[int(eligible.argmin())])
    return _crop(x0)

def load_eval_tensors(triples: list[ImageMaskPrompt], size: int, layout: str='dsad') -> tuple[torch.Tensor, torch.Tensor]:
    images = []
    masks = []
    threshold = mask_fg_threshold(layout)
    for t in triples:
        mask_arr = np.array(Image.open(t.mask).convert('L'))
        img_pil = Image.open(t.image).convert('RGB')
        if layout == 'ols':
            mask_bool = clean_mask_components(mask_arr > threshold)
            (img_arr, mask_bool) = liver_crop(np.array(img_pil), mask_bool, is_train=False)
            mask_bin = np.where(mask_bool, 255, 0).astype(np.uint8)
            img_pil = Image.fromarray(img_arr)
        else:
            mask_bin = np.where(mask_arr > threshold, 255, 0).astype(np.uint8)
        mask_resized = Image.fromarray(mask_bin, mode='L').resize((size, size), Image.NEAREST)
        mask_t = torch.from_numpy(np.array(mask_resized)).float() / 255.0
        mask_t = mask_t.unsqueeze(0).repeat(3, 1, 1)
        masks.append(mask_t)
        img_resized = img_pil.resize((size, size), Image.LANCZOS)
        img_t = torch.from_numpy(np.array(img_resized)).permute(2, 0, 1).float() / 255.0
        images.append(img_t)
    if not triples:
        return (torch.empty(0, 3, size, size), torch.empty(0, 3, size, size))
    return (torch.stack(images), torch.stack(masks))
