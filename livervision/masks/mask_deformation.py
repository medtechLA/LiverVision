"""DSAD similarity and elastic deformation of real training masks."""
from __future__ import annotations
import math
import sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np

@dataclass(frozen=True)
class MaskDeformationSettings:
    flip_p: float = 0.5
    rot_deg: float = 12.0
    scale_range: tuple[float, float] = (0.8, 1.25)
    shift_frac: float = 0.1
    elastic_alpha: float = 18.0
    elastic_sigma: float = 14.0
    min_area_frac: float = 0.004
    max_attempts: int = 6
    reject_border_touch: bool = False

    @classmethod
    def from_dict(cls, d: dict) -> 'DeformParams':
        fields = set(cls.__dataclass_fields__)
        unknown = sorted(set(d) - fields)
        if unknown:
            print(f'[mask_deform] WARNING: ignoring unknown DeformParams key(s) {unknown}; known: {sorted(fields)}', file=sys.stderr)
        return cls(**{k: tuple(v) if isinstance(v, list) else v for (k, v) in d.items() if k in fields})

def _load_mask(path: Path, resolution: int=0) -> np.ndarray:
    if path.name.endswith('.nii.gz'):
        import SimpleITK as sitk
        arr = np.squeeze(sitk.GetArrayFromImage(sitk.ReadImage(str(path))))
    else:
        from PIL import Image
        arr = np.array(Image.open(path).convert('L'))
    m = np.where(np.asarray(arr) > 0, 255, 0).astype(np.uint8)
    if resolution and m.shape[0] != resolution:
        from PIL import Image
        m = np.array(Image.fromarray(m, mode='L').resize((resolution, resolution), Image.NEAREST))
    return m


def _similarity(mask: np.ndarray, rng: np.random.Generator, p: MaskDeformationSettings) -> np.ndarray:
    from scipy import ndimage
    m = mask
    if rng.random() < p.flip_p:
        m = m[:, ::-1]
    theta = math.radians(rng.uniform(-p.rot_deg, p.rot_deg))
    scale = rng.uniform(*p.scale_range)
    (c, s) = (math.cos(theta), math.sin(theta))
    M = np.array([[c, -s], [s, c]], dtype=float) / scale
    centre = np.array(m.shape, dtype=float) / 2.0
    shift = np.array([rng.uniform(-p.shift_frac, p.shift_frac) * m.shape[0], rng.uniform(-p.shift_frac, p.shift_frac) * m.shape[1]])
    offset = centre - M @ centre + shift
    return ndimage.affine_transform(np.ascontiguousarray(m), M, offset=offset, order=0, mode='constant', cval=0, output_shape=m.shape)

def _elastic(mask: np.ndarray, rng: np.random.Generator, p: MaskDeformationSettings) -> np.ndarray:
    from scipy import ndimage
    R = mask.shape[0]
    k = R / 256.0
    (sigma, alpha) = (p.elastic_sigma * k, p.elastic_alpha * k)
    if alpha <= 0:
        return mask
    dy = ndimage.gaussian_filter(rng.uniform(-1, 1, mask.shape), sigma, mode='constant') * alpha
    dx = ndimage.gaussian_filter(rng.uniform(-1, 1, mask.shape), sigma, mode='constant') * alpha
    (yy, xx) = np.meshgrid(np.arange(R), np.arange(R), indexing='ij')
    return ndimage.map_coordinates(mask, [yy + dy, xx + dx], order=0, mode='constant', cval=0).astype(np.uint8)

def deform_mask(mask: np.ndarray, rng: np.random.Generator, params: MaskDeformationSettings | None=None) -> np.ndarray:
    p = params or MaskDeformationSettings()
    floor = p.min_area_frac * mask.size
    for _ in range(max(1, p.max_attempts)):
        out = _elastic(_similarity(mask, rng, p), rng, p)
        out = np.where(out > 127, 255, 0).astype(np.uint8)
        if (out > 127).sum() < floor:
            continue
        if p.reject_border_touch and (out[0].any() or out[-1].any() or out[:, 0].any() or out[:, -1].any()):
            continue
        return out
    return mask
