"""OLS procedural mask construction and area calibration."""
from __future__ import annotations
import math
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import make_interp_spline

@dataclass(frozen=True)
class MaskGenerationSettings:
    n_points: int = 12
    center_x_frac: float = 0.49
    center_y_frac: float = 0.57
    center_jitter: float = 0.2
    rA_frac: tuple[float, float] = (0.1, 0.24)
    rB_frac: tuple[float, float] = (0.09, 0.22)
    edge_bleed_frac: float = 0.04
    bottom_anchor_p: float = 0.0
    bottom_overhang_frac: tuple[float, float] = (0.02, 0.12)
    edge_bleed_columnwise: bool = False
    occluder_p: float = 0.0
    occluder_n_max: int = 2
    occluder_width_frac: tuple[float, float] = (0.03, 0.1)
    occluder_len_frac: tuple[float, float] = (0.35, 1.1)
    occluder_inside_p: float = 0.15
    min_area_frac: float = 0.004
    max_attempts: int = 8
    mask_pool_dir: str | None = None
    radius_scale: float = 1.0

    @classmethod
    def from_dict(cls, d: dict) -> 'MaskGenParams':
        fields = {f for f in cls.__dataclass_fields__}
        clean: dict = {}
        for (k, v) in d.items():
            if k not in fields:
                continue
            clean[k] = tuple(v) if isinstance(v, list) else v
        return cls(**clean)

def generate_control_points(resolution: int, params: MaskGenerationSettings, rng: np.random.Generator):
    (n, R) = (params.n_points, resolution)
    cx = (params.center_x_frac + rng.uniform(-params.center_jitter, params.center_jitter)) * R
    cy = (params.center_y_frac + rng.uniform(-params.center_jitter, params.center_jitter)) * R
    rA = rng.uniform(*params.rA_frac) * R * params.radius_scale
    rB = rng.uniform(*params.rB_frac) * R * params.radius_scale
    alpha = math.radians(rng.uniform(0, 90))
    pts: list[tuple[float, float]] = []
    for i in range(n):
        theta = i / n * 2 * math.pi
        (xb, yb) = (rA * math.cos(theta), rB * math.sin(theta))
        if 0.3 * math.pi < theta < 0.7 * math.pi:
            nf = rng.uniform(0.95, 1.05)
        elif 1.2 * math.pi < theta < 1.8 * math.pi:
            nf = rng.uniform(0.75, 1.15)
        else:
            nf = rng.uniform(0.85, 1.25)
        xr = xb * math.cos(alpha) - yb * math.sin(alpha)
        yr = xb * math.sin(alpha) + yb * math.cos(alpha)
        pts.append((cx + xr * nf, cy + yr * nf))
    pts.append(pts[0])
    return pts

def _edge_bleed(mask: np.ndarray, thresh: int) -> np.ndarray:
    R = mask.shape[0]
    m = mask.copy()
    for x in range(thresh):
        if np.any(m[:, x] == 255):
            m[:, :x] = np.where(m[:, :x] == 0, 255, m[:, :x])
    for x in range(R - 1, R - thresh, -1):
        if np.any(m[:, x] == 255):
            m[:, x:] = np.where(m[:, x:] == 0, 255, m[:, x:])
    for y in range(thresh):
        if np.any(m[y, :] == 255):
            m[:y, :] = np.where(m[:y, :] == 0, 255, m[:y, :])
    for y in range(R - 1, R - thresh, -1):
        if np.any(m[y, :] == 255):
            m[y:, :] = np.where(m[y:, :] == 0, 255, m[y:, :])
    return m

def _edge_bleed_columnwise(mask: np.ndarray, thresh: int) -> np.ndarray:
    m = mask.copy()
    (R, C) = m.shape
    t = max(1, thresh)
    top = m[:t, :] == 255
    m[:t, :] = np.where(top.any(axis=0)[None, :], 255, m[:t, :])
    bot = m[R - t:, :] == 255
    m[R - t:, :] = np.where(bot.any(axis=0)[None, :], 255, m[R - t:, :])
    left = m[:, :t] == 255
    m[:, :t] = np.where(left.any(axis=1)[:, None], 255, m[:, :t])
    right = m[:, C - t:] == 255
    m[:, C - t:] = np.where(right.any(axis=1)[:, None], 255, m[:, C - t:])
    return m

def _apply_bottom_anchor(pts, resolution: int, params: MaskGenerationSettings, rng: np.random.Generator):
    R = resolution
    arr = np.asarray(pts, dtype=float)
    overhang = rng.uniform(*params.bottom_overhang_frac) * R
    shift = R + overhang - arr[:, 1].max()
    if shift <= 0:
        return pts
    arr[:, 1] += shift
    return [tuple(p) for p in arr]

def _occluder_polygon(resolution: int, params: MaskGenerationSettings, rng: np.random.Generator):
    R = resolution
    w = rng.uniform(*params.occluder_width_frac) * R
    length = rng.uniform(*params.occluder_len_frac) * R
    if rng.random() < params.occluder_inside_p:
        p0 = np.array([rng.uniform(0.15, 0.85) * R, rng.uniform(0.15, 0.85) * R])
        ang = rng.uniform(0, 2 * math.pi)
        d = np.array([math.cos(ang), math.sin(ang)])
        p0 = p0 - d * length / 2
    else:
        side = int(rng.integers(0, 4))
        pad = 0.05 * R
        if side == 0:
            p0 = np.array([rng.uniform(0, R), -pad])
        elif side == 1:
            p0 = np.array([rng.uniform(0, R), R + pad])
        elif side == 2:
            p0 = np.array([-pad, rng.uniform(0, R)])
        else:
            p0 = np.array([R + pad, rng.uniform(0, R)])
        aim = np.array([rng.normal(0.5, 0.15) * R, rng.normal(0.55, 0.15) * R])
        d = aim - p0
        d = d / (np.linalg.norm(d) + 1e-09)
    p1 = p0 + d * length
    nvec = np.array([-d[1], d[0]]) * (w / 2)
    return [tuple(p0 + nvec), tuple(p1 + nvec), tuple(p1 - nvec), tuple(p0 - nvec)]

def _apply_occluders(mask: np.ndarray, params: MaskGenerationSettings, rng: np.random.Generator) -> np.ndarray:
    R = mask.shape[0]
    base_area = float((mask > 127).sum())
    if base_area == 0:
        return mask
    floor = params.min_area_frac * mask.size
    for _ in range(max(1, params.max_attempts)):
        cut = Image.new('L', (R, R), 0)
        draw = ImageDraw.Draw(cut)
        for _ in range(int(rng.integers(1, params.occluder_n_max + 1))):
            draw.polygon(_occluder_polygon(R, params, rng), fill=255)
        out = np.where(np.array(cut) > 127, 0, mask).astype(np.uint8)
        if (out > 127).sum() >= floor:
            return out
    return mask

@lru_cache(maxsize=8)
def _pool_files(pool_dir: str) -> tuple[str, ...]:
    files = tuple((str(p) for p in sorted(Path(pool_dir).expanduser().glob('*.png'))))
    if not files:
        raise FileNotFoundError(f'mask_pool_dir has no PNG masks: {pool_dir}')
    return files

def _mask_from_pool(pool_dir: str, resolution: int, rng: np.random.Generator) -> np.ndarray:
    files = _pool_files(pool_dir)
    arr = np.array(Image.open(files[int(rng.integers(0, len(files)))]).convert('L'))
    m = np.where(arr > 127, 255, 0).astype(np.uint8)
    if m.shape[0] != resolution or m.shape[1] != resolution:
        m = np.array(Image.fromarray(m, mode='L').resize((resolution, resolution), Image.NEAREST))
    return m

def generate_mask(resolution: int=256, params: MaskGenerationSettings | None=None, rng: np.random.Generator | None=None) -> np.ndarray:
    params = params or MaskGenerationSettings()
    rng = rng or np.random.default_rng()
    if params.mask_pool_dir:
        return _mask_from_pool(params.mask_pool_dir, resolution, rng)
    pts = generate_control_points(resolution, params, rng)
    if params.bottom_anchor_p > 0 and rng.random() < params.bottom_anchor_p:
        pts = _apply_bottom_anchor(pts, resolution, params, rng)
    buffer = max(8, int(0.1 * resolution))
    t = np.linspace(0, 1, len(pts))
    curve = make_interp_spline(t, np.array(pts), k=3)(np.linspace(0, 1, 200)) + buffer
    big = Image.new('L', (resolution + 2 * buffer, resolution + 2 * buffer), 0)
    ImageDraw.Draw(big).polygon([(float(x), float(y)) for (x, y) in curve], fill=255)
    mask = np.array(big)[buffer:buffer + resolution, buffer:buffer + resolution]
    bleed = max(1, int(params.edge_bleed_frac * resolution))
    mask = _edge_bleed_columnwise(mask, bleed) if params.edge_bleed_columnwise else _edge_bleed(mask, bleed)
    if params.occluder_p > 0 and rng.random() < params.occluder_p:
        mask = _apply_occluders(mask, params, rng)
    return mask

def measure_mask_geometry(mask: np.ndarray) -> dict:
    R = mask.shape[0]
    fg = mask > 127
    n = int(fg.sum())
    if n == 0:
        return {'empty': True, 'area_frac': 0.0}
    (ys, xs) = np.nonzero(fg)
    return {'empty': False, 'area_frac': n / fg.size, 'cx_frac': float(xs.mean() / R), 'cy_frac': float(ys.mean() / R), 'w_frac': float((xs.max() - xs.min() + 1) / R), 'h_frac': float((ys.max() - ys.min() + 1) / R), 'touch_left': bool(fg[:, 0].any()), 'touch_right': bool(fg[:, -1].any()), 'touch_top': bool(fg[0, :].any()), 'touch_bottom': bool(fg[-1, :].any())}

def measure_mask_shape(mask: np.ndarray) -> dict:
    from scipy import ndimage
    base = measure_mask_geometry(mask)
    if base.get('empty'):
        return {**base, 'n_components': 0, 'hole_frac': 0.0, 'solidity': 0.0}
    fg = mask > 127
    (_, ncomp) = ndimage.label(fg)
    filled = ndimage.binary_fill_holes(fg)
    holes = int(filled.sum() - fg.sum())
    solidity = 1.0
    try:
        from scipy.spatial import ConvexHull
        (ys, xs) = np.nonzero(fg)
        if len(xs) >= 3:
            hull = ConvexHull(np.column_stack([xs, ys]))
            if hull.volume > 0:
                solidity = float(fg.sum() / hull.volume)
    except Exception:
        pass
    return {**base, 'n_components': int(ncomp), 'hole_frac': float(holes / max(1, int(filled.sum()))), 'solidity': float(min(1.0, solidity))}

def measure_generated_shapes(params: MaskGenerationSettings, resolution: int=256, n: int=300, seed: int=0) -> dict:
    rng = np.random.default_rng(seed)
    rows = [measure_mask_shape(generate_mask(resolution, params, rng)) for _ in range(n)]
    rows = [r for r in rows if not r.get('empty')]
    if not rows:
        return {'n': 0}
    agg: dict = {'n': len(rows)}
    for k in ('area_frac', 'cx_frac', 'cy_frac', 'w_frac', 'h_frac', 'solidity'):
        v = [r[k] for r in rows]
        agg[k] = {'mean': float(np.mean(v)), 'sd': float(np.std(v))}
    agg['touch_bottom'] = float(np.mean([r['touch_bottom'] for r in rows]))
    agg['multi_component'] = float(np.mean([r['n_components'] > 1 for r in rows]))
    agg['has_hole'] = float(np.mean([r['hole_frac'] > 0.001 for r in rows]))
    return agg

def calibrate_mask_area(params: MaskGenerationSettings, target_area_frac: float, resolution: int=256, n: int=200, seed: int=0, iters: int=12, verbose: bool=False) -> tuple[MaskGenerationSettings, dict]:
    (lo, hi) = (0.2, 3.0)
    (best, best_err, achieved) = (params, float('inf'), float('nan'))
    for i in range(iters):
        mid = (lo + hi) / 2
        cand = replace(params, radius_scale=mid)
        got = measure_generated_shapes(cand, resolution, n, seed).get('area_frac', {}).get('mean', 0.0)
        err = abs(got - target_area_frac) / max(1e-09, target_area_frac)
        if verbose:
            print(f'  [fit] iter {i:2d} scale={mid:.4f} area={got:.4f} target={target_area_frac:.4f} err={err:.3f}')
        if err < best_err:
            (best, best_err, achieved) = (cand, err, got)
        if got < target_area_frac:
            lo = mid
        else:
            hi = mid
    return (best, {'radius_scale': best.radius_scale, 'target_area_frac': target_area_frac, 'achieved_area_frac': achieved, 'rel_error': best_err, 'resolution': resolution, 'n': n, 'seed': seed})
