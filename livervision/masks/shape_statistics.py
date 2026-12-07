"""Training-only OLS shape aggregation and parameter fitting."""
from __future__ import annotations
import numpy as np
import math
from livervision.masks.mask_generation import MaskGenerationSettings
SOLIDITY_CONCAVE = 0.90

def summarize_shape_statistics(rows: list[dict]) -> dict:
    if not rows:
        return {'n': 0}
    agg: dict = {'n': len(rows)}
    for k in ('area_frac', 'cx_frac', 'cy_frac', 'w_frac', 'h_frac', 'solidity'):
        v = np.array([r[k] for r in rows], dtype=float)
        agg[k] = {'mean': float(v.mean()), 'sd': float(v.std()), 'p10': float(np.percentile(v, 10)), 'p90': float(np.percentile(v, 90))}
    for k in ('touch_left', 'touch_right', 'touch_top', 'touch_bottom'):
        agg[k] = float(np.mean([r[k] for r in rows]))
    agg['multi_component'] = float(np.mean([r['n_components'] > 1 for r in rows]))
    agg['has_hole'] = float(np.mean([r['hole_frac'] > 0.001 for r in rows]))
    agg['occluded_like'] = float(np.mean([r['n_components'] > 1 or r['hole_frac'] > 0.001 or r['solidity'] < SOLIDITY_CONCAVE for r in rows]))
    return agg

def settings_from_statistics(target: dict, base: MaskGenerationSettings | None=None) -> MaskGenerationSettings:
    base = base or MaskGenerationSettings()
    if not target.get('n'):
        return base
    jitter = math.sqrt(3) * max(target['cx_frac']['sd'], target['cy_frac']['sd'])
    rA = (max(0.02, target['w_frac']['p10'] / 2), max(0.03, target['w_frac']['p90'] / 2))
    rB = (max(0.02, target['h_frac']['p10'] / 2), max(0.03, target['h_frac']['p90'] / 2))
    from dataclasses import replace
    return replace(base, center_x_frac=float(target['cx_frac']['mean']), center_y_frac=float(target['cy_frac']['mean']), center_jitter=float(min(0.45, jitter)), rA_frac=(float(rA[0]), float(rA[1])), rB_frac=(float(rB[0]), float(rB[1])), bottom_anchor_p=float(min(1.0, target['touch_bottom'])), occluder_p=float(min(1.0, target['occluded_like'])), edge_bleed_columnwise=bool(target['touch_bottom'] > 0))
