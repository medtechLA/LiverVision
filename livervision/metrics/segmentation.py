"""Binary Dice and NSD with a two-pixel tolerance on the evaluation grid."""
from __future__ import annotations

def dice(pred, gt) -> float:
    inter = int((pred & gt).sum())
    s = int(pred.sum()) + int(gt.sum())
    return 1.0 if s == 0 else 2.0 * inter / s

def _surface(mask):
    from scipy import ndimage
    return mask & ~ndimage.binary_erosion(mask)

def nsd(pred, gt, tau: float, spacing=None) -> float:
    from scipy import ndimage
    (sp, sg) = (_surface(pred), _surface(gt))
    (np_, ng) = (int(sp.sum()), int(sg.sum()))
    if np_ == 0 and ng == 0:
        return 1.0
    if np_ == 0 or ng == 0:
        return 0.0
    dt_to_gt = ndimage.distance_transform_edt(~sg, sampling=spacing)
    dt_to_pred = ndimage.distance_transform_edt(~sp, sampling=spacing)
    pred_ok = int((dt_to_gt[sp] <= tau).sum())
    gt_ok = int((dt_to_pred[sg] <= tau).sum())
    return (pred_ok + gt_ok) / (np_ + ng)
