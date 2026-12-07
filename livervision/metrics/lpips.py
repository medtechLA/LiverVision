"""Paired LPIPS-AlexNet with the original 256-pixel preprocessing."""
import torch.nn.functional as F
from torch import Tensor
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
_DEFAULT_NET = 'alex'
_DEFAULT_INPUT_SIZE = 256

class NormalizedResizedLPIPS(LearnedPerceptualImagePatchSimilarity):

    def __init__(self, net_type: str=_DEFAULT_NET, reduction: str='mean', normalize: bool=True, input_size: int=_DEFAULT_INPUT_SIZE, **kwargs) -> None:
        super().__init__(net_type=net_type, reduction=reduction, normalize=normalize, **kwargs)
        self.input_size = input_size

    def update(self, img1: Tensor, img2: Tensor) -> None:
        if img1.shape[-2:] != (self.input_size, self.input_size):
            img1 = F.interpolate(img1, size=(self.input_size, self.input_size), mode='bilinear', align_corners=False)
        if img2.shape[-2:] != (self.input_size, self.input_size):
            img2 = F.interpolate(img2, size=(self.input_size, self.input_size), mode='bilinear', align_corners=False)
        super().update(img1, img2)

def make_lpips(net_type: str=_DEFAULT_NET, reduction: str='mean') -> LearnedPerceptualImagePatchSimilarity:
    return NormalizedResizedLPIPS(net_type=net_type, reduction=reduction, normalize=True)
__all__ = ['make_lpips', 'NormalizedResizedLPIPS']
