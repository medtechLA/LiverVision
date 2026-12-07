"""DINOv2-L CLS features and the original torchmetrics KID estimator."""
from __future__ import annotations
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchmetrics.image.kid import KernelInceptionDistance
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_DEFAULT_MODEL_ID = 'facebook/dinov2-large'
_DEFAULT_INPUT_SIZE = 224
_FEATURE_DIM = 1024

class DINOv2Features(nn.Module):

    def __init__(self, model_id: str=_DEFAULT_MODEL_ID, input_size: int=_DEFAULT_INPUT_SIZE) -> None:
        super().__init__()
        from transformers import AutoModel
        self.backbone = AutoModel.from_pretrained(model_id)
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.input_size = input_size
        self.register_buffer('_mean', torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer('_std', torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1))

    @torch.inference_mode()
    def forward(self, x: Tensor) -> Tensor:
        if x.dim() != 4 or x.size(1) != 3:
            raise ValueError(f'Expected x of shape [B, 3, H, W], got {tuple(x.shape)}')
        if x.shape[-2:] != (self.input_size, self.input_size):
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode='bilinear', align_corners=False)
        x = (x - self._mean) / self._std
        out = self.backbone(pixel_values=x)
        return out.last_hidden_state[:, 0]

def make_kid(subset_size: int=50, subsets: int=50, model_id: str=_DEFAULT_MODEL_ID, input_size: int=_DEFAULT_INPUT_SIZE) -> KernelInceptionDistance:
    feature = DINOv2Features(model_id=model_id, input_size=input_size)
    return KernelInceptionDistance(feature=feature, subset_size=subset_size, subsets=subsets, normalize=True)
__all__ = ['DINOv2Features', 'make_kid', '_FEATURE_DIM']
