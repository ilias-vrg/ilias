import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

LIN_ADAPT_URL = "https://vrg.fel.cvut.cz/ilias_data/lin_adapt_layers/{model}.pth"


class LinearAdapter(nn.Module):
    def __init__(self, in_features, out_features):
        """Initialize a linear adapter layer.
        Args:
            in_features (int): Number of input features.
            out_features (int): Number of output features.
        """
        super(LinearAdapter, self).__init__()
        self.layer = nn.Linear(in_features, out_features)
        self.reset_parameters()

    def reset_parameters(self):
        """Reinitialize the layer parameters."""
        nn.init.xavier_uniform_(self.layer.weight)
        if self.layer.bias is not None:
            nn.init.constant_(self.layer.bias, 0.0)

    def forward(self, x):
        """Forward pass through the linear adapter layer.
        Args:
            x (torch.Tensor): Input tensor.
        Returns:
            torch.Tensor: Normalized output tensor.
        """
        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = self.layer(x)
        x = F.normalize(x, p=2, dim=-1)
        return x


class AdaptedModel(nn.Module):
    """
    A feature extractor followed by its linear adaptation layer: images in, adapted descriptors out.
    """

    def __init__(self, backbone: nn.Module, lin_adapt: nn.Module):
        """
        Initialize the AdaptedModel.

        Args:
            backbone (nn.Module): The feature extractor.
            lin_adapt (nn.Module): The linear adaptation layer, or nn.Identity for the plain backbone.
        """
        super(AdaptedModel, self).__init__()
        self.backbone = backbone
        self.lin_adapt = lin_adapt

    def forward(
        self, img: torch.Tensor, scales: List[float] = [1], rotate: List[float] = [0]
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            img (torch.Tensor): Input image tensor of shape (batch_size, 3, H, W),
                or (3, H, W) for a single image.
            scales (List[float]): List of scaling factors.
            rotate (List[float]): List of rotation angles in degrees.

        Returns:
            torch.Tensor: L2-normalized descriptors of shape (batch_size, dim).
        """
        if img.dim() == 3:
            img = img.unsqueeze(0)
        # the layer runs in float32, as in search.py
        return self.lin_adapt(self.backbone(img, scales, rotate).float())


def load_lin_adapt_layer(weights_path, use_gpu=False):
    """Load a linear adaptation layer from a given weights path.
    Args:
        weights_path (str): Path to the weights file, or the name of a model, in which
            case the layer provided for it is downloaded (and cached by torch.hub).
            If None, no adaptation is applied.
        use_gpu (bool): If True, load the layer on GPU; otherwise, load on CPU.
    Returns:
        LinearAdapter: An instance of the LinearAdapter with loaded weights.
    """
    lin_adapt_layer = nn.Identity()
    if weights_path is not None:
        if os.path.isfile(weights_path) or os.sep in weights_path:
            weights = torch.load(weights_path, map_location="cpu")
        else:
            weights = torch.hub.load_state_dict_from_url(
                LIN_ADAPT_URL.format(model=weights_path), map_location="cpu"
            )
        out_features, in_features = weights["layer.weight"].shape
        lin_adapt_layer = LinearAdapter(
            in_features=in_features, out_features=out_features
        )
        lin_adapt_layer.load_state_dict(weights)

        lin_adapt_layer.eval()
        if use_gpu:
            lin_adapt_layer = lin_adapt_layer.cuda()
        else:
            lin_adapt_layer = lin_adapt_layer.cpu()
    return lin_adapt_layer
