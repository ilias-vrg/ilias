from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...utils import MODEL_MAPPING
from .facebook import TEXT_MODELS as FB_MODELS


class TextFeatureExtractor(nn.Module):
    """
    Feature extractor class for text models.
    """

    def __init__(self, model: str, **kwargs):
        """
        Initialize the TextFeatureExtractor.

        Args:
            model (str): Name of the model.
            **kwargs: Additional arguments.

        Raises:
            ValueError: If the model is not supported.
        """
        super(TextFeatureExtractor, self).__init__()
        if model in FB_MODELS:
            from .facebook import FBModel

            kwargs.pop("pooling", None)
            self.model = FBModel(model=model, pooling="head", **kwargs)
        elif model in MODEL_MAPPING:
            from .openclip import OpenCLIPText

            self.model = OpenCLIPText(*MODEL_MAPPING[model])
        else:
            raise ValueError(f"Backbone {model} is not supported.")

    def forward(self, text: List[str]) -> torch.Tensor:
        """
        Forward pass for text feature extraction.

        Args:
            text (List[str]): List of text strings to extract features from.

        Returns:
            torch.Tensor: Extracted text features.
        """
        features = self.model._encode_text(text)
        return F.normalize(features, dim=-1)
