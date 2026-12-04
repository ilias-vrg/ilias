import torch
import torch.nn as nn
import torch.nn.functional as F

from abc import ABC, abstractmethod
from collections import defaultdict
from typing import List, Union
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from ..pooling import PoolingFn, LocalDetector
from ...utils import IMAGENET_MEAN, IMAGENET_STD


class GenericFeatureExtractor(nn.Module, ABC):
    """
    Generic feature extractor class for different models.
    This class serves as a base class for feature extractors.
    It provides a common interface for feature extraction and their required attributes.
    """

    mixed_sizes = False

    def __init__(self, model: str, pooling: str, **kwargs):
        """
        Initialize the GenericFeatureExtractor.

        Args:
            model (str): Name of the model.
            pooling (str): Pooling method to use.
            **kwargs: Additional arguments.
        """
        super(GenericFeatureExtractor, self).__init__()

        self.name = model
        self.model = None
        self.mean = IMAGENET_MEAN
        self.std = IMAGENET_STD
        self.pad = nn.Identity()

        self.pooling = pooling
        self.pooling_local = PoolingFn[pooling.upper()].get_fn(**kwargs)
        self.l2_norm = (
            self._l2_norm
            if not isinstance(self.pooling_local, LocalDetector)
            else nn.Identity()
        )

    @abstractmethod
    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Abstract method to extract features from the input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Extracted features.
        """
        raise NotImplementedError

    def forward(
        self,
        img: Union[torch.Tensor, List[torch.Tensor]],
        scales: List[float] = [1],
        rotate: List[float] = [0],
    ) -> torch.Tensor:
        """
        Forward pass for feature extraction.

        Args:
            img (Union[torch.Tensor, List[torch.Tensor]]): Input image tensor, or a list
                of images of any size.
            scales (List[float]): List of scaling factors.
            rotate (List[float]): List of rotation angles in degrees.

        Returns:
            torch.Tensor: Normalized feature tensor.
        """
        extract = (
            self._extract_list if isinstance(img, list) else self._extract_features
        )

        if scales == [1] and rotate == [0]:
            return self.l2_norm(extract(img))

        features = []
        for scale in scales:
            img_scaled = self._rescale_image(img, scale)
            for angle in rotate:
                img_transformed = self._rotate_image(img_scaled, angle)
                features.append(self.l2_norm(extract(img_transformed).unsqueeze(1)))

        return self.l2_norm(torch.cat(features, dim=1).mean(dim=1))

    def _extract_list(self, images: List[torch.Tensor]) -> torch.Tensor:
        """
        Extract features from a list of images of any size. Unless the model takes such
        a list itself, each image is padded as the model pads its input, and the images
        with the same size are batched, so each image gets the same input as alone.

        Args:
            images (List[torch.Tensor]): Images of any size.

        Returns:
            torch.Tensor: Extracted features, in the order of the images.
        """
        if self.mixed_sizes:
            return self._extract_features(images)

        images = [self.pad(image) for image in images]
        groups = defaultdict(list)
        for i, image in enumerate(images):
            groups[image.shape].append(i)

        features = [None] * len(images)
        for idx in groups.values():
            batch = torch.stack([images[i] for i in idx])
            for i, feature in zip(idx, self._extract_features(batch)):
                features[i] = feature
        return torch.stack(features)

    def _rescale_image(
        self, img: Union[torch.Tensor, List[torch.Tensor]], scale: float
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        """
        Scale the input image.

        Args:
            img (Union[torch.Tensor, List[torch.Tensor]]): Input image tensor, or a list
                of images of any size.
            scale (float): Scaling factor.

        Returns:
            Union[torch.Tensor, List[torch.Tensor]]: Scaled image tensor or images.
        """
        if isinstance(img, list):
            return [self._rescale_image(x[None], scale)[0] for x in img]
        if scale == 1:
            return img.clone()
        return F.interpolate(
            img,
            scale_factor=scale,
            mode="bicubic",
            align_corners=False,
        )

    def _rotate_image(
        self, img: Union[torch.Tensor, List[torch.Tensor]], angle: float
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        """
        Rotate the input image.

        Args:
            img (Union[torch.Tensor, List[torch.Tensor]]): Input image tensor, or a list
                of images of any size.
            angle (float): Rotation angle in degrees.

        Returns:
            Union[torch.Tensor, List[torch.Tensor]]: Rotated image tensor or images.
        """
        if isinstance(img, list):
            return [self._rotate_image(x, angle) for x in img]
        if angle == 0:
            return img.clone()
        return TF.rotate(img, angle, InterpolationMode.BILINEAR)

    def _l2_norm(self, features: torch.Tensor) -> torch.Tensor:
        """
        Normalize the extracted features.

        Args:
            features (torch.Tensor): Extracted feature tensor.

        Returns:
            torch.Tensor: Normalized feature tensor.
        """
        return F.normalize(features, p=2, dim=-1)
