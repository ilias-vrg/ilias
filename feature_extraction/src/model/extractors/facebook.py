import sys
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from einops import rearrange
from functools import partial
from typing import List

from .generic_extractor import GenericFeatureExtractor
from ...datasets.transforms import MultiplierPadding

# timm models with the weights of the DINOv3 release.
MODEL_WEIGHTS = {
    "dinov3_vitb16": "vit_base_patch16_dinov3.lvd1689m",
    "dinov3_vitl16": "vit_large_patch16_dinov3.lvd1689m",
}

# dino.txt models: torch.hub repository, entry point and patch size.
DINOTXT_WEIGHTS = {
    "dinov2_vitl14_reg4_dinotxt": (
        "facebookresearch/dinov2",
        "dinov2_vitl14_reg4_dinotxt_tet1280d20h24l",
        14,
    ),
    "dinov3_vitl16_dinotxt": (
        "facebookresearch/dinov3",
        "dinov3_vitl16_dinotxt_tet1280d20h24l",
        16,
    ),
}

# Models that also encode text.
TEXT_MODELS = list(DINOTXT_WEIGHTS)


class FBModel(GenericFeatureExtractor):
    def __init__(self, **kwargs):
        """
        Initialize the FBModel.

        Args:
            **kwargs: Additional arguments passed to the GenericFeatureExtractor.
        """
        super(FBModel, self).__init__(**kwargs)

        if "moco" in self.name and self.pooling != "head":
            raise NotImplementedError("Only 'head' pooling is implemented for MoCo")
        if "swav" in self.name and self.pooling != "head":
            raise NotImplementedError("Only 'head' pooling is implemented for SwAV")

        self.model = self._get_model()
        self.pad = getattr(self.model, "pad", nn.Identity())

    def _get_model(self) -> nn.Module:
        """
        Get the appropriate model based on the name.

        Returns:
            nn.Module: The initialized model.

        Raises:
            NotImplementedError: If the model name is not recognized.
        """
        if "dinotxt" in self.name:
            return DINOTxt(name=self.name)
        elif "dinov3" in self.name:
            return DINOv3(name=self.name)
        elif "dinov2" in self.name:
            return DINOv2(name=self.name)
        elif "dino" in self.name:
            return DINO(name=self.name)
        elif "swav" in self.name:
            return SwAV()
        elif "moco" in self.name:
            return MoCo(name=self.name)
        else:
            raise NotImplementedError(f"Model '{self.name}' is not implemented.")

    def _extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features from the input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Extracted features.
        """
        if "head" == self.pooling or "dino" not in self.name:
            return self.model(x)

        _, tokens = self.model(x, True)
        return self.pooling_local(tokens)

    def _encode_text(self, text: List[str]) -> torch.Tensor:
        """
        Extract features from text, for the models in TEXT_MODELS.

        Args:
            text (List[str]): List of text strings.

        Returns:
            torch.Tensor: Text features.
        """
        return self.model._encode_text(text)


class DINO(nn.Module):
    def __init__(self, name: str):
        """
        Initialize the DINO model.

        Args:
            name (str): Name of the DINO model.
        """
        super(DINO, self).__init__()
        self.model = torch.hub.load("facebookresearch/dino:main", name)
        self.pad = MultiplierPadding(16) if "resnet50" not in name else nn.Identity()

    def forward(self, x: torch.Tensor, return_patch_token: bool = False):
        """
        Extract features from the input tensor.

        Args:
            x (torch.Tensor): Input tensor.
            return_patch_token (bool): Whether to return patch tokens.

        Returns:
            torch.Tensor or Tuple[torch.Tensor, torch.Tensor]: Extracted features.
        """
        x = self.pad(x)

        if not return_patch_token:
            return self.model(x)

        x = self.model.get_intermediate_layers(x)[-1]
        cls_token = x[:, 0]
        x = rearrange(x[:, 1:], "b l d -> b d l ()")

        return cls_token, x


class DINOv2(nn.Module):
    def __init__(self, name: str):
        """
        Initialize the DINOv2 model.

        Args:
            name (str): Name of the DINOv2 model.
        """
        super(DINOv2, self).__init__()
        self.model = torch.hub.load("facebookresearch/dinov2", name)
        self.pad = MultiplierPadding(14)

    def forward(self, x: torch.Tensor, return_patch_token: bool = False):
        """
        Extract features from the input tensor.

        Args:
            x (torch.Tensor): Input tensor.
            return_patch_token (bool): Whether to return patch tokens.

        Returns:
            torch.Tensor or Tuple[torch.Tensor, torch.Tensor]: Extracted features.
        """
        x = self.pad(x)

        if not return_patch_token:
            return self.model(x)

        x, cls_token = self.model.get_intermediate_layers(
            x, return_class_token=True, reshape=True
        )[-1]

        return cls_token, x


class DINOv3(nn.Module):
    def __init__(self, name: str):
        """
        Initialize the DINOv3 model, from the timm port of the released weights. The
        embedding is the normalized class token, as in the original model.

        Args:
            name (str): Name of the DINOv3 model.
        """
        super(DINOv3, self).__init__()
        self.model = timm.create_model(
            MODEL_WEIGHTS[name],
            pretrained=True,
            num_classes=0,
            global_pool="token",
            dynamic_img_size=True,
        )
        self.pad = MultiplierPadding(16)

    def forward(self, x: torch.Tensor, return_patch_token: bool = False):
        """
        Extract features from the input tensor.

        Args:
            x (torch.Tensor): Input tensor.
            return_patch_token (bool): Whether to return patch tokens.

        Returns:
            torch.Tensor or Tuple[torch.Tensor, torch.Tensor]: Extracted features.
        """
        x = self.pad(x)

        if not return_patch_token:
            return self.model(x)

        h, w = x.shape[-2] // 16, x.shape[-1] // 16
        x = self.model.forward_features(x)
        cls_token = x[:, 0]
        x = rearrange(
            x[:, self.model.num_prefix_tokens :], "b (h w) d -> b d h w", h=h, w=w
        )

        return cls_token, x


class DINOTxt(nn.Module):
    def __init__(self, name: str):
        """
        Initialize a dino.txt model: a DINOv2 or DINOv3 ViT-L backbone with a vision
        head aligned to a text encoder. The embedding is the class token and the mean
        patch token of the head, concatenated. Both releases tokenize with their own
        copy of OpenAI CLIP's tokenizer.

        Args:
            name (str): Name of the model, a key of DINOTXT_WEIGHTS.
        """
        super(DINOTxt, self).__init__()
        if name not in DINOTXT_WEIGHTS:
            raise NotImplementedError(f"Model '{name}' is not implemented.")
        repo, entry, patch_size = DINOTXT_WEIGHTS[name]
        if "dinov3" in repo:
            self.model, self.tokenizer = torch.hub.load(repo, entry)
        else:
            self.model = torch.hub.load(repo, entry)
            self.tokenizer = sys.modules["dinov2.hub.dinotxt"].get_tokenizer()
        self.pad = MultiplierPadding(patch_size)

    def forward(self, x: torch.Tensor, return_patch_token: bool = False):
        """
        Extract features from the input tensor.

        Args:
            x (torch.Tensor): Input tensor.
            return_patch_token (bool): Whether to return patch tokens (not supported).

        Returns:
            torch.Tensor: Extracted features.
        """
        if return_patch_token:
            raise NotImplementedError("Only 'head' pooling is implemented for dino.txt")
        return self.model.encode_image(self.pad(x))

    def _encode_text(self, text: List[str]) -> torch.Tensor:
        """
        Extract features from text.

        Args:
            text (List[str]): List of text strings.

        Returns:
            torch.Tensor: Text features.
        """
        tokens = self.tokenizer.tokenize(text).to(next(self.parameters()).device)
        return self.model.encode_text(tokens)


class SwAV(nn.Module):
    def __init__(self):
        """
        Initialize the SwAV model.
        """
        super(SwAV, self).__init__()
        self.model = torch.hub.load("facebookresearch/swav:main", "resnet50")
        self.model.fc = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the SwAV model.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            Tuple[torch.Tensor, None]: Extracted features and None (no patch tokens).
        """
        x = self.model(x)
        return x


class MoCo(nn.Module):
    MODELS_WEIGHTS = {
        "mocov3_resnet50": "https://dl.fbaipublicfiles.com/moco-v3/r-50-1000ep/r-50-1000ep.pth.tar",
        "mocov3_vitb16": "https://dl.fbaipublicfiles.com/moco-v3/vit-b-300ep/vit-b-300ep.pth.tar",
    }

    def __init__(self, name: str):
        """
        Initialize the MoCo model.

        Args:
            name (str): Name of the MoCo model.
        """
        super(MoCo, self).__init__()
        self.model, self.pad = self._initialize_model(name)

        url = self.MODELS_WEIGHTS[name]
        weights = torch.hub.load_state_dict_from_url(url)["state_dict"]
        weights = {
            k.replace("module.base_encoder.", ""): v
            for k, v in weights.items()
            if "base_encoder" in k
        }
        self.model.load_state_dict(weights, strict=False)

    def _initialize_model(self, name) -> tuple:
        """
        Initialize the MoCo model based on its name.

        Returns:
            Tuple[nn.Module, nn.Module]: The initialized model and padding module.
        """
        if "resnet" in name:
            from torchvision.models import resnet50

            model = resnet50(zero_init_residual=True)
            model.fc = nn.Identity()
            return model, nn.Identity()
        elif "vitb16" in name:
            from timm.models.vision_transformer import VisionTransformer, _cfg

            model = VisionTransformer(
                patch_size=16,
                embed_dim=768,
                depth=12,
                num_heads=12,
                mlp_ratio=4,
                qkv_bias=True,
                norm_layer=partial(nn.LayerNorm, eps=1e-6),
                num_classes=0,
                dynamic_img_size=True,
            )
            model.default_cfg = _cfg()
            return model, MultiplierPadding(16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features from the input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            Tuple[torch.Tensor, None]: Extracted features and None (no patch tokens).
        """
        x = self.pad(x)
        x = self.model(x)
        return x
