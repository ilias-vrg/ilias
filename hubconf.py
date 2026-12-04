dependencies = ["torch", "torchvision", "einops"]

# torch.hub lists every public callable here as an entry point, so the imports are
# underscored to keep only adapted_model and model_zoo visible.
from feature_extraction.src.model.feature_extractor import FeatureExtractor as _FeatureExtractor
from feature_extraction.src.datasets.transforms import InferenceTransforms as _InferenceTransforms
from knn_search.src.lin_adapt import AdaptedModel as _AdaptedModel
from knn_search.src.lin_adapt import load_lin_adapt_layer as _load_lin_adapt_layer


# model: (name, framework, pooling, resolution), as in feature_extraction/scripts/models.sh
# Only models whose weights are downloaded automatically are listed. Not listed, although
# they have a linear adaptation layer: CVNet, SuperGlobal, UNIC and the fine-tuned UNICOM
# models (their checkpoints have to be placed in feature_extraction/pretrained_models).
_MODELS = {
    "alexnet": ("AlexNet", "tv", "gem", 384),
    "resnet50.tv_in1k": ("ResNet50", "timm", "head", 384),
    "resnet101.tv_in1k": ("ResNet101", "timm", "head", 384),
    "densenet169.tv_in1k": ("DenseNet169", "timm", "head", 384),
    "inception_v4.tf_in1k": ("InceptionV4", "timm", "head", 512),
    "nasnetalarge.tf_in1k": ("NasNet-Large", "timm", "head", 512),
    "tf_efficientnet_b4.ns_jft_in1k": ("EfficientNet-B4", "timm", "head", 512),
    "vit_base_patch16_224.augreg_in1k": ("ViT-B/16 imagenet1k", "timm", "head", 384),
    "vit_base_patch16_224.augreg_in21k": ("ViT-B/16 imagenet21k", "timm", "head", 384),
    "vit_large_patch16_224.augreg_in21k": ("ViT-L/16 imagenet21k", "timm", "head", 384),
    "vit_large_patch16_224.augreg_in21k_ft_in1k": (
        "ViT-L/16 imagenet21k - ft imagenet1k",
        "timm",
        "head",
        384,
    ),
    "vit_large_patch16_384.augreg_in21k_ft_in1k": (
        "ViT-L/16@384 imagenet21k - ft imagenet1k",
        "timm",
        "head",
        512,
    ),
    "deit3_base_patch16_224.fb_in1k": ("DeiT III-B imagenet1k", "timm", "head", 384),
    "deit3_large_patch16_224.fb_in1k": ("DeiT III-L imagenet1k", "timm", "head", 384),
    "RN50.openai": ("OAI-CLIP ResNet50", "oc", "head", 384),
    "vit_base_patch16_clip_224.openai": ("OAI-CLIP ViT-B/16", "timm", "head", 384),
    "vit_large_patch14_clip_224.openai": ("OAI-CLIP ViT-L/14", "timm", "head", 384),
    "vit_large_patch14_clip_336.openai": ("OAI-CLIP ViT-L/14@336", "timm", "head", 512),
    "vit_large_patch14_clip_224.laion2b": ("OpenCLIP ViT-L/14", "timm", "head", 384),
    "dino_resnet50": ("DINO ResNet50", "fb", "head", 384),
    "dino_vitb16": ("DINO ViT-B/16", "fb", "head", 384),
    "swav": ("SWAV ResNet50", "fb", "head", 384),
    "mocov3_resnet50": ("MoCo v3 ResNet50", "fb", "head", 384),
    "mocov3_vitb16": ("MoCo v3 ViT-B/16", "fb", "head", 384),
    "convnext_base.fb_in1k": ("ConvNeXt-B In1K", "timm", "head", 384),
    "convnext_large.fb_in1k": ("ConvNeXt-L In1K", "timm", "head", 384),
    "convnext_base.fb_in22k": ("ConvNeXt-B In22K", "timm", "head", 384),
    "convnext_large.fb_in22k": ("ConvNeXt-L In22K", "timm", "head", 384),
    "convnext_base.clip_laion2b_augreg": ("OpenCLIP ConvNeXt-B", "timm", "head", 384),
    "convnext_large_mlp.clip_laion2b_ft_soup_320": (
        "OpenCLIP ConvNeXt-L@320",
        "timm",
        "head",
        512,
    ),
    "eva02_base_patch14_224.mim_in22k": ("EVA-02-B MIM In22K", "timm", "head", 384),
    "eva02_large_patch14_224.mim_in22k": ("EVA-02-L MIM In22K", "timm", "head", 384),
    "eva02_large_patch14_224.mim_m38m": (
        "EVA-02-L MIM Merged-38M",
        "timm",
        "head",
        384,
    ),
    "eva02_base_patch16_clip_224.merged2b": (
        "EVA-02-CLIP-B/16 Merged-2B",
        "timm",
        "head",
        384,
    ),
    "eva02_large_patch14_clip_336.merged2b": (
        "EVA-02-CLIP-L/14 Merged-2B",
        "timm",
        "head",
        512,
    ),
    "unicom_vit_base_patch16_224": ("UNICOM ViT-B/16", "unicom", "head", 384),
    "unicom_vit_large_patch14_224": ("UNICOM ViT-L/14", "unicom", "head", 384),
    "unicom_vit_large_patch14_336": ("UNICOM ViT-L/14@336", "unicom", "head", 512),
    "dinov2_vitb14": ("DINOv2 ViT-B/14", "fb", "head", 724),
    "dinov2_vitl14": ("DINOv2 ViT-L/14", "fb", "head", 724),
    "vit_base_patch16_siglip_224.webli": ("SigLIP ViT-B/16", "timm", "head", 384),
    "vit_base_patch16_siglip_256.webli": ("SigLIP ViT-B/16@256", "timm", "head", 384),
    "vit_base_patch16_siglip_384.webli": ("SigLIP ViT-B/16@384", "timm", "head", 512),
    "vit_base_patch16_siglip_512.webli": ("SigLIP ViT-B/16@512", "timm", "head", 724),
    "vit_large_patch16_siglip_256.webli": ("SigLIP ViT-L/16@256", "timm", "head", 384),
    "vit_large_patch16_siglip_384.webli": ("SigLIP ViT-L/16@384", "timm", "head", 512),
    "vit_base_patch16_clip_224.metaclip_2pt5b": (
        "MetaCLIP ViT-B/16",
        "timm",
        "head",
        384,
    ),
    "vit_large_patch14_clip_224.metaclip_2pt5b": (
        "MetaCLIP ViT-L/14",
        "timm",
        "head",
        384,
    ),
    "dinov2_vitb14_reg": ("DINOv2 ViT-B/14-reg", "fb", "head", 724),
    "dinov2_vitl14_reg": ("DINOv2 ViT-L/14-reg", "fb", "head", 724),
    "vit_base_patch16_siglip_384.v2_webli": (
        "SigLIP2 ViT-B/16@384",
        "timm",
        "head",
        512,
    ),
    "vit_base_patch16_siglip_512.v2_webli": (
        "SigLIP2 ViT-B/16@512",
        "timm",
        "head",
        724,
    ),
    "vit_large_patch16_siglip_384.v2_webli": (
        "SigLIP2 ViT-L/16@384",
        "timm",
        "head",
        512,
    ),
    "vit_large_patch16_siglip_512.v2_webli": (
        "SigLIP2 ViT-L/16@512",
        "timm",
        "head",
        724,
    ),
    "vit_pe_core_base_patch16_224.fb": ("PE ViT-B/16", "timm", "head", 384),
    "vit_pe_core_large_patch14_336.fb": ("PE ViT-L/14@336", "timm", "head", 512),
    "dinov3_vitb16": ("DINOv3 ViT-B/16", "fb", "head", 768),
    "dinov3_vitl16": ("DINOv3 ViT-L/16", "fb", "head", 768),
}


def model_zoo():
    """
    The models that `adapted_model` knows the settings of, each with a linear adaptation layer.

    Returns:
        dict: model -> {"name", "framework", "pooling", "resolution"}, i.e. a readable name
            of the model and the settings used for it in ILIAS.
    """
    return {
        model: {
            "name": name,
            "framework": framework,
            "pooling": pooling,
            "resolution": resolution,
        }
        for model, (name, framework, pooling, resolution) in _MODELS.items()
    }


def adapted_model(
    model: str = "vit_large_patch16_siglip_384.webli",
    framework: str = None,
    pooling: str = None,
    resolution: int = None,
    lin_adapt: bool = True,
    **kwargs,
):
    """
    A model used in ILIAS, with its linear adaptation layer attached.

    Args:
        model (str): Model backbone, as in `feature_extraction/extract.py`; see `model_zoo`.
        framework (str): Feature extraction framework. Default: the one used in ILIAS for this model.
        pooling (str): Pooling function. Default: the one used in ILIAS for this model.
        resolution (int): Resolution of the image preprocessing.
            Default: the one used in ILIAS for this model.
        lin_adapt (bool): If True, download and attach the linear adaptation layer
            provided for the model. If False, the plain backbone is returned.
        **kwargs: Additional arguments for the feature extractor.

    Returns:
        tuple: (model, preprocess)
            - model (AdaptedModel): maps images to L2-normalized descriptors, in eval mode.
            - preprocess (transforms.Compose): the image preprocessing of the model,
              mapping a PIL image to a tensor, at `resolution`.
    """
    defaults = _MODELS.get(model, (model, "timm", "head", 512))[1:]
    framework = framework or defaults[0]
    pooling = pooling or defaults[1]
    resolution = resolution or defaults[2]

    backbone = _FeatureExtractor[framework.upper()].get_model(
        model=model, pooling=pooling, **kwargs
    )

    layer = _load_lin_adapt_layer(model if lin_adapt else None)

    preprocess = _InferenceTransforms.RESIZE_LARGE.get_transforms(
        resolution=resolution, mean=backbone.mean, std=backbone.std
    )
    return _AdaptedModel(backbone, layer).eval(), preprocess
