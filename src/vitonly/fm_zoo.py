"""Frozen foundation-model encoders behind one interface (step 16: the foundation-model benchmark).

Every encoder takes the same input as the rest of the pipeline, (N, 3, 224, 224) after eval_transform with the
encoder's own mean / std, and returns
    {"cls": (N, D), "gap": (N, D)}     one vector per slice (gap = mean of the patch tokens / feature-map cells)
plus `tokens(x) -> (N, h*w, D), (h, w)`, the patch grid, used for the explanation maps (fm_bench.cam_maps).

Only the pretraining changes between encoders; that is the point of the benchmark:

    name              pretraining data                         objective                      arch
    random_vit        none (random weights)                    none: the floor                ViT-B/16
    vit_sup           ImageNet photos                          supervised labels              ViT-B/16  (backbones.SPECS)
    mae               ImageNet photos                          masked-patch reconstruction    ViT-B/16  (backbones.SPECS)
    dinov2_b          142M curated photos (LVD-142M)           self-distillation              ViT-B/14  (backbones.SPECS) reference
    dinov2_s/_l       same, smaller / larger                   same                           ViT-S/L   (size ablation)
    biomedclip        15M PubMed figure-caption pairs          image-text contrastive (CLIP)  ViT-B/16  (open_clip, HF hub)
    radimagenet_r50   1.35M CT / MRI / ultrasound images       supervised radiology labels    ResNet-50 (weights attached as a Dataset)
    medsam_b          ~1.6M medical image-mask pairs           promptable segmentation        ViT-B/16 SAM encoder at 1024 px (HF hub)

A model whose weights cannot be loaded raises `Unavailable` with the reason; slice_embed / the notebook then skip it
and say why, so one missing download never kills the whole run.
"""
from __future__ import annotations

import glob
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)

BIOMEDCLIP_HUB = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
MEDSAM_HF = "wanglab/medsam-vit-base"          # MedSAM (Ma et al., Nat Commun 2024) in transformers' SamModel format
RADIMAGENET_GLOB = ("RadImageNet*ResNet50*.pt", "RadImageNet*ResNet50*.pth", "ResNet50*.pt", "radimagenet_resnet50*.pt*")

ZOO = {   # name -> (family shown in the tables, pretraining domain, one line for the report)
    "random_vit":      ("none", "none", "ViT-B/16, random weights: does pretraining matter at all?"),
    "vit_sup":         ("natural", "ImageNet, supervised", "ViT-B/16 trained with ImageNet labels"),
    "mae":             ("natural", "ImageNet, self-supervised", "ViT-B/16, masked autoencoder (BreastDCEDL's init)"),
    "dinov2_s":        ("natural", "LVD-142M, self-supervised", "DINOv2 ViT-S/14 (size ablation)"),
    "dinov2_b":        ("natural", "LVD-142M, self-supervised", "DINOv2 ViT-B/14: our current encoder, the reference"),
    "dinov2_l":        ("natural", "LVD-142M, self-supervised", "DINOv2 ViT-L/14 (size ablation)"),
    "biomedclip":      ("medical", "PubMed figures + captions", "BiomedCLIP ViT-B/16, image-text contrastive"),
    "radimagenet_r50": ("medical", "RadImageNet CT/MRI/US", "RadImageNet ResNet-50, supervised radiology labels"),
    "medsam_b":        ("medical", "medical image-mask pairs", "MedSAM ViT-B image encoder (segmentation)"),
}
DEFAULT_BENCH = ["random_vit", "vit_sup", "mae", "dinov2_b", "biomedclip", "radimagenet_r50", "medsam_b"]


class Unavailable(RuntimeError):
    """The encoder's weights or library could not be loaded (the run skips it and reports why)."""


def family(name: str) -> str:
    return ZOO.get(name, ("other",))[0]


# --------------------------------------------------------------------------------------------- wrappers
class _Frozen(nn.Module):
    mean, std, dim, batch = IMAGENET_MEAN, IMAGENET_STD, 768, 192

    def forward(self, x):
        t, _ = self.tokens(x)                               # CNN / SAM: no [CLS] token, so cls = gap
        g = t.mean(1)
        return {"cls": g, "gap": g}


class HFViT(_Frozen):
    """Everything in backbones.SPECS (MAE, supervised ViT, DINO, DINOv2) and a random-weight ViT-B/16."""

    def __init__(self, name):
        super().__init__()
        if name == "random_vit":
            from transformers import ViTConfig, ViTModel
            torch.manual_seed(0)
            self.model = ViTModel(ViTConfig(image_size=224, patch_size=16), add_pooling_layer=False)
            self.mean, self.std = IMAGENET_MEAN, IMAGENET_STD
        else:
            from .backbones import Backbone
            b = Backbone(name, train_blocks=0, grad_checkpointing=False)
            self.model, self.mean, self.std = b.model, b.mean, b.std
        self.dim = self.model.config.hidden_size
        self.batch = 64 if self.dim > 768 else 192

    def forward(self, x):
        h = self.model(pixel_values=x).last_hidden_state
        return {"cls": h[:, 0], "gap": h[:, 1:].mean(1)}

    def tokens(self, x):
        h = self.model(pixel_values=x).last_hidden_state[:, 1:]
        g = int(round(h.shape[1] ** 0.5))
        h = h[:, -g * g:]                                   # drops register tokens if a model has them
        return h, (g, g)


class BiomedCLIP(_Frozen):
    mean, std = CLIP_MEAN, CLIP_STD

    def __init__(self):
        super().__init__()
        try:
            import open_clip
            model, _ = open_clip.create_model_from_pretrained(BIOMEDCLIP_HUB)
        except Exception as e:                              # library missing, no internet, hub refused
            raise Unavailable(f"BiomedCLIP ({BIOMEDCLIP_HUB}): {type(e).__name__}: {e}. "
                              "Needs `pip install open_clip_torch` and Internet ON.") from e
        self.trunk = model.visual.trunk                     # a timm ViT-B/16
        self.dim = self.trunk.embed_dim

    def forward(self, x):
        h = self.trunk.forward_features(x)                 # (N, 1 + 196, 768), final norm applied
        return {"cls": h[:, 0], "gap": h[:, 1:].mean(1)}

    def tokens(self, x):
        h = self.trunk.forward_features(x)[:, 1:]
        return h, (14, 14)


def _find_radimagenet(path=None):
    if path and os.path.isfile(path):
        return path
    env = os.environ.get("RADIMAGENET_WEIGHTS")
    if env and os.path.isfile(env):
        return env
    for pat in RADIMAGENET_GLOB:
        for d in range(1, 6):
            hits = glob.glob("/kaggle/input/" + "*/" * d + pat)
            if hits:
                return hits[0]
    return None


class RadImageNetR50(_Frozen):
    """torchvision ResNet-50 with the RadImageNet weights (PyTorch export of the official model). The checkpoint
    is a Kaggle Dataset you attach (or RADIMAGENET_WEIGHTS=<path>); key prefixes are stripped and the load must
    match >= 95% of the backbone, otherwise the model is reported unavailable rather than run half-random."""
    batch = 256

    def __init__(self, path=None):
        super().__init__()
        import torchvision
        p = _find_radimagenet(path)
        if p is None:
            raise Unavailable("RadImageNet ResNet-50 weights not found: attach a Dataset with the PyTorch checkpoint "
                              f"(file name like {RADIMAGENET_GLOB[0]}) or set RADIMAGENET_WEIGHTS.")
        net = torchvision.models.resnet50(weights=None)
        sd = torch.load(p, map_location="cpu", weights_only=False)
        if isinstance(sd, nn.Module):
            sd = sd.state_dict()
        sd = sd.get("state_dict", sd.get("model", sd)) if isinstance(sd, dict) else sd
        own = net.state_dict()
        mapped = {}
        for k, v in sd.items():
            k2 = k
            for pre in ("module.", "backbone.", "encoder.", "model.", "base_model."):
                k2 = k2[len(pre):] if k2.startswith(pre) else k2
            if k2 in own and own[k2].shape == v.shape:
                mapped[k2] = v
            elif k2.split(".", 1)[-1] in own and own[k2.split(".", 1)[-1]].shape == v.shape:   # nn.Sequential exports
                mapped[k2.split(".", 1)[-1]] = v
        body = [k for k in own if not k.startswith("fc.")]
        hit = sum(k in mapped for k in body) / len(body)
        if hit < 0.95:
            raise Unavailable(f"RadImageNet checkpoint {p}: only {hit:.0%} of the ResNet-50 weights matched "
                              "(need >= 95%): wrong file / architecture.")
        net.load_state_dict(mapped, strict=False)
        self.body = nn.Sequential(*list(net.children())[:-2])
        self.dim, self.source = 2048, p

    def tokens(self, x):
        f = self.body(x)                                    # (N, 2048, 7, 7)
        return f.flatten(2).transpose(1, 2), tuple(f.shape[-2:])


class MedSAM(_Frozen):
    """SAM ViT-B image encoder fine-tuned on medical segmentation (MedSAM). It expects 1024 x 1024 input, so each
    224 crop is upsampled; that is ~20x the compute of a ViT-B at 224, hence the small batch."""
    batch = 16

    def __init__(self):
        super().__init__()
        try:
            from transformers import SamModel
            m = SamModel.from_pretrained(MEDSAM_HF)
        except Exception as e:
            raise Unavailable(f"MedSAM ({MEDSAM_HF}): {type(e).__name__}: {e}. Needs Internet ON.") from e
        self.enc = m.vision_encoder
        self.dim = 256                                      # the encoder's neck output (what SAM's decoder uses)

    def tokens(self, x):
        x = F.interpolate(x, size=(1024, 1024), mode="bilinear", align_corners=False)
        f = self.enc(pixel_values=x).last_hidden_state      # (N, 256, 64, 64)
        f = F.avg_pool2d(f, 4)                              # 16 x 16 grid: the same detail as the ViTs' patch grid
        return f.flatten(2).transpose(1, 2), tuple(f.shape[-2:])


def make(name: str, radimagenet_path=None) -> _Frozen:
    """A frozen encoder in eval mode, no gradients."""
    from .backbones import SPECS
    if name in SPECS or name == "random_vit":
        m = HFViT(name)
    elif name == "dinov2_l":
        SPECS.setdefault("dinov2_l", dict(hf="facebook/dinov2-large", kind="dinov2", mean=IMAGENET_MEAN,
                                          std=IMAGENET_STD))
        m = HFViT(name)
    elif name == "biomedclip":
        m = BiomedCLIP()
    elif name == "radimagenet_r50":
        m = RadImageNetR50(radimagenet_path)
    elif name == "medsam_b":
        m = MedSAM()
    else:
        raise ValueError(f"unknown encoder {name!r}; choose from {list(ZOO)} or backbones.SPECS")
    for p in m.parameters():
        p.requires_grad = False
    m.name = name
    return m.eval()
