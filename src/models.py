"""Public pretrained checkpoints used in E3 and E4, and the same architectures without weights (E2).

Set TORCH_HOME to choose where checkpoints are stored. Sources:
  resnet50_v1   torchvision ResNet50_Weights.IMAGENET1K_V1 (original recipe, 90 epochs)
  resnet50_v2   torchvision ResNet50_Weights.IMAGENET1K_V2 (same architecture, new recipe: long training,
                TrivialAugment, mixup, cutmix, label smoothing, EMA)
  resnet50_aa   Zhang (2019) anti-aliased ResNet-50, filter size 4, the package's default weights
                (package antialiased-cnns, licence CC BY-NC-SA 4.0). These were fine-tuned from the baseline
                network; the from-scratch file was not retrievable on 13 Dec 2026 (the bucket reports it as
                archived). The first convolution of this network is not filtered.
  vit_b_16      torchvision ViT_B_16_Weights.IMAGENET1K_V1

E11 adds four more architectures, each with torchvision's two public checkpoints (PAIRS below):
  <arch>_v1     IMAGENET1K_V1, "a simple training recipe" (torchvision's description)
  <arch>_v2     IMAGENET1K_V2, torchvision's "new training recipe". For wide_resnet50_2 the recipe adds
                FixRes fine-tuning; for mobilenet_v2 it is "a modified version" of the new recipe with tuned
                regularisation, and the published accuracy gain is only 0.3 points.
"""
import torchvision.models as tvm

NAMES = ["resnet50_v1", "resnet50_v2", "resnet50_aa", "vit_b_16"]
LABELS = {"resnet50_v1": "ResNet-50, original recipe", "resnet50_v2": "ResNet-50, new recipe",
          "resnet50_aa": "ResNet-50, anti-aliased", "vit_b_16": "ViT-B/16"}


# E11: architectures with an original-recipe (V1) and a new-recipe (V2) checkpoint in torchvision
_PAIR_ARCHS = {"resnet101": ("ResNet-101", tvm.resnet101, tvm.ResNet101_Weights),
               "resnext50_32x4d": ("ResNeXt-50 32x4d", tvm.resnext50_32x4d, tvm.ResNeXt50_32X4D_Weights),
               "wide_resnet50_2": ("Wide ResNet-50-2", tvm.wide_resnet50_2, tvm.Wide_ResNet50_2_Weights),
               "mobilenet_v2": ("MobileNetV2", tvm.mobilenet_v2, tvm.MobileNet_V2_Weights)}
PAIRS = {"resnet50": ("resnet50_v1", "resnet50_v2"), **{a: (a + "_v1", a + "_v2") for a in _PAIR_ARCHS}}
PAIR_LABELS = {"resnet50": "ResNet-50", **{a: v[0] for a, v in _PAIR_ARCHS.items()}}
EXTRA_NAMES = [n for a in _PAIR_ARCHS for n in PAIRS[a]]
for _a, (_lab, _, _) in _PAIR_ARCHS.items():
    LABELS[_a + "_v1"], LABELS[_a + "_v2"] = _lab + ", original recipe", _lab + ", new recipe"


def build(name, pretrained=True):
    arch, _, version = name.rpartition("_")
    if arch in _PAIR_ARCHS and version in ("v1", "v2"):
        _, fn, weights = _PAIR_ARCHS[arch]
        return fn(weights=getattr(weights, "IMAGENET1K_" + version.upper()) if pretrained else None)
    if name == "resnet50_v1":
        return tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
    if name == "resnet50_v2":
        return tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    if name == "vit_b_16":
        return tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)
    if name == "resnet50_aa":
        import antialiased_cnns
        return antialiased_cnns.resnet50(pretrained=pretrained, filter_size=4)
    raise ValueError(name)


if __name__ == "__main__":  # download all checkpoints
    for n in NAMES:
        m = build(n)
        print(n, sum(p.numel() for p in m.parameters()) / 1e6, "M parameters", flush=True)
