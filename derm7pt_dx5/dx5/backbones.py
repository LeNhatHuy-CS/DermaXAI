# Backbone trích đặc trưng: EfficientNet-B0/B3, ResNet-50 (torchvision), ViT-B/16 (timm).
#
# Mỗi backbone bỏ lớp phân loại, trả về vector đặc trưng sau global pooling (ViT: class token). Cả backbone được
# fine-tune cùng đầu của mô hình.
import os
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

from .runtime import sha256

FEATURE_DIM = {"efficientnet_b0": 1280, "efficientnet_b3": 1536, "resnet50": 2048, "vit_b16": 768}

# Checkpoint EfficientNet-B3 fine-tune trên ISIC 2019 (chọn theo AUC macro trên validation ISIC): kiểm bằng sha256.
ISIC_SHA256 = "b4bc11a37568b50300052e135e476e6def65018793e490d22717709a8c03865c"

# ViT-B/16 (timm, ImageNet-21k pretrain + ImageNet-1k fine-tune), dùng cùng ảnh 299/512 như các backbone khác:
# dynamic_img_pad đệm ảnh lên bội số 16, dynamic_img_size nội suy position embedding (14x14 -> 19x19 ở ảnh 299).
VIT_NAME = "vit_base_patch16_224.augreg2_in21k_ft_in1k"

# Với SGD lr 0.01 không warmup, ViT phân kỳ ngay epoch đầu. Như fine-tune ViT bằng SGD trong Dosovitskiy et al. (2021),
# chỉ với ViT: clip gradient toàn cục về norm 1.0 trước mỗi bước SGD, và warmup tuyến tính 30 bước đầu (5 epoch).
# lr trong param_groups được trả lại ngay sau bước, nên lịch giảm lr của từng công thức không đổi; Adam của bước suy
# luận ECBM không bị động tới.
WARMUP_STEPS, CLIP_NORM = 30, 1.0
STABILIZER_NOTE = (f"every SGD step: global gradient-norm clipping at {CLIP_NORM} and linear lr warmup over the first "
                   f"{WARMUP_STEPS} optimizer steps (5 epochs); lr schedule otherwise unchanged")


def install_sgd_warmup_clip(warmup_steps=WARMUP_STEPS, max_norm=CLIP_NORM):
    # Bọc torch.optim.SGD.step một lần cho cả tiến trình (gọi lại nhiều lần cũng không bọc chồng).
    # Mỗi optimizer tự đếm số bước đã đi (_warmup_steps_done) nên warmup tính riêng cho từng seed.
    if getattr(torch.optim.SGD, "_warmup_clip_installed", False):
        return
    original_step = torch.optim.SGD.step

    def step(self, closure=None):
        params = [p for group in self.param_groups for p in group["params"] if p.grad is not None]
        torch.nn.utils.clip_grad_norm_(params, max_norm)
        done = self.__dict__.get("_warmup_steps_done", 0)
        scale = min(1.0, (done + 1) / warmup_steps)
        saved = [group["lr"] for group in self.param_groups]
        for group in self.param_groups:
            group["lr"] = group["lr"] * scale
        try:
            return original_step(self, closure)
        finally:
            for group, lr in zip(self.param_groups, saved):
                group["lr"] = lr
            self._warmup_steps_done = done + 1

    torch.optim.SGD.step = step
    torch.optim.SGD._warmup_clip_installed = True


def find_isic_checkpoint(path=None, search_root=None):
    # Đường dẫn checkpoint ISIC 2019 khớp ISIC_SHA256.
    #
    # path: file chỉ định (chỉ kiểm file này). Không có path: tìm mọi best.pth dưới search_root (như notebook Kaggle,
    # nơi checkpoint nằm trong một dataset đính kèm).
    if path:
        candidates = [Path(path)]
    else:
        candidates = [Path(d) / "best.pth" for d, _, files in os.walk(search_root, followlinks=True)
                      if "best.pth" in files]
    for candidate in candidates:
        if candidate.exists() and sha256(candidate) == ISIC_SHA256:
            return candidate
    raise FileNotFoundError(f"Không có best.pth nào khớp sha256 ISIC trong {candidates}")


def build_backbone(name, init, pretrained=True, isic_weights=None):
    # Phần trích đặc trưng của backbone: ảnh -> vector FEATURE_DIM[name].
    #
    # init: "imagenet" (trọng số công khai) hoặc "isic" (chỉ EfficientNet-B3; isic_weights = đường dẫn đã kiểm sha256).
    # pretrained=False chỉ dùng khi nạp lại một checkpoint đã train (trọng số sẽ bị ghi đè).
    if name == "vit_b16":
        import timm  # chỉ cần khi dùng ViT
        return timm.create_model(VIT_NAME, pretrained=pretrained, num_classes=0, dynamic_img_size=True,
                                 dynamic_img_pad=True)
    if name == "efficientnet_b0":
        network = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        return nn.Sequential(network.features, network.avgpool)
    if name == "resnet50":
        network = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        return nn.Sequential(*list(network.children())[:-1])
    if name != "efficientnet_b3":
        raise ValueError(f"backbone lạ: {name}")
    use_imagenet = pretrained and init == "imagenet"
    network = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1 if use_imagenet else None)
    if pretrained and init == "isic":
        # Lấy phần features của checkpoint ISIC, bỏ đầu phân loại 8 lớp của ISIC.
        state = torch.load(isic_weights, map_location="cpu")["state_dict"]
        network.features.load_state_dict({k[len("features."):]: v for k, v in state.items() if k.startswith("features.")})
    return nn.Sequential(network.features, network.avgpool)


def init_record(name, init):
    # Mô tả trọng số khởi tạo, ghi vào hyperparameters của validation.json.
    if init == "imagenet":
        return {"efficientnet_b0": "ImageNet IMAGENET1K_V1", "efficientnet_b3": "ImageNet IMAGENET1K_V1",
                "resnet50": "ImageNet IMAGENET1K_V2",
                "vit_b16": "ImageNet timm augreg2_in21k_ft_in1k (ImageNet-21k pretrain, ImageNet-1k fine-tune)"}[name]
    return {"source": "ISIC 2019 fine-tune of EfficientNet-B3", "sha256": ISIC_SHA256}
