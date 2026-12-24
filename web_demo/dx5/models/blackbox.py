"""Black-box: Koh et al. (2020), yewsiang/ConceptBottleneck commit d6353f2, README "4b. Standard, No Bottleneck"."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..schema import NUM_CLASSES

DROPOUT = 0.5      # F.dropout mặc định trong Inception3.forward của mã gốc
INIT_STD = 0.1     # khởi tạo Inception3: truncated normal std 0.1 (±2 std) cho mọi Linear


class StandardModel(nn.Module):
    """ModelXtoY: đặc trưng backbone -> dropout 0.5 -> Linear(features, 5). Không có concept."""

    def __init__(self, backbone, in_features, num_classes=NUM_CLASSES, dropout=DROPOUT):
        super().__init__()
        self.features = backbone
        self.dropout = dropout
        self.fc = nn.Linear(in_features, num_classes)
        with torch.no_grad():
            nn.init.trunc_normal_(self.fc.weight, std=INIT_STD, a=-2 * INIT_STD, b=2 * INIT_STD)

    def forward(self, images):
        """Ảnh [B, 3, H, W] -> logits 5 lớp [B, 5]."""
        features = torch.flatten(self.features(images), 1)
        return self.fc(F.dropout(features, p=self.dropout, training=self.training))
