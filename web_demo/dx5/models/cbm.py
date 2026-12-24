"""Joint CBM: Koh et al. (2020), yewsiang/ConceptBottleneck commit d6353f2, README "3. Joint" (Joint0.01Model).

7 nhóm concept categorical được viết thành 28 thuộc tính nhị phân (one-hot trong mỗi nhóm), như cách mã gốc
dùng 112 thuộc tính nhị phân của CUB.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..schema import NUM_CLASSES, STATE_COUNTS

DROPOUT = 0.5                            # F.dropout mặc định trong Inception3.forward
INIT_STD = 0.1                           # khởi tạo Inception3: truncnorm(-2, 2, scale=0.1) cho mọi Linear
ATTR_LOSS_WEIGHT = 0.01                  # λ của Joint0.01Model
N_ATTRIBUTES = sum(STATE_COUNTS)         # 28 trạng thái concept = 28 thuộc tính nhị phân
# Vị trí 28 thuộc tính của từng nhóm: nhóm g chiếm GROUP_SLICES[g].
GROUP_SLICES = [slice(int(sum(STATE_COUNTS[:g])), int(sum(STATE_COUNTS[:g + 1]))) for g in range(len(STATE_COUNTS))]


class JointCBM(nn.Module):
    """ModelXtoCtoY: đặc trưng backbone -> dropout 0.5 -> một FC(features, 1) cho mỗi thuộc tính -> logits thuộc tính
    đi thẳng vào đầu chẩn đoán Linear(28, 5) (không ReLU / sigmoid). 28 FC được gộp thành một Linear(features, 28)."""

    def __init__(self, backbone, in_features, n_attributes=N_ATTRIBUTES, num_classes=NUM_CLASSES, dropout=DROPOUT):
        super().__init__()
        self.features = backbone
        self.dropout = dropout
        self.attribute_fc = nn.Linear(in_features, n_attributes)
        with torch.no_grad():
            nn.init.trunc_normal_(self.attribute_fc.weight, std=INIT_STD, a=-2 * INIT_STD, b=2 * INIT_STD)
        self.class_fc = nn.Linear(n_attributes, num_classes)   # MLP(expand_dim=0): khởi tạo mặc định của PyTorch

    def attribute_logits(self, images):
        """Ảnh -> 28 logit thuộc tính [B, 28]."""
        features = torch.flatten(self.features(images), 1)
        return self.attribute_fc(F.dropout(features, p=self.dropout, training=self.training))

    def bottleneck(self, attribute_logits):
        """Đầu vào của đầu chẩn đoán: End2EndModel.forward_stage2 dùng logits thô."""
        return attribute_logits

    def forward(self, images):
        """Trả về (logits 5 lớp [B, 5], logits thuộc tính [B, 28])."""
        logits = self.attribute_logits(images)
        return self.class_fc(self.bottleneck(logits)), logits


def attribute_targets(concept_indices):
    """Chỉ số trạng thái [B, 7] -> 28 nhãn thuộc tính nhị phân (one-hot trong mỗi nhóm)."""
    return torch.cat([F.one_hot(concept_indices[:, g], count) for g, count in enumerate(STATE_COUNTS)], 1).float()


def imbalance_weights(train_concept_indices):
    """dataset.find_class_imbalance(multiple_attr=True): n / n_pos − 1 cho mỗi thuộc tính; 0 nếu train không có ca dương."""
    positives = attribute_targets(train_concept_indices).sum(0)
    weights = len(train_concept_indices) / positives.clamp_min(1) - 1
    return torch.where(positives > 0, weights, torch.zeros_like(weights))


def joint_loss(class_logits, attribute_logits, labels, attributes, attribute_weights, attr_loss_weight=ATTR_LOSS_WEIGHT):
    """train.py run_epoch (end2end): [CE(y)] + [λ·Σ_i w_i·BCEWithLogits(c_i)], tổng chia 1 + λ·n_attributes.
    Trả về (loss tổng, {"class": ..., "concept": ...})."""
    class_loss = F.cross_entropy(class_logits, labels)
    per_attribute = F.binary_cross_entropy_with_logits(attribute_logits, attributes, reduction="none").mean(0)
    concept_loss = (attribute_weights * per_attribute).sum()
    total = (class_loss + attr_loss_weight * concept_loss) / (1 + attr_loss_weight * attribute_logits.shape[1])
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite CBM training loss")
    return total, {"class": float(class_loss.detach()), "concept": float(concept_loss.detach())}


def replacement_values(attribute_logits):
    """tti.py: phân vị 5 / 95 của logit dự đoán từng thuộc tính trên tập được chấm. Trả về (thấp [28], cao [28])."""
    values = attribute_logits.numpy()
    return (torch.as_tensor(np.percentile(values, 5, axis=0), dtype=torch.float32),
            torch.as_tensor(np.percentile(values, 95, axis=0), dtype=torch.float32))


def intervene_attributes(stage2_inputs, attributes_true, groups, low, high):
    """Can thiệp: mỗi nhóm trong groups gán phân vị 95 cho trạng thái thật và phân vị 5 cho các trạng thái khác."""
    corrected = stage2_inputs.clone()
    for group in groups:
        part = GROUP_SLICES[group]
        truth = attributes_true[:, part]
        corrected[:, part] = (1 - truth) * low[part] + truth * high[part]
    return corrected
