"""Phần dùng chung của ECBM và GA-ECBM: cổng nhân embedding, xáo trộn concept, hai năng lượng E_class và E_concept.

Cài lại EBM_GL của mã gốc xmed-lab/ECBM (commit d38c43a) cho 7 nhóm concept categorical. Năng lượng thấp = tương thích.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..schema import NUM_CLASSES, STATE_COUNTS

HIDDEN_DIM, DROPOUT = 512, 0.2           # configs/cub.json của mã gốc


def embedding_gate(hidden, embedding):
    """Cổng nhân embedding của mã gốc: relu(h + h * normalize(e))."""
    return F.relu(hidden * (1.0 + F.normalize(embedding, dim=-1, eps=1e-12)))


def perturb_concepts(concepts, state_counts, sample_fraction=0.2, concept_fraction=0.2):
    """Bản categorical của cy_augment: chọn ceil(B·p_sample) ca và ceil(G·p_concept) nhóm, đổi mỗi ô được chọn sang
    một trạng thái hợp lệ khác (với nhóm nhị phân đúng bằng phép lật bit của mã gốc). Rút số ngẫu nhiên trên CPU."""
    perturbed = concepts.clone()
    if sample_fraction == 0 or concept_fraction == 0:
        return perturbed
    rows = torch.randperm(len(concepts))[:math.ceil(len(concepts) * sample_fraction)]
    groups = torch.randperm(len(state_counts))[:math.ceil(len(state_counts) * concept_fraction)]
    for group in groups.tolist():
        offsets = torch.randint(1, state_counts[group], (len(rows),))
        rows_device, offsets = rows.to(concepts.device), offsets.to(concepts.device)
        perturbed[rows_device, group] = (perturbed[rows_device, group] + offsets) % state_counts[group]
    return perturbed


class EnergyHeads(nn.Module):
    """Backbone + E_class(x, y) (ảnh–nhãn) + E_concept(x, c_g) (ảnh–concept từng nhóm).

    Lớp con thêm E_global(c, y): ECBM dùng MLP, GA-ECBM dùng bảng cộng tính. Thứ tự tạo tham số giữ đúng như mã cũ,
    nên cùng seed cho cùng trọng số khởi tạo và tên khoá trong state_dict khớp các checkpoint đã train."""

    def __init__(self, backbone, in_features, state_counts=None, num_classes=NUM_CLASSES, hidden_dim=HIDDEN_DIM,
                 dropout=DROPOUT):
        super().__init__()
        self.features = backbone
        self.state_counts = list(STATE_COUNTS if state_counts is None else state_counts)
        self.num_classes = num_classes
        self.dropout = nn.Dropout(p=dropout)
        # Embedding của nhãn và của từng trạng thái concept, khởi tạo N(0, 1) như mã gốc; dùng chung cho E_concept và E_global.
        self.class_embedding = nn.Parameter(torch.randn(num_classes, hidden_dim))
        self.concept_embeddings = nn.ParameterList([nn.Parameter(torch.randn(k, hidden_dim)) for k in self.state_counts])
        # Mã gốc: xy_fc1 / classifier_xy, xc_fc1 dùng chung / classifier_xc từng nhóm.
        self.class_projection = nn.Linear(in_features, hidden_dim)
        self.class_output = nn.Linear(hidden_dim, 1)
        self.concept_projection = nn.Linear(in_features, hidden_dim)
        self.concept_outputs = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in self.state_counts])

    def extract_features(self, images):
        """Ảnh -> vector đặc trưng backbone [B, D]."""
        return torch.flatten(self.features(images), 1)

    def class_energies(self, features):
        """E_class(x, y) cho mọi nhãn: [B, C]."""
        hidden = self.dropout(self.class_projection(features))
        return self.class_output(embedding_gate(hidden[:, None, :], self.class_embedding[None])).squeeze(-1)

    def concept_energies(self, features):
        """E_concept(x, c_g) cho mọi trạng thái của từng nhóm: list 7 tensor [B, K_g]."""
        hidden = self.dropout(self.concept_projection(features))
        return [output(embedding_gate(hidden[:, None, :], embedding[None])).squeeze(-1)
                for output, embedding in zip(self.concept_outputs, self.concept_embeddings)]
