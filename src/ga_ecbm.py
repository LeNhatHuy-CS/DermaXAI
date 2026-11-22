# GA-ECBM (Gated Additive ECBM): bản EfficientNet-B0 của mô hình trong paper (ga-ecbm/derm7pt/ecbm_derm7pt_paper_kaggle.ipynb,
# mục 6), viết trên CategoricalECBM của repo để train bằng quy trình chung (unified) như Black-box/CBM/ECBM.
#
#   E_global(c, y) = −(b_y + Σ_g θ_g(y, c_g))                 bảng cộng tính thay MLP của ECBM
#   E_k = w(k)·E_class + Σ_g E_concept_g + E_global,           w(k) = exp(−Σ_{i≤k} softplus(a_i)), w(0) = 1
#   log p_k(y | x, c_S) = −w(k)·E_class(x, y) + b_y + Σ_{g∈S} [−E_g(x, c*_g) + θ_g(y, c*_g)]
#                         + Σ_{g∉S} logsumexp_s [−E_g(x, s) + θ_g(y, s)] + const
# Vì cộng tính, posterior nhãn và concept chính xác ở dạng đóng (trùng exact_inference của src/ecbm.py với trọng số
# (w(k), 1, 1)); không cần duyệt 8.640 tổ hợp.
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.ecbm import CategoricalECBM, perturb_concepts

GATE_INIT = -1.5  # Derm7pt trong paper: w(7) ≈ 0.24


class GatedAdditiveECBM(CategoricalECBM):
    def __init__(self, *args, gate_init: float = GATE_INIT, **kwargs):
        super().__init__(*args, **kwargs)
        del self.global_projection, self.global_output  # bỏ MLP của E_global
        self.theta = nn.ParameterList([nn.Parameter(torch.zeros(self.num_classes, k)) for k in self.state_counts])
        self.label_bias = nn.Parameter(torch.zeros(self.num_classes))
        self.gate_steps = nn.Parameter(torch.full((len(self.state_counts),), float(gate_init)))

    # E_global(c, y) cho profile rời rạc [N, G] -> [N, C]; dùng được trong loss L_cy và exact_inference của ECBM.
    def global_class_energies(self, concepts: torch.Tensor) -> torch.Tensor:
        score = self.label_bias[None].expand(len(concepts), -1)
        for group, theta in enumerate(self.theta):
            score = score + theta[:, concepts[:, group]].T
        return -score

    # w(k) cho k = số nhóm đã xác minh (tensor số nguyên bất kỳ hình dạng).
    def gate(self, verified: torch.Tensor) -> torch.Tensor:
        steps = torch.cumsum(F.softplus(self.gate_steps), 0)
        w = torch.exp(-torch.cat([steps.new_zeros(1), steps]))
        return w[verified]

    def posterior_from_energies(self, e_class: torch.Tensor, e_concepts: Sequence[torch.Tensor],
                                mask: Optional[torch.Tensor] = None, values: Optional[torch.Tensor] = None,
                                class_weight: Optional[torch.Tensor] = None
                                ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        # mask [B, G] bool: nhóm đã xác minh; values [B, G]: trạng thái thật; class_weight [B]: trọng số nhánh ảnh.
        # Trả về log p(y | x, c_S) [B, C] và p(c_g | x, c_S) cho từng nhóm [B, K_g].
        weight = 1.0 if class_weight is None else class_weight[:, None]
        logits = -weight * e_class + self.label_bias[None]
        terms = []
        for group, energy in enumerate(e_concepts):
            t = -energy[:, None, :] + self.theta[group][None]  # [B, C, K_g]
            if mask is not None:
                states = torch.arange(t.shape[-1], device=t.device)[None]
                keep = (~mask[:, group:group + 1]) | (states == values[:, group:group + 1])
                t = t.masked_fill(~keep[:, None, :], -1e4)  # không dùng −inf để gradient không ra NaN
            terms.append(t)
            logits = logits + torch.logsumexp(t, -1)
        log_p_y = logits.log_softmax(-1)
        p_concepts = [(log_p_y.exp()[:, :, None] * t.softmax(-1)).sum(1) for t in terms]
        return log_p_y, p_concepts

    def posterior(self, features: torch.Tensor, mask=None, values=None, class_weight=None):
        return self.posterior_from_energies(self.class_energies(features), self.concept_energies(features),
                                            mask, values, class_weight)

    # Suy luận có can thiệp đúng như paper: nhánh ảnh nhân w(k), k = số nhóm đã xác minh.
    def intervene(self, features: torch.Tensor, mask: Optional[torch.Tensor] = None,
                  values: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        if mask is None:
            return self.posterior(features)
        return self.posterior(features, mask, values, self.gate(mask.sum(1)))


def _weighted_mean(per_case: torch.Tensor, labels: torch.Tensor, class_weights: Optional[torch.Tensor]) -> torch.Tensor:
    if class_weights is None:
        return per_case.mean()
    weight = class_weights[labels]
    return (per_case * weight).sum() / weight.sum()


# Loss của GA-ECBM = loss ECBM của quy trình chung (3·L_xy + L_xc + L_cy, trọng số lớp/trạng thái, xáo trộn concept;
# đúng công thức ecbm_training_loss) + L_post (NLL biên của nhãn và concept) + L_int (NLL nhãn khi xác minh ngẫu nhiên,
# nửa số ca tắt nhánh ảnh) + L_mono (phạt khi xác minh thêm một nhóm làm loss tăng). Các số hạng có trọng số 1 như paper;
# số hạng nhãn dùng trọng số lớp, số hạng concept dùng trọng số trạng thái, giống mọi loss của quy trình chung.
def ga_training_loss(model: GatedAdditiveECBM, images: torch.Tensor, concepts: torch.Tensor, labels: torch.Tensor,
                     weights=(3.0, 1.0, 1.0), perturbation=(0.2, 0.2), class_weights: Optional[torch.Tensor] = None,
                     concept_state_weights: Optional[Sequence[torch.Tensor]] = None
                     ) -> Tuple[torch.Tensor, Dict[str, float]]:
    features = model.extract_features(images)
    state_weights = concept_state_weights or [None] * len(model.state_counts)
    e_class = model.class_energies(features)
    e_concepts = model.concept_energies(features)

    # 1. Loss ECBM (cùng thứ tự gọi RNG với ecbm_training_loss: dropout E_class, dropout E_concept, xáo trộn concept).
    class_loss = F.cross_entropy(-e_class, labels, weight=class_weights)
    concept_loss = sum(F.cross_entropy(-energy, concepts[:, g], weight=state_weights[g])
                       for g, energy in enumerate(e_concepts))
    global_concepts = perturb_concepts(concepts, model.state_counts, *perturbation) if model.training else concepts
    global_loss = F.cross_entropy(-model.global_class_energies(global_concepts), labels, weight=class_weights)
    w_class, w_concept, w_global = weights
    base = w_class * class_loss + w_concept * concept_loss + w_global * global_loss

    # 2. L_post: posterior chưa can thiệp (k = 0).
    log_p_y, p_concepts = model.posterior_from_energies(e_class, e_concepts)
    post_class = F.nll_loss(log_p_y, labels, weight=class_weights)
    post_concept = sum(F.nll_loss(torch.log(p.clamp_min(1e-8)), concepts[:, g], weight=state_weights[g])
                       for g, p in enumerate(p_concepts)) / len(p_concepts)

    # 3. L_int: mỗi ca xác minh từng nhóm với xác suất r ~ U(0, 1); d ~ Bernoulli(0.5) tắt nhánh ảnh.
    batch, groups = concepts.shape
    mask = torch.rand(batch, groups, device=concepts.device) < torch.rand(batch, 1, device=concepts.device)
    drop = torch.rand(batch, device=concepts.device) < 0.5
    k = mask.sum(1)
    w_k = torch.where(drop, torch.zeros_like(k, dtype=e_class.dtype), model.gate(k))
    log_int, _ = model.posterior_from_energies(e_class, e_concepts, mask, concepts, w_k)
    loss_int = F.nll_loss(log_int, labels, reduction="none")

    # 4. L_mono: xác minh thêm một nhóm ngẫu nhiên chưa xác minh, phạt nếu loss nhãn tăng (cùng d).
    extra = torch.multinomial((~mask).float() + 1e-9, 1).squeeze(1)
    mask_more = mask.clone()
    mask_more[torch.arange(batch, device=concepts.device), extra] = True
    w_more = torch.where(drop, torch.zeros_like(k, dtype=e_class.dtype), model.gate(mask_more.sum(1)))
    log_more, _ = model.posterior_from_energies(e_class, e_concepts, mask_more, concepts, w_more)
    loss_more = F.nll_loss(log_more, labels, reduction="none")

    post = post_class + post_concept
    intervention = _weighted_mean(loss_int, labels, class_weights)
    mono = _weighted_mean(F.relu(loss_more - loss_int), labels, class_weights)
    total = base + post + intervention + mono
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite GA-ECBM training loss")
    return total, {"class": float(class_loss.detach()), "concept": float(concept_loss.detach()),
                   "global": float(global_loss.detach()), "post": float(post.detach()),
                   "int": float(intervention.detach()), "mono": float(mono.detach())}
