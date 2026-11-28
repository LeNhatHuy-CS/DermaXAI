# ECBM: Categorical ECBM (Xu et al., ICLR 2024), cài lại theo mã gốc xmed-lab/ECBM cho 7 nhóm concept Derm7pt.
# Ba năng lượng: E_class(x, y) ảnh–nhãn, E_concept(x, c) ảnh–concept, E_global(c, y) concept–nhãn.
# Năng lượng thấp nghĩa là tương thích cao; mỗi nhóm concept là một biến categorical có K_g trạng thái.
import itertools
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


# Cổng nhân embedding của mã gốc: relu(h + h * normalize(e)).
def _gate(hidden: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
    return F.relu(hidden * (1.0 + F.normalize(embedding, dim=-1, eps=1e-12)))


class CategoricalECBM(nn.Module):
    def __init__(
        self,
        concept_names: Sequence[str],
        concept_num_classes: Dict[str, int],
        num_classes: int = 2,
        pretrained: bool = True,
        hidden_dim: int = 32,
        dropout: float = 0.2,
        backbone: str = "efficientnet_b0",
        in_features: Optional[int] = None,
    ):
        super().__init__()
        self.concept_names = list(concept_names)
        self.state_counts = [int(concept_num_classes[name]) for name in self.concept_names]
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim

        if backbone == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            network = models.efficientnet_b0(weights=weights)
            in_features = network.classifier[1].in_features  # 1280 chiều
            self.features = nn.Sequential(network.features, network.avgpool)
        elif backbone == "resnet101":
            # Backbone của mã gốc (networks/backbone.py): ResNet101 ImageNet V2, bỏ lớp fc, 2048 chiều.
            weights = models.ResNet101_Weights.IMAGENET1K_V2 if pretrained else None
            network = models.resnet101(weights=weights)
            in_features = network.fc.in_features
            self.features = nn.Sequential(*list(network.children())[:-1])
        elif backbone == "none":
            # Đầu vào là vector đặc trưng đã trích sẵn từ encoder đóng băng (vd. DermFM-Zero, 768 chiều).
            if not in_features:
                raise ValueError("backbone='none' requires in_features")
            self.features = nn.Identity()
        else:
            raise ValueError(f"Unknown ECBM backbone: {backbone}")
        self.dropout = nn.Dropout(p=dropout)

        # Embedding nhãn và từng trạng thái concept, khởi tạo N(0, 1) như mã gốc.
        # Một embedding cho mỗi trạng thái, dùng chung cho E_concept và E_global.
        self.class_embedding = nn.Parameter(torch.randn(num_classes, hidden_dim))
        self.concept_embeddings = nn.ParameterList(
            [nn.Parameter(torch.randn(count, hidden_dim)) for count in self.state_counts])

        # Mã gốc: xy_fc1/classifier_xy, xc_fc1 dùng chung/classifier_xc từng nhóm, concept_proj/classifier_cy.
        self.class_projection = nn.Linear(in_features, hidden_dim)
        self.class_output = nn.Linear(hidden_dim, 1)
        self.concept_projection = nn.Linear(in_features, hidden_dim)
        self.concept_outputs = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in self.state_counts])
        self.global_projection = nn.Linear(len(self.state_counts) * hidden_dim, hidden_dim)
        self.global_output = nn.Linear(hidden_dim, 1)

        # Mọi concept profile (3·3·5·4·3·2·8 = 8.640 với Derm7pt) cho exact enumeration; không lưu vào state_dict.
        profiles = torch.tensor(list(itertools.product(*[range(count) for count in self.state_counts])), dtype=torch.long)
        self.register_buffer("profiles", profiles, persistent=False)

    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        return torch.flatten(self.features(images), 1)

    # E_class(x, y) cho mọi nhãn: [B, C].
    def class_energies(self, features: torch.Tensor) -> torch.Tensor:
        hidden = self.dropout(self.class_projection(features))
        return self.class_output(_gate(hidden[:, None, :], self.class_embedding[None])).squeeze(-1)

    # E_concept(x, c_g) cho mọi trạng thái của từng nhóm: list [B, K_g].
    def concept_energies(self, features: torch.Tensor) -> List[torch.Tensor]:
        hidden = self.dropout(self.concept_projection(features))
        return [output(_gate(hidden[:, None, :], embedding[None])).squeeze(-1)
                for output, embedding in zip(self.concept_outputs, self.concept_embeddings)]

    # E_global(c, y) từ vector concept đã ghép [..., 7d] và vector nhãn [..., d].
    def _global_energy(self, concept_vector: torch.Tensor, class_vector: torch.Tensor) -> torch.Tensor:
        return self.global_output(_gate(self.global_projection(concept_vector), class_vector)).squeeze(-1)

    def concept_vector(self, concepts: torch.Tensor) -> torch.Tensor:
        # Trạng thái rời rạc [N, 7] -> embedding chưa chuẩn hóa đã ghép [N, 7d] (c_embed_cy của mã gốc).
        return torch.cat([embedding[concepts[:, group]] for group, embedding in enumerate(self.concept_embeddings)], dim=-1)

    # E_global(c, y) cho mọi nhãn với profile cố định: [N, C].
    def global_class_energies(self, concepts: torch.Tensor) -> torch.Tensor:
        vector = self.concept_vector(concepts)
        return self._global_energy(vector[:, None, :], self.class_embedding[None])

    # Năng lượng nới lỏng của Algorithm 1: concept/nhãn là xác suất, nhân với embedding.
    def relaxed_energy(self, features, concept_probabilities, class_probabilities, weights, hard_global=True):
        class_vector = class_probabilities @ self.class_embedding
        class_hidden = self.dropout(self.class_projection(features))
        concept_hidden = self.dropout(self.concept_projection(features))
        mixed = [probability @ embedding for probability, embedding in zip(concept_probabilities, self.concept_embeddings)]
        e_class = self.class_output(_gate(class_hidden, class_vector)).squeeze(-1)
        e_concept = sum(output(_gate(concept_hidden, vector)).squeeze(-1)
                        for output, vector in zip(self.concept_outputs, mixed))
        if hard_global:
            # Mã gốc làm cứng concept trước E_global ở mỗi bước, nên E_global không có gradient về concept.
            global_vector = self.concept_vector(torch.stack([p.argmax(-1) for p in concept_probabilities], dim=-1))
        else:
            global_vector = torch.cat(mixed, dim=-1)
        e_global = self._global_energy(global_vector, class_vector)
        w_class, w_concept, w_global = weights
        return w_class * e_class + w_concept * e_concept + w_global * e_global


# Bản categorical của cy_augment: chọn ceil(B·p_sample) ca và ceil(G·p_concept) nhóm dùng chung,
# đổi mỗi ô được chọn sang một trạng thái hợp lệ khác; nhóm nhị phân đúng bằng phép lật bit.
def perturb_concepts(concepts: torch.Tensor, state_counts: Sequence[int], sample_fraction: float = 0.2,
                     concept_fraction: float = 0.2, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    perturbed = concepts.clone()
    if sample_fraction == 0 or concept_fraction == 0:
        return perturbed
    rows = torch.randperm(len(concepts), generator=generator)[:math.ceil(len(concepts) * sample_fraction)]
    groups = torch.randperm(len(state_counts), generator=generator)[:math.ceil(len(state_counts) * concept_fraction)]
    for group in groups.tolist():
        offsets = torch.randint(1, state_counts[group], (len(rows),), generator=generator)
        rows_device, offsets = rows.to(concepts.device), offsets.to(concepts.device)
        perturbed[rows_device, group] = (perturbed[rows_device, group] + offsets) % state_counts[group]
    return perturbed


# Loss của mã gốc: λ_xy·CE(−E_class) + λ_xc·Σ_g CE(−E_concept_g) + λ_cy·CE(−E_global(c̃, ·)),
# với c̃ là concept thật đã xáo trộn khi train. Mã gốc không có trọng số; quy trình chung truyền thêm
# trọng số lớp cho hai loss chẩn đoán và trọng số trạng thái cho từng nhóm concept, giống Soft/Hard CBM.
def ecbm_training_loss(model: CategoricalECBM, images, concepts, labels, weights=(3.0, 1.0, 1.0),
                       perturbation=(0.2, 0.2), class_weights: Optional[torch.Tensor] = None,
                       concept_state_weights: Optional[Sequence[torch.Tensor]] = None,
                       concept_criteria: Optional[Sequence] = None
                       ) -> Tuple[torch.Tensor, Dict[str, float]]:
    features = model.extract_features(images)
    state_weights = concept_state_weights or [None] * len(model.state_counts)
    class_loss = F.cross_entropy(-model.class_energies(features), labels, weight=class_weights)
    if concept_criteria is not None:
        # Loss concept tùy chọn (vd. hai tầng có/không -> loại của src.concept_loss) trên logits = -E_concept.
        concept_loss = sum(criterion(-energy, concepts[:, group]) for group, (criterion, energy)
                           in enumerate(zip(concept_criteria, model.concept_energies(features))))
    else:
        concept_loss = sum(F.cross_entropy(-energy, concepts[:, group], weight=state_weights[group])
                           for group, energy in enumerate(model.concept_energies(features)))
    global_concepts = perturb_concepts(concepts, model.state_counts, *perturbation) if model.training else concepts
    if getattr(model, "image_conditioned_global", False):
        global_energies = model.global_class_energies(global_concepts, features)  # AGE-ECBM: E_global phụ thuộc ảnh
    else:
        global_energies = model.global_class_energies(global_concepts)
    global_loss = F.cross_entropy(-global_energies, labels, weight=class_weights)
    w_class, w_concept, w_global = weights
    total = w_class * class_loss + w_concept * concept_loss + w_global * global_loss
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite ECBM training loss")
    return total, {"class": float(class_loss.detach()), "concept": float(concept_loss.detach()),
                   "global": float(global_loss.detach())}


# Loss "train như suy luận" (joint likelihood): lấy đúng phân phối đồng thời mà exact inference dùng,
# p(c, y | x) ∝ exp(−[w·E_class + w·Σ_g E_concept + w·E_global]) trên mọi profile, rồi tối ưu
# −log p(y | x) (trọng số lớp) và trung bình theo nhóm −log p(c_g | x) (trọng số trạng thái) — đúng hai đầu ra được chấm.
def ecbm_joint_loss(model: CategoricalECBM, features: torch.Tensor, concepts: torch.Tensor, labels: torch.Tensor,
                    weights=(1.0, 1.0, 1.0), class_weights: Optional[torch.Tensor] = None,
                    concept_state_weights: Optional[Sequence[torch.Tensor]] = None,
                    concept_loss_weight: float = 1.0) -> Tuple[torch.Tensor, Dict[str, float]]:
    if not math.isfinite(concept_loss_weight) or concept_loss_weight < 0:
        raise ValueError("concept_loss_weight must be finite and nonnegative")
    w_class, w_concept, w_global = weights
    profiles = model.profiles
    e_class = model.class_energies(features)
    e_concepts = model.concept_energies(features)
    if getattr(model, "image_conditioned_global", False):
        e_global = model.global_profile_energies(features)
    else:
        e_global = model.global_class_energies(profiles)[None]
    concept_sum = sum(energy[:, profiles[:, group]] for group, energy in enumerate(e_concepts))
    log_joint = -(w_class * e_class[:, None, :] + w_concept * concept_sum[:, :, None] + w_global * e_global)
    log_joint = log_joint - torch.logsumexp(log_joint.flatten(1), dim=1)[:, None, None]
    log_class = torch.logsumexp(log_joint, dim=1)  # [B, C]
    log_profile = torch.logsumexp(log_joint, dim=2)  # [B, P]
    class_loss = F.nll_loss(log_class, labels, weight=class_weights)
    state_weights = concept_state_weights or [None] * len(model.state_counts)
    concept_losses = []
    for group, count in enumerate(model.state_counts):
        log_marginal = torch.stack([torch.logsumexp(log_profile[:, profiles[:, group] == state], dim=1)
                                    for state in range(count)], dim=1)  # [B, K_g]
        concept_losses.append(F.nll_loss(log_marginal, concepts[:, group], weight=state_weights[group]))
    concept_loss = torch.stack(concept_losses).mean()
    total = class_loss + concept_loss_weight * concept_loss
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite ECBM joint loss")
    return total, {"joint_class": float(class_loss.detach()), "joint_concept": float(concept_loss.detach())}


# Loss huấn luyện có can thiệp (giai đoạn 2): mỗi ca chọn ngẫu nhiên một tập concept S (mỗi concept vào S với xác suất
# q ~ U(0, 1) riêng của ca), cố định S về nhãn thật, rồi tối ưu bằng suy luận chính xác có ràng buộc:
#   L_int = −log p(y | x, c_S)   (trọng số lớp)      — chẩn đoán đúng sau khi bác sĩ sửa;
#   L_lan = −log p(c_g | x, c_S) với g ∉ S (trọng số trạng thái) — sửa một concept kéo đúng các concept còn lại.
# Profile bị loại được gán −1e4 (không dùng −inf) để gradient của logsumexp không ra NaN.
def ecbm_intervention_loss(model: CategoricalECBM, features: torch.Tensor, concepts: torch.Tensor, labels: torch.Tensor,
                           weights=(1.0, 1.0, 1.0), class_weights: Optional[torch.Tensor] = None,
                           concept_state_weights: Optional[Sequence[torch.Tensor]] = None,
                           clamp: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, float]]:
    w_class, w_concept, w_global = weights
    profiles = model.profiles
    e_class = model.class_energies(features)
    e_concepts = model.concept_energies(features)
    if getattr(model, "image_conditioned_global", False):
        e_global = model.global_profile_energies(features)
    else:
        e_global = model.global_class_energies(profiles)[None]
    concept_sum = sum(energy[:, profiles[:, group]] for group, energy in enumerate(e_concepts))
    log_joint = -(w_class * e_class[:, None, :] + w_concept * concept_sum[:, :, None] + w_global * e_global)
    batch, groups = concepts.shape
    if clamp is None:
        clamp = torch.rand(batch, groups) < torch.rand(batch, 1)
    clamp = clamp.to(features.device)
    allowed = ((profiles[None] == concepts[:, None, :]) | ~clamp[:, None, :]).all(-1)  # [B, P]
    log_joint = log_joint.masked_fill(~allowed[:, :, None], -1e4)
    log_joint = log_joint - torch.logsumexp(log_joint.flatten(1), dim=1)[:, None, None]
    int_loss = F.nll_loss(torch.logsumexp(log_joint, dim=1), labels, weight=class_weights)
    log_profile = torch.logsumexp(log_joint, dim=2)
    state_weights = concept_state_weights or [None] * len(model.state_counts)
    numerator, denominator = 0.0, 0.0
    for group, count in enumerate(model.state_counts):
        log_marginal = torch.stack([torch.logsumexp(log_profile[:, profiles[:, group] == state], dim=1)
                                    for state in range(count)], dim=1)
        per_case = F.nll_loss(log_marginal, concepts[:, group], weight=state_weights[group], reduction="none")
        case_weight = (state_weights[group][concepts[:, group]] if state_weights[group] is not None
                       else torch.ones_like(per_case))
        free = (~clamp[:, group]).float()
        numerator = numerator + (per_case * free).sum()
        denominator = denominator + (case_weight * free).sum()
    spread_loss = numerator / denominator.clamp_min(1e-6) if torch.is_tensor(denominator) else torch.zeros((), device=features.device)
    total = int_loss + spread_loss
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite ECBM intervention loss")
    return total, {"int_class": float(int_loss.detach()), "int_spread": float(spread_loss.detach())}


# Suy luận gradient (Algorithm 1): Adam trên logits concept/nhãn khởi tạo 0, không nhận nhãn hay concept thật.
# Thay dừng sớm theo mean năng lượng cả batch của mã gốc bằng số bước cố định, giữ điểm năng lượng thấp nhất từng ca.
def gradient_inference(model: CategoricalECBM, features: torch.Tensor, weights=(1.0, 1.0, 0.01), steps: int = 80,
                       lr: float = 0.1, hard_global: bool = True) -> Dict[str, torch.Tensor]:
    features = features.detach()
    with torch.enable_grad():
        concept_logits = [torch.zeros(len(features), count, device=features.device, requires_grad=True)
                          for count in model.state_counts]
        class_logits = torch.zeros(len(features), model.num_classes, device=features.device, requires_grad=True)
        variables = concept_logits + [class_logits]
        optimizer = torch.optim.Adam(variables, lr=lr)
        best_energy = torch.full((len(features),), float("inf"), device=features.device)
        best_concepts = [torch.zeros_like(logits) for logits in concept_logits]
        best_classes = torch.zeros_like(class_logits)
        for step in range(steps + 1):
            concepts = [logits.softmax(-1) for logits in concept_logits]
            classes = class_logits.softmax(-1)
            energy = model.relaxed_energy(features, concepts, classes, weights, hard_global)
            if not torch.isfinite(energy).all():
                raise FloatingPointError("Non-finite ECBM inference energy")
            with torch.no_grad():
                improved = energy < best_energy
                best_energy = torch.where(improved, energy, best_energy)
                best_concepts = [torch.where(improved[:, None], value, previous)
                                 for value, previous in zip(concepts, best_concepts)]
                best_classes = torch.where(improved[:, None], classes, best_classes)
            if step == steps:
                break
            optimizer.zero_grad(set_to_none=True)
            for variable, gradient in zip(variables, torch.autograd.grad(energy.sum(), variables)):
                variable.grad = gradient
            optimizer.step()
    return {"class_probabilities": best_classes.detach(),
            "concept_probabilities": [value.detach() for value in best_concepts], "energy": best_energy.detach()}


# Suy luận gradient đúng như GradientInference.run_optim của mã gốc (xmed-lab/ECBM, commit d38c43a):
# Adam trên logits concept/nhãn; mục tiêu là trung bình theo batch của λ_xy·E_class + λ_xc·ΣE_concept + λ_cy·E_global,
# concept làm cứng (argmax) trước E_global. Dừng khi trung bình E_class của CẢ batch không giảm quá `delta`
# trong `patience` bước liên tiếp (utils.EarlyStopping, delta=1); đọc kết quả ở bước cuối, không giữ bước tốt nhất.
# Kết quả vì vậy phụ thuộc cách chia batch (mã gốc: 64 ca theo thứ tự tập dữ liệu).
# Mã gốc không giới hạn số bước; max_steps chỉ để chặn vòng lặp vô hạn và được trả về để báo cáo.
def official_gradient_inference(model: CategoricalECBM, features: torch.Tensor, weights=(1.0, 1.0, 0.01),
                                lr: float = 0.1, patience: int = 10, delta: float = 1.0, max_steps: int = 10000,
                                concept_logits: Optional[Sequence[torch.Tensor]] = None,
                                class_logits: Optional[torch.Tensor] = None) -> Dict[str, Any]:
    if model.training:
        raise ValueError("Call model.eval() before official gradient inference (dropout must be off)")
    features = features.detach()
    count, device = len(features), features.device
    concept_logits = [(torch.zeros(count, states, device=device) if concept_logits is None
                       else concept_logits[group].detach().clone()).requires_grad_(True)
                      for group, states in enumerate(model.state_counts)]
    class_logits = (torch.zeros(count, model.num_classes, device=device) if class_logits is None
                    else class_logits.detach().clone()).requires_grad_(True)
    variables = concept_logits + [class_logits]
    optimizer = torch.optim.Adam(variables, lr=lr)
    best, stale, steps, stopped = None, 0, 0, False
    with torch.no_grad():
        class_hidden = model.class_projection(features)
    with torch.enable_grad():
        while steps < max_steps:
            concepts = [logits.softmax(-1) for logits in concept_logits]
            classes = class_logits.softmax(-1)
            objective = model.relaxed_energy(features, concepts, classes, weights, hard_global=True).mean()
            with torch.no_grad():
                class_energy = model.class_output(_gate(class_hidden, classes @ model.class_embedding)).mean()
            score = -float(class_energy)
            if best is None:
                best = score
            elif score <= best + delta:
                stale += 1
                stopped = stale >= patience
            else:
                best, stale = score, 0
            optimizer.zero_grad(set_to_none=True)
            for variable, gradient in zip(variables, torch.autograd.grad(objective, variables, allow_unused=True)):
                variable.grad = gradient
            optimizer.step()
            steps += 1
            if stopped:
                break
    return {"class_probabilities": class_logits.detach().softmax(-1),
            "concept_probabilities": [logits.detach().softmax(-1) for logits in concept_logits],
            "class_logits": class_logits.detach(), "concept_logits": [logits.detach() for logits in concept_logits],
            "steps": steps, "stopped_early": stopped}


# Can thiệp như GradientInference.inference (nhánh group/individual) của mã gốc: lấy logits concept của vòng 1,
# gán logits các nhóm được sửa thành (one-hot − 0.5)·10, đặt lại logits nhãn về 0, rồi tối ưu lại bằng Adam mới
# với trọng số (0, 0, 3), tức chỉ còn E_global. Vì E_global nhận concept làm cứng nên các nhóm không được sửa
# giữ nguyên dự đoán vòng 1, và chẩn đoán sau can thiệp do riêng E_global quyết định.
# clamp: {chỉ số nhóm: LongTensor trạng thái thật [B]}.
def official_intervention(model: CategoricalECBM, features: torch.Tensor, first_round: Dict[str, Any],
                          clamp: Dict[int, torch.Tensor], weights=(0.0, 0.0, 3.0), **kwargs) -> Dict[str, Any]:
    logits = [value.detach().clone() for value in first_round["concept_logits"]]
    for group, states in clamp.items():
        target = F.one_hot(states.to(logits[group].device).long(), model.state_counts[group]).to(logits[group].dtype)
        logits[group] = (target - 0.5) * 10.0
    return official_gradient_inference(model, features, weights, concept_logits=logits,
                                       class_logits=torch.zeros_like(first_round["class_logits"]), **kwargs)


# Exact enumeration: p(y, c | x) ∝ exp(−[w·E_class + w·Σ_g E_concept + w·E_global]) trên mọi profile rời rạc.
# Trả về p(y | x) và xác suất biên từng nhóm concept; clamp (nhóm -> trạng thái [B]) giới hạn profile khi can thiệp.
@torch.no_grad()
def exact_inference(model: CategoricalECBM, features: torch.Tensor, weights=(1.0, 1.0, 0.01),
                    clamp: Optional[Dict[int, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
    w_class, w_concept, w_global = weights
    profiles = model.profiles
    e_class = model.class_energies(features)
    e_concepts = model.concept_energies(features)
    if getattr(model, "image_conditioned_global", False):
        e_global = model.global_profile_energies(features)  # [B, P, C], AGE-ECBM: phụ thuộc ảnh qua α(x)
    else:
        e_global = model.global_class_energies(profiles)[None]  # [1, P, C], không phụ thuộc ảnh
    concept_sum = sum(energy[:, profiles[:, group]] for group, energy in enumerate(e_concepts))  # [B, P]
    log_joint = -(w_class * e_class[:, None, :] + w_concept * concept_sum[:, :, None] + w_global * e_global)
    if clamp:
        allowed = torch.ones(len(features), len(profiles), dtype=torch.bool, device=features.device)
        for group, states in clamp.items():
            allowed &= profiles[None, :, group] == states[:, None]
        log_joint = log_joint.masked_fill(~allowed[:, :, None], float("-inf"))
    log_joint = log_joint - torch.logsumexp(log_joint.flatten(1), dim=1)[:, None, None]
    class_probabilities = torch.logsumexp(log_joint, dim=1).exp()
    profile_probabilities = torch.logsumexp(log_joint, dim=2).exp()  # [B, P]
    concept_probabilities = [
        torch.zeros(len(features), count, device=features.device).index_add_(1, profiles[:, group], profile_probabilities)
        for group, count in enumerate(model.state_counts)]
    return {"class_probabilities": class_probabilities, "concept_probabilities": concept_probabilities}


# ECBM có năng lượng ảnh–concept tính từ câu mô tả trạng thái (bước 3 của chuỗi model-centric).
# Đầu vào là [đặc trưng chuẩn hóa | embedding ảnh gốc] ghép theo chiều cuối: phần đầu cho E_class như ECBM thường,
# phần sau nằm cùng không gian với chữ của encoder ảnh–văn bản (vd. DermFM-Zero).
# E_concept(x, c_g=k) = -s * cos(r + W r, t_{g,k}); W khởi tạo 0 (bắt đầu bằng phân loại zero-shot), t giữ cố định.
class TextConceptECBM(CategoricalECBM):
    def __init__(self, concept_names, concept_num_classes, text_embeddings: Sequence[torch.Tensor],
                 in_features: int, learn_text: bool = False, **kwargs):
        super().__init__(concept_names, concept_num_classes, backbone="none", in_features=in_features, **kwargs)
        # learn_text=True: embedding câu mô tả chỉ là điểm khởi tạo của vector trạng thái, được học tiếp (plan_v2).
        self.learn_text = bool(learn_text)
        if len(text_embeddings) != len(self.state_counts):
            raise ValueError("Need one text-embedding matrix per concept group")
        for group, (texts, count) in enumerate(zip(text_embeddings, self.state_counts)):
            texts = torch.as_tensor(texts, dtype=torch.float32)
            if texts.shape[0] != count:
                raise ValueError(f"Group {group}: {texts.shape[0]} descriptions for {count} states")
            if self.learn_text:
                setattr(self, f"text_{group}", nn.Parameter(F.normalize(texts, dim=-1).clone()))
            else:
                self.register_buffer(f"text_{group}", F.normalize(texts, dim=-1))
        text_dim = int(text_embeddings[0].shape[-1])
        self.in_features = int(in_features)
        self.text_delta = nn.Linear(text_dim, text_dim, bias=False)
        nn.init.zeros_(self.text_delta.weight)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def class_energies(self, features: torch.Tensor) -> torch.Tensor:
        return super().class_energies(features[:, :self.in_features])

    def concept_energies(self, features: torch.Tensor) -> List[torch.Tensor]:
        raw = features[:, self.in_features:]
        z = F.normalize(raw + self.text_delta(raw), dim=-1)
        scale = self.logit_scale.exp().clamp(max=100.0)
        texts = [getattr(self, f"text_{group}") for group in range(len(self.state_counts))]
        if self.learn_text:
            texts = [F.normalize(t, dim=-1) for t in texts]
        return [-scale * z @ t.T for t in texts]

    def relaxed_energy(self, *args, **kwargs):
        raise NotImplementedError("TextConceptECBM chỉ dùng suy luận chính xác")
