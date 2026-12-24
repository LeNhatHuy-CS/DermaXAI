"""ECBM (Xu et al., ICLR 2024): ba năng lượng và suy luận / can thiệp bằng gradient như mã gốc xmed-lab/ECBM.

Suy luận không nhận nhãn hay concept thật: tối ưu logits concept và nhãn (Adam, khởi tạo 0) để năng lượng tổng
thấp nhất (GradientInference.run_optim). Can thiệp hai vòng: gán logits nhóm được sửa, tối ưu lại với 0:0:3.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .energy import EnergyHeads, embedding_gate

INFERENCE_WEIGHTS = (1.0, 1.0, 0.01)      # cub_inference.json: λ_xy, λ_xc, λ_cy khi suy luận
INTERVENTION_WEIGHTS = (0.0, 0.0, 3.0)    # GradientInference.inference, vòng 2: chỉ còn E_global
INFERENCE_SETTINGS = {"lr": 0.1, "patience": 10, "delta": 1.0}
INFERENCE_BATCH = 64                      # suy luận theo từng batch 64 ca như mã gốc (kết quả phụ thuộc cách chia batch)
MAX_INFERENCE_STEPS = 10000               # mã gốc không giới hạn; chỉ để chặn vòng lặp vô hạn


class ECBM(EnergyHeads):
    """ECBM: E_class, E_concept (EnergyHeads) và E_global(c, y) là MLP trên embedding concept đã ghép."""

    def __init__(self, backbone, in_features, **kwargs):
        super().__init__(backbone, in_features, **kwargs)
        hidden_dim = self.class_embedding.shape[1]
        # Mã gốc: concept_proj / classifier_cy.
        self.global_projection = nn.Linear(len(self.state_counts) * hidden_dim, hidden_dim)
        self.global_output = nn.Linear(hidden_dim, 1)

    def _global_energy(self, concept_vector, class_vector):
        return self.global_output(embedding_gate(self.global_projection(concept_vector), class_vector)).squeeze(-1)

    def concept_vector(self, concepts):
        """Trạng thái rời rạc [N, 7] -> embedding đã ghép [N, 7d]."""
        return torch.cat([embedding[concepts[:, group]] for group, embedding in enumerate(self.concept_embeddings)], dim=-1)

    def global_class_energies(self, concepts):
        """E_global(c, y) cho mọi nhãn với profile concept cố định: [N, C]."""
        vector = self.concept_vector(concepts)
        return self._global_energy(vector[:, None, :], self.class_embedding[None])

    def relaxed_energy(self, features, concept_probabilities, class_probabilities, weights):
        """Năng lượng nới lỏng của suy luận gradient (Algorithm 1): concept / nhãn là xác suất nhân với embedding.
        Như mã gốc, concept được làm cứng (argmax) trước E_global, nên E_global không có gradient về concept."""
        class_vector = class_probabilities @ self.class_embedding
        class_hidden = self.dropout(self.class_projection(features))
        concept_hidden = self.dropout(self.concept_projection(features))
        mixed = [probability @ embedding for probability, embedding in zip(concept_probabilities, self.concept_embeddings)]
        e_class = self.class_output(embedding_gate(class_hidden, class_vector)).squeeze(-1)
        e_concept = sum(output(embedding_gate(concept_hidden, vector)).squeeze(-1)
                        for output, vector in zip(self.concept_outputs, mixed))
        global_vector = self.concept_vector(torch.stack([p.argmax(-1) for p in concept_probabilities], dim=-1))
        e_global = self._global_energy(global_vector, class_vector)
        w_class, w_concept, w_global = weights
        return w_class * e_class + w_concept * e_concept + w_global * e_global


def official_gradient_inference(model, features, weights=INFERENCE_WEIGHTS, lr=0.1, patience=10, delta=1.0,
                                max_steps=MAX_INFERENCE_STEPS, concept_logits=None, class_logits=None):
    """GradientInference.run_optim của mã gốc.

    Adam trên logits concept / nhãn (khởi tạo 0 hoặc giá trị truyền vào), mục tiêu là trung bình theo batch của
    λ_xy·E_class + λ_xc·ΣE_concept + λ_cy·E_global. Dừng khi trung bình E_class của cả batch không giảm quá delta trong
    patience bước liên tiếp; đọc kết quả ở bước cuối. Không nhận nhãn hay concept thật."""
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
            objective = model.relaxed_energy(features, concepts, classes, weights).mean()
            with torch.no_grad():
                class_energy = model.class_output(embedding_gate(class_hidden, classes @ model.class_embedding)).mean()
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


def official_intervention(model, features, first, clamp, weights=INTERVENTION_WEIGHTS, **kwargs):
    """GradientInference.inference (nhánh group) của mã gốc: lấy logits concept của vòng 1, gán logits các nhóm được
    sửa thành (one-hot − 0.5)·10, đặt lại logits nhãn về 0, tối ưu lại với trọng số 0:0:3.
    clamp: {nhóm: trạng thái thật [B]}."""
    logits = [value.detach().clone() for value in first["concept_logits"]]
    for group, states in clamp.items():
        target = F.one_hot(states.to(logits[group].device).long(), model.state_counts[group]).to(logits[group].dtype)
        logits[group] = (target - 0.5) * 10.0
    return official_gradient_inference(model, features, weights, concept_logits=logits,
                                       class_logits=torch.zeros_like(first["class_logits"]), **kwargs)


def first_round(model, features, max_steps=MAX_INFERENCE_STEPS):
    """Vòng 1 (chưa can thiệp) theo từng batch 64 ca, đúng thứ tự validation như mã gốc."""
    return [official_gradient_inference(model, features[start:start + INFERENCE_BATCH], INFERENCE_WEIGHTS,
                                        max_steps=max_steps, **INFERENCE_SETTINGS)
            for start in range(0, len(features), INFERENCE_BATCH)]


def intervened(model, features, rounds, concepts_true, groups, max_steps=MAX_INFERENCE_STEPS):
    """Vòng 2 cho một tập nhóm được sửa, theo cùng cách chia batch với vòng 1."""
    outputs = []
    for index, start in enumerate(range(0, len(features), INFERENCE_BATCH)):
        clamp = {group: concepts_true[start:start + INFERENCE_BATCH, group] for group in groups}
        outputs.append(official_intervention(model, features[start:start + INFERENCE_BATCH], rounds[index], clamp,
                                             INTERVENTION_WEIGHTS, max_steps=max_steps, **INFERENCE_SETTINGS))
    return outputs


def merge(outputs):
    """Ghép kết quả các batch: xác suất nhãn [N, C] (float64, cắt về [0, 1]), xác suất concept từng nhóm, số bước."""
    class_probabilities = torch.cat([o["class_probabilities"] for o in outputs]).double().numpy()
    return {"class_probabilities": np.clip(class_probabilities, 0.0, 1.0),
            "concept_probabilities": [torch.cat([o["concept_probabilities"][g] for o in outputs]).numpy()
                                      for g in range(len(outputs[0]["concept_probabilities"]))],
            "steps": [o["steps"] for o in outputs], "stopped_early": [o["stopped_early"] for o in outputs]}


def step_summary(merged):
    """Thống kê số bước tối ưu của suy luận."""
    steps = merged["steps"]
    return {"min": int(min(steps)), "max": int(max(steps)), "mean": float(np.mean(steps)),
            "all_stopped_by_rule": bool(all(merged["stopped_early"]))}
