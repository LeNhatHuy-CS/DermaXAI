"""GA-ECBM (Gated Additive ECBM): giữ E_class và E_concept của ECBM, thay MLP của E_global bằng bảng cộng tính

    E_global(c, y) = −(b_y + Σ_g θ_g(y, c_g)),

và nhân nhánh ảnh với cổng w(k) = exp(−Σ_{i≤k} softplus(a_i)) khi đã xác minh k nhóm concept. Vì cộng tính, posterior
của nhãn và của từng nhóm concept tính chính xác ở dạng đóng, không cần tối ưu lặp như ECBM.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .energy import EnergyHeads

GATE_INIT = -1.5   # a_i khởi tạo như GA-ECBM trên Derm7pt trong paper: w(7) ≈ 0.24


class GAECBM(EnergyHeads):
    """GA-ECBM. Tham số thêm so với EnergyHeads: theta (7 bảng [C, K_g]), label_bias [C], gate_steps a_1..a_7."""

    def __init__(self, backbone, in_features, gate_init=GATE_INIT, no_gate=False, **kwargs):
        super().__init__(backbone, in_features, **kwargs)
        self.no_gate = no_gate   # True: Additive ECBM không cổng, w(k) = 1; gate_steps vẫn tạo để checkpoint cùng khoá
        hidden_dim = self.class_embedding.shape[1]
        # MLP E_global của ECBM không dùng trong GA-ECBM. Vẫn tạo rồi bỏ đi (không gán vào mô hình) để dãy số ngẫu nhiên
        # khi khởi tạo, và do đó kết quả, trùng với các run trước (lớp GA-ECBM cũ kế thừa ECBM rồi xoá MLP này).
        nn.Linear(len(self.state_counts) * hidden_dim, hidden_dim), nn.Linear(hidden_dim, 1)
        self.theta = nn.ParameterList([nn.Parameter(torch.zeros(self.num_classes, k)) for k in self.state_counts])
        self.label_bias = nn.Parameter(torch.zeros(self.num_classes))
        self.gate_steps = nn.Parameter(torch.full((len(self.state_counts),), float(gate_init)))

    def global_class_energies(self, concepts):
        """E_global(c, y) cho profile rời rạc [N, G]: [N, C]."""
        score = self.label_bias[None].expand(len(concepts), -1)
        for group, theta in enumerate(self.theta):
            score = score + theta[:, concepts[:, group]].T
        return -score

    def gate(self, verified):
        """w(k), k = số nhóm đã xác minh (tensor chỉ số). w(0) = 1 và giảm dần theo k. Không cổng: w(k) = 1 mọi k."""
        if self.no_gate:
            return torch.ones(verified.shape, device=self.gate_steps.device)
        steps = torch.cumsum(F.softplus(self.gate_steps), 0)
        w = torch.exp(-torch.cat([steps.new_zeros(1), steps]))
        return w[verified]

    def posterior_from_energies(self, e_class, e_concepts, mask=None, values=None, class_weight=None):
        """Posterior chính xác của nhãn và concept.

        log p(y | x, c_S) = −w·E_class + b_y + Σ_{g∈S} [−E_g(c*_g) + θ_g(y, c*_g)] + Σ_{g∉S} logsumexp_s [−E_g(s) + θ_g(y, s)]
        mask [B, G]: nhóm đã xác minh; values [B, G]: trạng thái thật; class_weight [B]: trọng số w của nhánh ảnh.
        Trả về log p(y | x, c_S) [B, C] và p(c_g | x, c_S) từng nhóm [B, K_g]."""
        weight = 1.0 if class_weight is None else class_weight[:, None]
        logits = -weight * e_class + self.label_bias[None]
        terms = []
        for group, energy in enumerate(e_concepts):
            t = -energy[:, None, :] + self.theta[group][None]     # [B, C, K_g]
            if mask is not None:
                states = torch.arange(t.shape[-1], device=t.device)[None]
                keep = (~mask[:, group:group + 1]) | (states == values[:, group:group + 1])
                t = t.masked_fill(~keep[:, None, :], -1e4)          # không dùng −inf để gradient không ra NaN
            terms.append(t)
            logits = logits + torch.logsumexp(t, -1)
        log_p_y = logits.log_softmax(-1)
        p_concepts = [(log_p_y.exp()[:, :, None] * t.softmax(-1)).sum(1) for t in terms]
        return log_p_y, p_concepts
