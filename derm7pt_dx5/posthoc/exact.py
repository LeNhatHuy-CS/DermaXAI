"""Posterior chính xác trên mọi tổ hợp concept của Derm7pt (3·3·5·4·3·2·8 = 8 640 tổ hợp).

Mô hình năng lượng trên (y, c):
    log p(y, c | x) = −a·E_class(x, y) − b·Σ_g E_concept(x, c_g) + l·T(c, y) + const
T là bảng [M, C] của nhánh concept → nhãn:
    - ECBM chưa chuẩn hoá:  T = −E_global(c, y)
    - ECBM chuẩn hoá hàng:  T = log p_MLP(y | c) = −E_global(c, y) − logsumexp_y′(−E_global(c, y′))
    - GA-ECBM:              T = b_y + Σ_g θ_g(y, c_g)   (cộng tính; dùng để kiểm engine này khớp dạng đóng của GA)
Can thiệp: các nhóm đã xác minh cố định về trạng thái thật (chỉ giữ tổ hợp khớp), còn lại cộng biên.
"""
import itertools

import torch


def enumerate_combos(state_counts):
    """Mọi tổ hợp trạng thái [M, G] (long), thứ tự itertools.product."""
    return torch.tensor(list(itertools.product(*[range(k) for k in state_counts])), dtype=torch.long)


@torch.no_grad()
def ecbm_table(model, combos, row_normalize):
    """Bảng T [M, C] từ E_global của một mô hình ECBM (dx5.models.ecbm.ECBM), tính theo từng khúc."""
    chunks = [-model.global_class_energies(part) for part in combos.split(2048)]
    table = torch.cat(chunks).double()
    if row_normalize:
        table = table - torch.logsumexp(table, dim=1, keepdim=True)
    return table


@torch.no_grad()
def additive_table(theta, label_bias, combos):
    """Bảng T [M, C] của GA-ECBM: b_y + Σ_g θ_g(y, c_g)."""
    table = label_bias.double()[None].expand(len(combos), -1).clone()
    for group, t in enumerate(theta):
        table += t.double()[:, combos[:, group]].T
    return table


def concept_energy_sum(e_concepts, combos):
    """Σ_g E_concept(x, c_g) cho mọi tổ hợp: [N, M]."""
    total = None
    for group, energy in enumerate(e_concepts):
        term = energy.double()[:, combos[:, group]]
        total = term if total is None else total + term
    return total


def consistent_mask(combos, groups, values):
    """[N, M]: tổ hợp m khớp trạng thái thật values[n, g] ở mọi nhóm g đã xác minh."""
    keep = torch.ones(len(values), len(combos), dtype=torch.bool)
    for group in groups:
        keep &= combos[None, :, group] == values[:, group:group + 1]
    return keep


def exact_posterior(e_class, concept_sum, table, combos, weights, groups=(), values=None, state_counts=None):
    """log p(y | x, c_S) [N, C] và p(c_g | x, c_S) từng nhóm [N, K_g].

    e_class [N, C]; concept_sum [N, M] (concept_energy_sum); table [M, C]; weights (a, b, l). a có thể là tensor [N]
    (trọng số ảnh theo từng ca, ví dụ cổng w(k) của GA)."""
    a, b, l = weights
    a = torch.as_tensor(a, dtype=torch.float64)
    a = a[:, None] if a.dim() == 1 else a
    score = (-(a * e_class.double()))[:, None, :] - b * concept_sum[:, :, None] + l * table[None]   # [N, M, C]
    if groups:
        score = score.masked_fill(~consistent_mask(combos, groups, values)[:, :, None], float("-inf"))
    log_z = torch.logsumexp(score.flatten(1), dim=1)                                                # [N]
    log_p_y = torch.logsumexp(score, dim=1) - log_z[:, None]
    p_combo = (torch.logsumexp(score, dim=2) - log_z[:, None]).exp()                               # [N, M]
    marginals = []
    for group, states in enumerate(state_counts or [int(combos[:, g].max()) + 1 for g in range(combos.shape[1])]):
        p = torch.zeros(len(e_class), states, dtype=torch.float64)
        p.index_add_(1, combos[:, group], p_combo)
        marginals.append(p)
    return log_p_y, marginals


def brute_force_posterior(e_class, e_concepts, table_fn, weights, groups=(), values=None, state_counts=None):
    """Bản tham chiếu chậm (vòng lặp từng ca, từng tổ hợp) cho unit test. table_fn(c_tuple) -> tensor [C]."""
    a, b, l = weights
    out_y, out_c = [], []
    for n in range(len(e_class)):
        joint = {}
        for combo in itertools.product(*[range(k) for k in state_counts]):
            if any(combo[g] != int(values[n, g]) for g in groups):
                continue
            e = sum(float(e_concepts[g][n, s]) for g, s in enumerate(combo))
            joint[combo] = -a * e_class[n].double() - b * e + l * table_fn(combo).double()
        stacked = torch.stack(list(joint.values()))                    # [M', C]
        log_z = torch.logsumexp(stacked.flatten(), 0)
        out_y.append(torch.logsumexp(stacked, 0) - log_z)
        p_combo = (torch.logsumexp(stacked, 1) - log_z).exp()
        marg = [torch.zeros(k, dtype=torch.float64) for k in state_counts]
        for weight, combo in zip(p_combo, joint):
            for g, s in enumerate(combo):
                marg[g][s] += weight
        out_c.append(marg)
    return torch.stack(out_y), [torch.stack([m[g] for m in out_c]) for g in range(len(state_counts))]
