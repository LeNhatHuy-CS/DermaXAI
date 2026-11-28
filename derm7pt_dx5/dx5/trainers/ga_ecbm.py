"""Công thức GA-ECBM: công thức ECBM của xmed-lab (loss 3:1:1, SGD, ReduceLROnPlateau, lấy mẫu cân bằng lớp) cộng ba
loss thêm trên concept sạch, trọng số 1: posterior (biên của nhãn và concept), can thiệp và đơn điệu.

Hai biến thể đã thử và KHÔNG ĐẠT vẫn giữ để chạy lại được: stop_gradient (cải tiến #1) và extra_loss_weight 0.5
(cải tiến #2). Mặc định là bản GA-ECBM gốc.
"""
import copy

import numpy as np
import torch
import torch.nn.functional as F

from ..metrics import concept_metrics, concept_record, multiclass_metrics, prediction_records, score_interventions
from ..models.energy import DROPOUT, HIDDEN_DIM, perturb_concepts
from ..models.ga_ecbm import GATE_INIT, GAECBM
from ..runtime import preserved_rng
from ..schema import CONCEPT_NAMES
from .energy import EnergyTrainer


def draw_interventions(batch, groups):
    """Các lần rút ngẫu nhiên cho loss can thiệp, rút một lần cho cả batch 64 (trên CPU), để cộng dồn gradient thấy
    đúng các lần rút như batch đầy đủ:
        mask        mỗi ca xác minh từng nhóm với xác suất r ~ U(0, 1)
        drop        d ~ Bernoulli(0.5): tắt nhánh ảnh
        mask_more   mask thêm một nhóm chưa xác minh, cho số hạng đơn điệu"""
    mask = torch.rand(batch, groups) < torch.rand(batch, 1)
    drop = torch.rand(batch) < 0.5
    extra = torch.multinomial((~mask).float() + 1e-9, 1).squeeze(1)
    mask_more = mask.clone()
    mask_more[torch.arange(batch), extra] = True
    return {"mask": mask, "drop": drop, "mask_more": mask_more}


def ga_loss(model, images, perturbed, clean, labels, draws, weights, stop_gradient=False, extra_weight=1.0):
    """Loss chính thức 3:1:1 của ECBM (L_xc và L_cy trên concept đã xáo trộn) + ba loss thêm của GA-ECBM trên concept
    sạch. Trả về (loss tổng, các thành phần, (log p(y|x), p(c|x)))."""
    features = model.extract_features(images)
    e_class, e_concepts = model.class_energies(features), model.concept_energies(features)
    loss_xy = F.cross_entropy(-e_class, labels)
    loss_xc = sum(F.cross_entropy(-energy, perturbed[:, g]) for g, energy in enumerate(e_concepts))
    loss_cy = F.cross_entropy(-model.global_class_energies(perturbed), labels)
    w_xy, w_xc, w_cy = weights
    base = w_xy * loss_xy + w_xc * loss_xc + w_cy * loss_cy

    if stop_gradient:
        # Cải tiến #1: ba loss thêm không đi ngược vào backbone và E_class (E_concept tính lại trên đặc trưng đã
        # detach, nên dropout của E_concept rút thêm một lần). Chúng chỉ cập nhật θ, b_y, cổng và đầu E_concept.
        e_class, e_concepts = e_class.detach(), model.concept_energies(features.detach())
    # (1) posterior: log-likelihood biên của nhãn và trung bình của 7 nhóm concept
    log_p_y, p_concepts = model.posterior_from_energies(e_class, e_concepts)
    joint = F.nll_loss(log_p_y, labels) + sum(F.nll_loss(torch.log(p.clamp_min(1e-8)), clean[:, g])
                                              for g, p in enumerate(p_concepts)) / len(p_concepts)
    # (2) can thiệp: posterior khi các nhóm trong mask đã xác minh, nhánh ảnh nhân w(k) (hoặc tắt hẳn khi drop)
    mask, drop, mask_more = (draws[key].to(labels.device) for key in ("mask", "drop", "mask_more"))
    zero = torch.zeros(len(labels), dtype=e_class.dtype, device=labels.device)
    w_k = torch.where(drop, zero, model.gate(mask.sum(1)))
    log_int, _ = model.posterior_from_energies(e_class, e_concepts, mask, clean, w_k)
    loss_int = F.nll_loss(log_int, labels, reduction="none")
    # (3) đơn điệu: xác minh thêm một nhóm thì loss không được tăng
    w_more = torch.where(drop, zero, model.gate(mask_more.sum(1)))
    log_more, _ = model.posterior_from_energies(e_class, e_concepts, mask_more, clean, w_more)
    mono = F.relu(F.nll_loss(log_more, labels, reduction="none") - loss_int).mean()
    # Cải tiến #2: ba loss thêm nhân extra_weight (bản gốc = 1; nhân 1.0 là phép tính chính xác, kết quả không đổi).
    total = base + extra_weight * joint + extra_weight * loss_int.mean() + extra_weight * mono
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite GA-ECBM training loss")
    parts = {"class": loss_xy, "concept": loss_xc, "global": loss_cy, "joint": joint, "int": loss_int.mean(),
             "mono": mono, "val_like": loss_xy + loss_xc + loss_cy}
    return total, {name: float(value.detach()) for name, value in parts.items()}, (log_p_y, p_concepts)


@torch.no_grad()
def energies(model, loader, device):
    """E_class [N, C], E_concept (list [N, K_g]), nhãn [N], concept thật [N, 7] của cả split (trên CPU)."""
    model.eval()
    e_class, e_concepts, labels, concepts = [], [], [], []
    for batch in loader:
        features = model.extract_features(batch["image"].to(device))
        e_class.append(model.class_energies(features).cpu())
        e_concepts.append([energy.cpu() for energy in model.concept_energies(features)])
        labels.append(batch["label"])
        concepts.append(batch["concept_indices"])
    return (torch.cat(e_class), [torch.cat(parts) for parts in zip(*e_concepts)], torch.cat(labels).numpy(),
            torch.cat(concepts))


class GAECBMTrainer(EnergyTrainer):
    name = "ga_ecbm"

    def make_model(self, backbone):
        return GAECBM(backbone, self.feature_dim)

    def loss(self, model, images, perturbed, clean, labels, draws):
        cfg = self.config
        return ga_loss(model, images, perturbed, clean, labels, draws, self.TRAIN_WEIGHTS,
                       stop_gradient=cfg.stop_gradient, extra_weight=cfg.extra_loss_weight)

    def recipe(self):
        cfg = self.config
        return {
            "author_code": {"repo": "https://github.com/xmed-lab/ECBM", "commit": "d38c43aeb22a44465aa5344af5a3b7bad72211ae"},
            "ga_code": {"repo": "https://github.com/LeNhatHuy-CS/GA-ECBM", "modules": "cub/ga_ecbm.py, cub/ga_litmodel.py"},
            "hidden_dim": HIDDEN_DIM, "dropout": DROPOUT,
            "optimizer": "SGD (all parameters, gate at the common learning rate)",
            "learning_rate": self.LEARNING_RATE, "momentum": self.MOMENTUM, "weight_decay": self.WEIGHT_DECAY,
            "scheduler": "ReduceLROnPlateau on train loss", "train_weights": self.TRAIN_WEIGHTS,
            "concept_perturbation": self.PERTURBATION, "class_or_concept_loss_weights": False,
            "official_loss_targets": "perturbed concepts for L_xc and L_cy (author cy_augment modifies the batch in place)",
            "added_losses": "marginal + intervention (r ~ U(0,1) per case, image branch off for half) + monotonicity, "
                            + ("unit weights" if cfg.extra_loss_weight == 1 else f"weight {cfg.extra_loss_weight:g} each")
                            + ", clean concepts",
            "stop_gradient": ("added losses use E_class.detach() and E_concept on backbone features.detach(): they "
                              "update theta, b_y, the gate and the E_concept head only") if cfg.stop_gradient else False,
            "gate_init": GATE_INIT, "validation_loss": "L_xy + L_xc + L_cy on perturbed concepts, eval mode, logged only",
            "train_sampler": "inverse class-frequency sampling with replacement", "train_drop_last": True,
            "final_checkpoint": self.checkpoint_note("last"), "concept_states": 28,
        }

    def epoch_extras(self, model, device):
        return {"gate_w7": float(model.gate(torch.tensor([7], device=device))[0])}

    def train_one_epoch(self, model, loader, optimizer, device):
        """Một bước SGD cho mỗi batch 64; xáo trộn concept và các lần rút can thiệp làm trên cả batch, rồi mới chia
        micro-batch."""
        cfg = self.config
        model.train()
        totals, correct, seen = {}, 0, 0
        for index, batch in enumerate(loader):
            if cfg.max_train_batches is not None and index >= cfg.max_train_batches:
                break
            images, labels = batch["image"].to(device), batch["label"].to(device)
            clean = batch["concept_indices"].to(device)
            perturbed = perturb_concepts(clean, model.state_counts, *self.PERTURBATION)
            draws = draw_interventions(len(labels), len(model.state_counts))
            optimizer.zero_grad(set_to_none=True)
            size = -(-len(labels) // cfg.accumulate)
            for start in range(0, len(labels), size):
                part = slice(start, start + size)
                loss, parts, (log_p_y, _) = self.loss(model, images[part], perturbed[part], clean[part], labels[part],
                                                      {key: value[part] for key, value in draws.items()})
                (loss * len(labels[part]) / len(labels)).backward()
                correct += int((log_p_y.argmax(1) == labels[part]).sum())
                for name, value in {"total": float(loss.detach()), **parts}.items():
                    totals[name] = totals.get(name, 0.0) + value * len(labels[part])
            optimizer.step()
            seen += len(labels)
        return {**{name: value / seen for name, value in totals.items()}, "posterior_accuracy": correct / seen}

    @torch.no_grad()
    def validation_loss(self, model, loader, device):
        """Chỉ để theo dõi: L_xy + L_xc + L_cy (1:1:1) trên concept xáo trộn, chế độ eval. Vẫn rút các lần can thiệp
        như khi train để dãy số ngẫu nhiên giống các run trước."""
        model.eval()
        total, seen = 0.0, 0
        for batch in loader:
            labels, clean = batch["label"].to(device), batch["concept_indices"].to(device)
            perturbed = perturb_concepts(clean, model.state_counts, *self.PERTURBATION)
            _, parts, _ = self.loss(model, batch["image"].to(device), perturbed, clean, labels,
                                    draws=draw_interventions(len(labels), len(model.state_counts)))
            total += parts["val_like"] * len(labels)
            seen += len(labels)
        return total / seen

    @torch.no_grad()
    def selection_metrics(self, model, loader, device):
        """Chẩn đoán validation ở epoch này bằng đúng posterior của evaluate (k = 0, tính trên bản sao CPU)."""
        with preserved_rng():
            e_class, e_concepts, labels, _ = energies(model, loader, device)
            heads = copy.deepcopy(model).cpu().eval()
            log_p_y, _ = heads.posterior_from_energies(e_class, e_concepts)
        metrics = multiclass_metrics(labels, log_p_y.exp().double().numpy())
        return {key: metrics[key] for key in ("f1_macro", "roc_auc", "accuracy")}

    @torch.no_grad()
    def evaluate(self, model, valid_loader, device):
        """Posterior chính xác; can thiệp: nhóm được xác minh cố định về trạng thái thật, nhánh ảnh nhân w(k), nhóm chưa
        xác minh ước lượng lại từ posterior. Chấm mọi tập con của 7 nhóm."""
        e_class, e_concepts, labels, concepts_true = energies(model, valid_loader, device)
        model.cpu().eval()
        log_p_y, p_concepts = model.posterior_from_energies(e_class, e_concepts)
        probabilities = log_p_y.exp().double().numpy()
        concepts_np = concepts_true.numpy()
        concept_pred = np.stack([p.argmax(1).numpy() for p in p_concepts], 1)
        direct_pred = np.stack([energy.argmin(1).numpy() for energy in e_concepts], 1)
        groups = len(CONCEPT_NAMES)
        gate = model.gate(torch.arange(groups + 1))
        image = (-e_class).softmax(1).double().numpy()
        concepts_only, _ = model.posterior_from_energies(e_class, e_concepts, class_weight=torch.zeros(len(labels)))
        unverified_accuracy = {}

        def intervene(subset):
            mask = torch.zeros(len(labels), groups, dtype=torch.bool)
            mask[:, list(subset)] = True
            log_p, p_c = model.posterior_from_energies(e_class, e_concepts, mask, concepts_true,
                                                       gate[len(subset)].expand(len(labels)))
            unverified = [g for g in range(groups) if g not in subset]
            unverified_accuracy[subset] = (float(np.mean([(p_c[g].argmax(1).numpy() == concepts_np[:, g]).mean()
                                                          for g in unverified])) if unverified else None)
            return log_p.exp().double().numpy()

        def extra(subset, _):
            if not subset:
                return {"unverified_concept_accuracy": float((concept_pred == concepts_np).mean())}
            return {"unverified_concept_accuracy": unverified_accuracy[subset]}

        intervention = score_interventions(
            labels, probabilities, intervene,
            "verified groups fixed to the true state, image branch x w(k), unverified groups summed out (exact "
            "posterior); all subsets of each size averaged; k = 0 is the unintervened model", extra)
        observed = self.data.train_observed_states
        return {
            "inference": "exact closed-form posterior (additive E_global), weights (w(k), 1, 1)",
            "validation_metrics": multiclass_metrics(labels, probabilities),
            "validation_metrics_image_only": multiclass_metrics(labels, image),
            "validation_metrics_concepts_only": multiclass_metrics(labels, concepts_only.exp().double().numpy()),
            "validation_concept_metrics": concept_metrics(concepts_np, concept_pred, observed),
            "validation_concept_metrics_direct_energy": concept_metrics(concepts_np, direct_pred, observed),
            "concept_readout": "argmax of the posterior p(c_g | x); *_direct_energy: argmin of E_concept",
            "gate": {"w": gate.tolist(), "a": model.gate_steps.detach().tolist()},
            "theta": {c: model.theta[i].detach().tolist() for i, c in enumerate(CONCEPT_NAMES)},
            "label_bias": model.label_bias.detach().tolist(),
            "intervention": intervention,
            "validation_predictions": prediction_records(self.data.valid_table, probabilities,
                                                         concept_record(concepts_np, concept_pred,
                                                                        [p.numpy() for p in p_concepts])),
        }
