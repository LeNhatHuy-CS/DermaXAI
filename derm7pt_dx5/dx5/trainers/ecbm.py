"""Công thức ECBM: mã gốc xmed-lab/ECBM (commit d38c43a, configs/cub.json và cub_inference.json).

Loss 3:1:1 trên concept đã xáo trộn; chẩn đoán, concept và can thiệp bằng suy luận gradient chính thức (chạy trên
CPU, vì chỉ dùng các đầu năng lượng nhỏ trên đặc trưng đã trích).
"""
import copy

import numpy as np
import torch
import torch.nn.functional as F

from ..metrics import concept_metrics, concept_record, multiclass_metrics, prediction_records, score_interventions
from ..models.ecbm import (ECBM, INFERENCE_BATCH, INFERENCE_SETTINGS, INFERENCE_WEIGHTS, INTERVENTION_WEIGHTS,
                           MAX_INFERENCE_STEPS, first_round, intervened, merge, step_summary)
from ..models.energy import DROPOUT, HIDDEN_DIM, perturb_concepts
from ..runtime import preserved_rng
from .energy import EnergyTrainer


def author_loss(model, images, perturbed, labels, weights):
    """LitModel.training_step của mã gốc: cy_augment sửa thẳng tensor concept của batch trước khi tính loss, nên cả
    L_xc và L_cy đều dùng concept đã xáo trộn. Không có trọng số lớp hay trọng số trạng thái."""
    features = model.extract_features(images)
    class_loss = F.cross_entropy(-model.class_energies(features), labels)
    concept_loss = sum(F.cross_entropy(-energy, perturbed[:, group])
                       for group, energy in enumerate(model.concept_energies(features)))
    global_loss = F.cross_entropy(-model.global_class_energies(perturbed), labels)
    w_class, w_concept, w_global = weights
    total = w_class * class_loss + w_concept * concept_loss + w_global * global_loss
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite ECBM training loss")
    return total, {"class": float(class_loss.detach()), "concept": float(concept_loss.detach()),
                   "global": float(global_loss.detach())}


@torch.no_grad()
def extract(model, loader, device):
    """Đặc trưng backbone [N, D], nhãn [N], concept thật [N, 7] của cả split (trên CPU)."""
    model.eval()
    features, labels, concepts = [], [], []
    for batch in loader:
        features.append(model.extract_features(batch["image"].to(device)).cpu())
        labels.append(batch["label"])
        concepts.append(batch["concept_indices"])
    return torch.cat(features), torch.cat(labels).numpy(), torch.cat(concepts)


class ECBMTrainer(EnergyTrainer):
    name = "ecbm"

    def make_model(self, backbone):
        return ECBM(backbone, self.feature_dim)

    def recipe(self):
        return {
            "author_code": {"repo": "https://github.com/xmed-lab/ECBM", "commit": "d38c43aeb22a44465aa5344af5a3b7bad72211ae"},
            "hidden_dim": HIDDEN_DIM, "dropout": DROPOUT, "optimizer": "SGD", "learning_rate": self.LEARNING_RATE,
            "momentum": self.MOMENTUM, "weight_decay": self.WEIGHT_DECAY, "scheduler": "ReduceLROnPlateau on train loss",
            "train_weights": self.TRAIN_WEIGHTS, "concept_perturbation": self.PERTURBATION,
            "class_or_concept_loss_weights": False,
            "concept_loss_targets": "perturbed concepts (author cy_augment modifies the batch tensor in place)",
            "validation_loss": "1:1:1 on perturbed concepts, eval mode, logged only",
            "train_sampler": "inverse class-frequency sampling with replacement", "train_drop_last": True,
            "final_checkpoint": self.checkpoint_note("last"), "concept_states": 28,
            "inference": {"optimizer": "Adam", "weights": INFERENCE_WEIGHTS, "batch_size": INFERENCE_BATCH,
                          **INFERENCE_SETTINGS, "stopping_energy": "mean E_class", "readout": "last step",
                          "max_steps_guard": MAX_INFERENCE_STEPS},
            "intervention_weights": INTERVENTION_WEIGHTS,
        }

    def train_one_epoch(self, model, loader, optimizer, device):
        """Một bước SGD cho mỗi batch 64. Xáo trộn concept rút trên cả batch 64, rồi mới chia micro-batch: gradient bằng
        gradient của batch 64, chỉ có BatchNorm tính trên từng micro-batch."""
        cfg = self.config
        model.train()
        totals, seen = {}, 0
        for index, batch in enumerate(loader):
            if cfg.max_train_batches is not None and index >= cfg.max_train_batches:
                break
            images, labels = batch["image"].to(device), batch["label"].to(device)
            perturbed = perturb_concepts(batch["concept_indices"].to(device), model.state_counts, *self.PERTURBATION)
            optimizer.zero_grad(set_to_none=True)
            size = -(-len(labels) // cfg.accumulate)
            for start in range(0, len(labels), size):
                part = slice(start, start + size)
                loss, parts = author_loss(model, images[part], perturbed[part], labels[part], self.TRAIN_WEIGHTS)
                (loss * len(labels[part]) / len(labels)).backward()
                for name, value in {"total": float(loss.detach()), **parts}.items():
                    totals[name] = totals.get(name, 0.0) + value * len(labels[part])
            optimizer.step()
            seen += len(labels)
        return {name: value / seen for name, value in totals.items()}

    @torch.no_grad()
    def validation_loss(self, model, loader, device):
        """Chỉ để theo dõi: loss 1:1:1, chế độ eval, concept xáo trộn như mã gốc."""
        model.eval()
        total, seen = 0.0, 0
        for batch in loader:
            concepts = batch["concept_indices"].to(device)
            loss, _ = author_loss(model, batch["image"].to(device),
                                  perturb_concepts(concepts, model.state_counts, *self.PERTURBATION),
                                  batch["label"].to(device), (1.0, 1.0, 1.0))
            total += float(loss) * len(batch["label"])
            seen += len(batch["label"])
        return total / seen

    def selection_metrics(self, model, loader, device):
        """Chẩn đoán validation ở epoch này bằng đúng suy luận của evaluate (vòng 1, k = 0, trên bản sao CPU)."""
        with preserved_rng():
            features, labels, _ = extract(model, loader, device)
            heads = copy.deepcopy(model).cpu().eval()
            probabilities = merge(first_round(heads, features))["class_probabilities"]
        metrics = multiclass_metrics(labels, probabilities)
        return {key: metrics[key] for key in ("f1_macro", "roc_auc", "accuracy")}

    def evaluate(self, model, valid_loader, device, max_steps=MAX_INFERENCE_STEPS):
        """Chẩn đoán và concept bằng suy luận gradient chính thức; can thiệp hai vòng cho mọi tập con của 7 nhóm."""
        features, labels, concepts_true = extract(model, valid_loader, device)
        model.cpu().eval()            # suy luận chỉ dùng các đầu năng lượng: chạy trên CPU
        rounds = first_round(model, features, max_steps)
        merged = merge(rounds)
        probabilities = merged["class_probabilities"]
        with torch.no_grad():
            e_class_only = (-model.class_energies(features)).softmax(1).double().numpy()
        concept_pred = np.stack([p.argmax(1) for p in merged["concept_probabilities"]], axis=1)
        concepts_np = concepts_true.numpy()
        steps = []

        def intervene(subset):
            result = merge(intervened(model, features, rounds, concepts_true, subset, max_steps))
            steps.extend(result["steps"])
            return result["class_probabilities"]

        intervention = score_interventions(
            labels, probabilities, intervene,
            "official two-round intervention: clamp logits (one-hot − 0.5)·10, reset label logits, re-optimise with "
            "weights 0:0:3 (E_global only); k = 0 is the unintervened first round")
        intervention["steps"] = ({"min": int(min(steps)), "max": int(max(steps)), "mean": float(np.mean(steps))}
                                 if steps else None)
        return {
            "inference": "official gradient inference (GradientInference.run_optim), batch 64 theo thứ tự validation",
            "validation_metrics": multiclass_metrics(labels, probabilities),
            "validation_metrics_e_class_only": multiclass_metrics(labels, e_class_only),
            "validation_concept_metrics": concept_metrics(concepts_np, concept_pred, self.data.train_observed_states),
            "inference_steps": step_summary(merged),
            "intervention": intervention,
            "validation_predictions": prediction_records(self.data.valid_table, probabilities,
                                                         concept_record(concepts_np, concept_pred,
                                                                        merged["concept_probabilities"])),
        }
