"""Công thức Joint CBM: yewsiang/ConceptBottleneck (commit d6353f2), README "3. Joint" (Joint0.01Model).

Can thiệp như tti.py (mô hình joint): nhóm được sửa gán phân vị 95 (trạng thái đúng) / 5 (trạng thái khác) của logit
thuộc tính trên tập được chấm, rồi chạy lại đầu chẩn đoán.
"""
import numpy as np
import torch

from ..metrics import concept_metrics, concept_record, multiclass_metrics, prediction_records, score_interventions
from ..models.cbm import (ATTR_LOSS_WEIGHT, DROPOUT, GROUP_SLICES, INIT_STD, N_ATTRIBUTES, JointCBM, attribute_targets,
                          imbalance_weights, intervene_attributes, joint_loss, replacement_values)
from ..schema import NUM_CLASSES
from .koh import KohTrainer


class CBMTrainer(KohTrainer):
    name = "cbm"
    train_loss_key = "total"
    LEARNING_RATE, MOMENTUM, WEIGHT_DECAY = 1e-3, 0.9, 4e-4
    SCHEDULER_STEP, LR_DECAY = 1000, 0.1     # StepLR(step 1000): với 100 epoch lr không giảm

    def make_model(self, backbone):
        return JointCBM(backbone, self.feature_dim)

    def prepare(self, train_loader):
        # Trọng số mất cân bằng của 28 thuộc tính, tính trên train (dataset.find_class_imbalance của mã gốc).
        self.attribute_weights = imbalance_weights(train_loader.dataset.concepts)
        return {"attribute_loss_weights": {"rule": "n / n_pos − 1 on the training split, 0 without positives",
                                           "values": self.attribute_weights.tolist()}}

    def recipe(self):
        return {
            "author_code": {"repo": "https://github.com/yewsiang/ConceptBottleneck",
                            "commit": "d6353f270702b92feb5b084a6fd065f891d583f8", "recipe": "README 3. Joint (Joint0.01Model)"},
            "variant": "Joint", "dropout": DROPOUT, "attribute_init": f"truncated normal std {INIT_STD} (±2 std)",
            "task_head": f"Linear(28, {NUM_CLASSES})", "bottleneck": "logits", "optimizer": "SGD",
            "learning_rate": self.LEARNING_RATE, "momentum": self.MOMENTUM, "weight_decay": self.WEIGHT_DECAY,
            "scheduler": f"StepLR(step_size={self.SCHEDULER_STEP}, gamma={self.LR_DECAY})",
            "attr_loss_weight": ATTR_LOSS_WEIGHT,
            "normalize_loss": f"divide by 1 + {ATTR_LOSS_WEIGHT}·{N_ATTRIBUTES}", "class_weights": False,
            "train_sampler": "shuffle", "train_drop_last": True,
            "checkpoint_selection": self.checkpoint_note("best validation task accuracy (argmax)"),
            "concept_states": N_ATTRIBUTES,
        }

    def make_optimizer(self, model):
        optimizer = torch.optim.SGD(model.parameters(), lr=self.LEARNING_RATE, momentum=self.MOMENTUM,
                                    weight_decay=self.WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=self.SCHEDULER_STEP, gamma=self.LR_DECAY)
        return optimizer, scheduler

    def end_of_epoch(self, epoch, optimizer, scheduler):
        scheduler.step()

    def train_one_epoch(self, model, loader, optimizer, device):
        """Một bước SGD cho mỗi batch 64; mọi số hạng loss là trung bình theo batch nên cộng dồn micro-batch cho đúng
        gradient batch 64 (BatchNorm tính trên micro-batch)."""
        cfg = self.config
        model.train()
        totals, seen, correct = {}, 0, 0
        weights = self.attribute_weights.to(device)
        for index, batch in enumerate(loader):
            if cfg.max_train_batches is not None and index >= cfg.max_train_batches:
                break
            images, labels = batch["image"].to(device), batch["label"].to(device)
            attributes = attribute_targets(batch["concept_indices"]).to(device)
            optimizer.zero_grad(set_to_none=True)
            size = -(-len(labels) // cfg.accumulate)
            for start in range(0, len(labels), size):
                part = slice(start, start + size)
                class_logits, attribute_logits = model(images[part])
                loss, parts = joint_loss(class_logits, attribute_logits, labels[part], attributes[part], weights)
                (loss * len(labels[part]) / len(labels)).backward()
                correct += int((class_logits.argmax(1) == labels[part]).sum())
                for name, value in {"total": float(loss.detach()), **parts}.items():
                    totals[name] = totals.get(name, 0.0) + value * len(labels[part])
            optimizer.step()
            seen += len(labels)
        return {**{name: value / seen for name, value in totals.items()}, "accuracy": correct / seen}

    @torch.no_grad()
    def validate(self, model, loader, device):
        """Lượt validation của train.py: cùng loss, chế độ eval; thêm Macro F1 / AUC chẩn đoán để chọn checkpoint."""
        model.eval()
        total, seen, correct = 0.0, 0, 0
        weights = self.attribute_weights.to(device)
        all_logits, all_labels = [], []
        for batch in loader:
            labels = batch["label"].to(device)
            class_logits, attribute_logits = model(batch["image"].to(device))
            loss, _ = joint_loss(class_logits, attribute_logits, labels,
                                 attribute_targets(batch["concept_indices"]).to(device), weights)
            total += float(loss) * len(labels)
            correct += int((class_logits.argmax(1) == labels).sum())
            seen += len(labels)
            all_logits.append(class_logits.cpu())
            all_labels.append(batch["label"])
        metrics = multiclass_metrics(torch.cat(all_labels).numpy(), torch.cat(all_logits).softmax(1).double().numpy())
        return {"loss": total / seen, "accuracy": correct / seen, "f1_macro": metrics["f1_macro"],
                "roc_auc": metrics["roc_auc"]}

    @torch.no_grad()
    def predict_attributes(self, model, loader, device):
        """Logit thuộc tính [N, 28], nhãn [N], concept thật [N, 7] (trên CPU)."""
        model.eval()
        logits, labels, concepts = [], [], []
        for batch in loader:
            logits.append(model.attribute_logits(batch["image"].to(device)).cpu())
            labels.append(batch["label"])
            concepts.append(batch["concept_indices"])
        return torch.cat(logits), torch.cat(labels), torch.cat(concepts)

    @torch.no_grad()
    def evaluate(self, model, valid_loader, device):
        # Concept đọc bằng argmax logit thuộc tính trong mỗi nhóm. Can thiệp trên mọi tập con của 7 nhóm.
        attribute_logits, labels, concepts_true = self.predict_attributes(model, valid_loader, device)
        head = model.class_fc.cpu().eval()
        stage2_inputs = model.bottleneck(attribute_logits)
        probabilities = head(stage2_inputs).softmax(1).double().numpy()
        labels_np = labels.numpy()
        attributes_true = attribute_targets(concepts_true)
        attribute_accuracy = float(((attribute_logits.sigmoid() >= 0.5).float() == attributes_true).float().mean())
        concept_pred = np.stack([attribute_logits[:, part].argmax(1).numpy() for part in GROUP_SLICES], 1)
        concepts_np = concepts_true.numpy()
        concepts = concept_metrics(concepts_np, concept_pred, self.data.train_observed_states)
        concepts["binary_attribute_accuracy"] = attribute_accuracy
        low, high = replacement_values(attribute_logits)
        intervention = score_interventions(
            labels_np, probabilities,
            lambda subset: head(intervene_attributes(stage2_inputs, attributes_true, subset, low, high))
            .softmax(1).double().numpy(),
            "tti.py joint model: intervened groups set to the 95th (true state) / 5th (other states) percentile of the "
            "attribute logits on the validation split; task head rerun; all subsets of each size averaged")
        intervention.update({"replacement_low": low.tolist(), "replacement_high": high.tolist()})
        group_probabilities = [attribute_logits[:, part].sigmoid().numpy() for part in GROUP_SLICES]
        return {
            "validation_metrics": multiclass_metrics(labels_np, probabilities),
            "validation_concept_metrics": concepts,
            "concept_readout": "argmax of the attribute logits inside each group; per-state values are sigmoids",
            "intervention": intervention,
            "validation_predictions": prediction_records(self.data.valid_table, probabilities,
                                                         concept_record(concepts_np, concept_pred, group_probabilities)),
        }
