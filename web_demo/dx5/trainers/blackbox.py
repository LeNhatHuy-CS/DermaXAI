"""Công thức Black-box: yewsiang/ConceptBottleneck (commit d6353f2), README "4b. Standard, No Bottleneck" (train_X_to_y)."""
import math

import torch
import torch.nn.functional as F

from ..metrics import multiclass_metrics, prediction_records
from ..models.blackbox import DROPOUT, INIT_STD, StandardModel
from ..schema import NUM_CLASSES
from .koh import KohTrainer


class BlackboxTrainer(KohTrainer):
    name = "blackbox"
    has_concepts = False
    # SGD lr 0.01, StepLR(step 20, gamma 0.1) theo chỉ số epoch, dừng giảm ở min lr 1e-4 (train.py: epoch 40).
    LEARNING_RATE, MOMENTUM, WEIGHT_DECAY = 0.01, 0.9, 4e-4
    SCHEDULER_STEP, LR_DECAY, MIN_LR = 20, 0.1, 1e-4
    STOP_EPOCH = int(math.log(MIN_LR / LEARNING_RATE) / math.log(LR_DECAY)) * SCHEDULER_STEP   # 40

    def make_model(self, backbone):
        return StandardModel(backbone, self.feature_dim)

    def recipe(self):
        return {
            "author_code": {"repo": "https://github.com/yewsiang/ConceptBottleneck",
                            "commit": "d6353f270702b92feb5b084a6fd065f891d583f8",
                            "recipe": "README 4b. Standard, No Bottleneck (train_X_to_y)"},
            "dropout": DROPOUT,
            "head": f"Linear({self.feature_dim}, {NUM_CLASSES}), truncated normal std {INIT_STD} (±2 std)",
            "optimizer": "SGD", "learning_rate": self.LEARNING_RATE, "momentum": self.MOMENTUM,
            "weight_decay": self.WEIGHT_DECAY,
            "scheduler": f"StepLR(step_size={self.SCHEDULER_STEP}, gamma={self.LR_DECAY}) stepped while epoch <= "
                         f"{self.STOP_EPOCH} (min lr {self.MIN_LR})",
            "class_weights": False, "train_sampler": "shuffle", "train_drop_last": True,
            "checkpoint_selection": self.checkpoint_note("best validation accuracy (argmax)"),
        }

    def make_optimizer(self, model):
        optimizer = torch.optim.SGD(model.parameters(), lr=self.LEARNING_RATE, momentum=self.MOMENTUM,
                                    weight_decay=self.WEIGHT_DECAY)
        return optimizer, None

    def learning_rate_after(self, epoch):
        """lr sau epoch (đếm từ 0): 0.01 -> 1e-3 -> 1e-4."""
        return self.LEARNING_RATE * self.LR_DECAY ** (min(epoch, self.STOP_EPOCH) // self.SCHEDULER_STEP)

    def end_of_epoch(self, epoch, optimizer, scheduler):
        if epoch <= self.STOP_EPOCH:
            for group in optimizer.param_groups:
                group["lr"] = self.learning_rate_after(epoch)

    def train_one_epoch(self, model, loader, optimizer, device):
        """Một bước SGD cho mỗi batch 64; cộng dồn gradient của các micro-batch (cross-entropy không trọng số lớp)."""
        cfg = self.config
        model.train()
        total, seen, correct = 0.0, 0, 0
        for index, batch in enumerate(loader):
            if cfg.max_train_batches is not None and index >= cfg.max_train_batches:
                break
            images, labels = batch["image"].to(device), batch["label"].to(device)
            optimizer.zero_grad(set_to_none=True)
            size = -(-len(labels) // cfg.accumulate)
            for start in range(0, len(labels), size):
                part = slice(start, start + size)
                logits = model(images[part])
                loss = F.cross_entropy(logits, labels[part])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                (loss * len(labels[part]) / len(labels)).backward()
                correct += int((logits.argmax(1) == labels[part]).sum())
                total += float(loss.detach()) * len(labels[part])
            optimizer.step()
            seen += len(labels)
        return {"loss": total / seen, "accuracy": correct / seen}

    @torch.no_grad()
    def predict(self, model, loader, device):
        """Logits [N, 5] (trên CPU) và nhãn thật [N]."""
        model.eval()
        logits, labels = [], []
        for batch in loader:
            logits.append(model(batch["image"].to(device)).cpu())
            labels.append(batch["label"])
        return torch.cat(logits), torch.cat(labels).numpy()

    def validate(self, model, loader, device):
        logits, labels = self.predict(model, loader, device)
        metrics = multiclass_metrics(labels, logits.softmax(1).double().numpy())
        return {"loss": float(F.cross_entropy(logits, torch.as_tensor(labels))),
                "accuracy": float((logits.argmax(1).numpy() == labels).mean()), "f1_macro": metrics["f1_macro"],
                "roc_auc": metrics["roc_auc"]}

    def evaluate(self, model, valid_loader, device):
        logits, labels = self.predict(model, valid_loader, device)
        probabilities = logits.softmax(1).double().numpy()
        return {"validation_metrics": multiclass_metrics(labels, probabilities),
                "validation_predictions": prediction_records(self.data.valid_table, probabilities)}
