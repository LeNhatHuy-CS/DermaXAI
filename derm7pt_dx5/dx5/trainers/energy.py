"""Vòng train theo mã gốc xmed-lab/ECBM (LitModel + ReduceLROnPlateau): dùng cho ECBM và GA-ECBM.

Epoch đếm từ 1. Mỗi epoch: train một lượt, giảm lr theo loss train (patience 10), ghi loss validation (chỉ để theo
dõi), chấm chẩn đoán validation bằng đúng suy luận của mô hình để chọn checkpoint theo Macro F1 (best_f1), hoặc giữ
epoch cuối (author, như mã gốc).
"""
import time

import torch

from ..runtime import get_device, save_checkpoint, save_result, set_seed, sha256
from .base import BaseTrainer


class EnergyTrainer(BaseTrainer):
    """Lớp con định nghĩa: make_model, train_one_epoch, validation_loss, selection_metrics, evaluate, recipe."""

    sampler = "balanced"                     # data/cub.py của tác giả ECBM: lấy mẫu theo nghịch đảo tần suất lớp
    # Siêu tham số của mã gốc xmed-lab/ECBM (commit d38c43a, configs/cub.json)
    LEARNING_RATE, MOMENTUM, WEIGHT_DECAY = 0.01, 0.9, 4e-5
    TRAIN_WEIGHTS = (3.0, 1.0, 1.0)          # λ_xy, λ_xc, λ_cy khi train
    PERTURBATION = (0.2, 0.2)                # tỉ lệ ca, tỉ lệ nhóm concept bị xáo trộn cho E_global (cy_augment)

    def save_artifacts(self, run_dir):
        """Lưu thêm file phụ cạnh validation.json sau khi chấm (mặc định: không có)."""

    def make_optimizer(self, model):
        optimizer = torch.optim.SGD(model.parameters(), lr=self.LEARNING_RATE, momentum=self.MOMENTUM,
                                    weight_decay=self.WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.1, patience=10)
        return optimizer, scheduler

    def train_one_epoch(self, model, loader, optimizer, device):
        """Trả về dict loss trung bình, có khoá "total"."""
        raise NotImplementedError

    def validation_loss(self, model, loader, device):
        raise NotImplementedError

    def selection_metrics(self, model, loader, device):
        """Chẩn đoán validation ở epoch hiện tại (f1_macro, roc_auc, accuracy), không làm lệch RNG của lượt train."""
        raise NotImplementedError

    def epoch_extras(self, model, device):
        """Trường thêm vào lịch sử từng epoch (GA-ECBM: w(7))."""
        return {}

    def run_seed(self, seed):
        cfg = self.config
        run_dir = cfg.run_dir(seed)
        pick_best = cfg.checkpoint_rule == "best_f1"
        results_path = run_dir / "validation.json"
        checkpoint_path = run_dir / ("best.pth" if pick_best else "last.pth")
        if results_path.exists():
            print(f"seed {seed}: đã có {results_path}, bỏ qua")
            return
        set_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        device = get_device(cfg.device)
        train_loader, valid_loader = self.make_loaders(device)
        config = {**self.common_config(seed, device), **self.recipe()}
        model = self.build_model().to(device)
        optimizer, scheduler = self.make_optimizer(model)
        run_dir.mkdir(parents=True, exist_ok=True)
        history, best_f1, best_epoch, started_run = [], -1.0, -1, time.time()
        print(f"{cfg.run_group} | seed {seed} | {device} | {run_dir}", flush=True)
        for epoch in range(1, cfg.epochs + 1):
            started = time.monotonic()
            lr = optimizer.param_groups[0]["lr"]
            losses = self.train_one_epoch(model, train_loader, optimizer, device)
            scheduler.step(losses["total"])                     # giảm lr theo loss train, như mã gốc
            val_loss = self.validation_loss(model, valid_loader, device)
            val_stats = self.selection_metrics(model, valid_loader, device)
            improved = best_f1 < val_stats["f1_macro"]
            if improved:
                best_f1, best_epoch = val_stats["f1_macro"], epoch
            history.append({"epoch": epoch, "lr": lr, "train_loss": losses, "validation_loss": val_loss,
                            "validation": val_stats, "best": improved, **self.epoch_extras(model, device),
                            "seconds": time.monotonic() - started})
            if improved or not pick_best:
                save_checkpoint(checkpoint_path, epoch=epoch, model_state_dict=model.state_dict(), config=config,
                                history=history)
            if epoch % 10 == 0 or epoch in (1, cfg.epochs):
                print(f"  epoch {epoch:3d}/{cfg.epochs} | lr {lr:.0e} | train loss {losses['total']:.4f} | "
                      f"val loss {val_loss:.4f} | val F1 {val_stats['f1_macro']:.3f} (tốt nhất {best_f1:.3f} ở epoch "
                      f"{best_epoch}) | {history[-1]['seconds']:.0f}s/epoch", flush=True)
        selected_epoch = best_epoch if pick_best else cfg.epochs
        if pick_best:
            model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True)["model_state_dict"])
        if device.type == "mps":
            torch.mps.empty_cache()
        print(f"  chấm validation ở epoch {selected_epoch} và 128 tập con concept...", flush=True)
        evaluation = self.evaluate(model.to(device), valid_loader, device)
        result = {"model": cfg.run_group, "hyperparameters": config, "history": history, "selected_epoch": selected_epoch,
                  "selection": {"rule": cfg.checkpoint_rule, "metric": "f1_macro" if pick_best else "last epoch",
                                "value_at_selected_epoch": history[selected_epoch - 1]["validation"]["f1_macro"],
                                "last_epoch_validation": history[-1]["validation"]},
                  "checkpoint_path": str(checkpoint_path.resolve()), "checkpoint_sha256": sha256(checkpoint_path),
                  "test_evaluated": False, **evaluation}
        save_result(results_path, result)
        self.save_artifacts(run_dir)
        self.report_seed(seed, (time.time() - started_run) / 60, evaluation)
