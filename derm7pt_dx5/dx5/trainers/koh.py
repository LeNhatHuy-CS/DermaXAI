"""Vòng train theo train.py của Koh et al. (yewsiang/ConceptBottleneck): dùng cho Black-box và Joint CBM.

Epoch đếm từ 0. Mỗi epoch: train một lượt, chấm validation, lưu checkpoint nếu chỉ số chọn tăng (best_f1: Macro F1;
author: accuracy như mã gốc). Sau epoch cuối nạp lại checkpoint tốt nhất và chấm validation đầy đủ.
"""
import time

import torch

from ..runtime import get_device, save_checkpoint, save_result, set_seed, sha256
from .base import BaseTrainer


class KohTrainer(BaseTrainer):
    """Lớp con định nghĩa: make_optimizer, train_one_epoch, validate, end_of_epoch và (tuỳ chọn) prepare."""

    sampler = "shuffle"                 # dataset.load_data của Koh et al. (không -resampling)
    train_loss_key = "loss"             # khoá loss train để in tiến độ

    def prepare(self, train_loader):
        """Cấu hình thêm tính từ dữ liệu train trước khi tạo mô hình (CBM: trọng số mất cân bằng thuộc tính)."""
        return {}

    def make_optimizer(self, model):
        """Trả về (optimizer, scheduler hoặc None)."""
        raise NotImplementedError

    def end_of_epoch(self, epoch, optimizer, scheduler):
        """Cập nhật learning rate sau mỗi epoch."""
        raise NotImplementedError

    def train_one_epoch(self, model, loader, optimizer, device):
        raise NotImplementedError

    def validate(self, model, loader, device):
        """Chỉ số validation mỗi epoch: phải có "accuracy" và "f1_macro"."""
        raise NotImplementedError

    def run_seed(self, seed):
        cfg = self.config
        run_dir = cfg.run_dir(seed)
        results_path, checkpoint_path = run_dir / "validation.json", run_dir / "best.pth"
        if results_path.exists():
            print(f"seed {seed}: đã có {results_path}, bỏ qua")
            return
        set_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        device = get_device(cfg.device)
        train_loader, valid_loader = self.make_loaders(device)
        extra = self.prepare(train_loader)
        config = {**self.common_config(seed, device), **self.recipe(), **extra}
        model = self.build_model().to(device)
        optimizer, scheduler = self.make_optimizer(model)
        run_dir.mkdir(parents=True, exist_ok=True)
        select_by = "f1_macro" if cfg.checkpoint_rule == "best_f1" else "accuracy"
        history, best_score, best_epoch, started_run = [], -1.0, -1, time.time()
        print(f"{cfg.run_group} | seed {seed} | {device} | {run_dir}", flush=True)
        for epoch in range(cfg.epochs):                         # train.py đếm epoch từ 0
            started = time.monotonic()
            lr = optimizer.param_groups[0]["lr"]
            train_stats = self.train_one_epoch(model, train_loader, optimizer, device)
            val_stats = self.validate(model, valid_loader, device)
            improved = best_score < val_stats[select_by]
            if improved:
                best_score, best_epoch = val_stats[select_by], epoch
            history.append({"epoch": epoch, "lr": lr, "train": train_stats, "validation": val_stats,
                            "best": improved, "seconds": time.monotonic() - started})
            if improved:
                save_checkpoint(checkpoint_path, epoch=epoch, model_state_dict=model.state_dict(), config=config,
                                history=history)
            self.end_of_epoch(epoch, optimizer, scheduler)
            if (epoch + 1) % 10 == 0 or epoch in (0, cfg.epochs - 1):
                print(f"  epoch {epoch:3d}/{cfg.epochs - 1} | lr {lr:.0e} | train loss "
                      f"{train_stats[self.train_loss_key]:.4f} | val acc {val_stats['accuracy']:.3f} "
                      f"F1 {val_stats['f1_macro']:.3f} (tốt nhất {select_by} {best_score:.3f} ở epoch {best_epoch}) | "
                      f"{history[-1]['seconds']:.0f}s/epoch", flush=True)
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True)["model_state_dict"])
        if device.type == "mps":
            torch.mps.empty_cache()
        print(f"  chấm validation ở epoch tốt nhất {best_epoch}...", flush=True)
        evaluation = self.evaluate(model.to(device), valid_loader, device)
        result = {"model": cfg.run_group, "hyperparameters": config, "history": history, "best_epoch": best_epoch,
                  "selected_epoch": best_epoch,
                  "selection": {"rule": cfg.checkpoint_rule, "metric": select_by, "value_at_selected_epoch": best_score,
                                "last_epoch_validation": history[-1]["validation"]},
                  "checkpoint_path": str(checkpoint_path.resolve()), "checkpoint_sha256": sha256(checkpoint_path),
                  "test_evaluated": False, **evaluation}
        save_result(results_path, result)
        self.report_seed(seed, (time.time() - started_run) / 60, evaluation)
