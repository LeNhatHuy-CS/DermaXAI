"""Tiện ích lúc chạy: chọn thiết bị, số worker, seed, giữ nguyên RNG, sha256, lưu checkpoint và kết quả."""
import hashlib
import json
import random
from contextlib import contextmanager

import numpy as np
import torch


def get_device(spec="auto"):
    """Thiết bị tính toán. auto: CUDA nếu có, không có thì MPS (GPU Apple), không có nữa thì CPU.
    Có thể chỉ định thẳng: cuda, cuda:1, mps, cpu."""
    if spec != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def default_num_workers(spec, num_workers=None):
    """Số tiến trình đọc ảnh: mặc định 4 khi dùng CUDA, 0 với MPS / CPU (macOS dùng spawn, worker khởi động chậm)."""
    if num_workers is not None:
        return num_workers
    uses_cuda = spec.startswith("cuda") or (spec == "auto" and torch.cuda.is_available())
    return 4 if uses_cuda else 0


def set_seed(seed):
    """Đặt seed cho random, numpy và torch (CPU, mọi GPU CUDA, MPS)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


@contextmanager
def preserved_rng():
    """Chạy một khối code rồi trả RNG về trạng thái cũ.

    Lượt chấm validation thêm ở mỗi epoch (để chọn checkpoint) không được ăn vào dãy số ngẫu nhiên của lượt train:
    mỗi lần lặp DataLoader rút một base seed từ RNG chung."""
    states = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
              torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    try:
        yield
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])
        if states[3] is not None:
            torch.cuda.set_rng_state_all(states[3])


def sha256(path):
    """sha256 của một file, đọc từng khúc 1 MB."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_checkpoint(path, **payload):
    """Ghi checkpoint qua file tạm rồi đổi tên: tiến trình bị ngắt giữa chừng không để lại file hỏng."""
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def save_result(path, result):
    """Ghi kết quả JSON (UTF-8, thụt lề 2) qua file tạm rồi đổi tên."""
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)
    print("Đã lưu", path, flush=True)
