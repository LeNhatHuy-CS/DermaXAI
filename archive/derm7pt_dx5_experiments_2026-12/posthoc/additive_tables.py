#!/usr/bin/env python
"""Hậu kiểm bảng cộng của Additive ECBM (bản máy, chạy được với CUDA / MPS / CPU vì chỉ tính trên năng lượng đã lưu).

Gộp hai lượt đã chạy trên Kaggle:
  - PLAN_nogate_ebm.md (thay đổi B): thay bảng θ, b_y của mô hình bằng bảng học bởi Explainable Boosting Machine.
  - PLAN_acc_style_baseline.md: baseline kiểu ACC-ECBM, bỏ nhánh ảnh (w = 0), chẩn đoán chỉ từ concept.

Cách dùng (sau khi train.py --model ga_ecbm --no-gate đã lưu energies_val.pt cạnh validation.json):

    python derm7pt_dx5/posthoc/additive_tables.py \
        --run-group derm7pt_dx5/runs/derm7pt_dx5/ga_ecbm_nogate_efficientnet_b3_isic_512_bestf1_paper \
        --seeds 42,123,2026,7,99

Cần: pip install interpret-core==0.7.8 scipy. Chỉ dùng tập train (để học bảng EBM) và tập validation; không đọc test.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

# cho phép "import dx5" khi chạy script từ bất kỳ thư mục nào (dx5 nằm ở derm7pt_dx5/)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from dx5.cli import REPO  # noqa: E402  (gốc repo, để lấy đường dẫn Derm7pt mặc định)
from dx5.data import Derm7ptData  # noqa: E402
from dx5.metrics import concept_metrics, multiclass_metrics, score_interventions  # noqa: E402
from dx5.models.ga_ecbm import GAECBM  # noqa: E402
from dx5.schema import CONCEPT_NAMES, CONCEPT_STATES, NUM_CLASSES  # noqa: E402

EBM_VERSION = "0.7.8"   # phiên bản interpret-core đã dùng trên Kaggle; khác phiên bản có thể ra bảng hơi khác


class Tables(torch.nn.Module):
    # Vỏ tối thiểu để gọi GAECBM.posterior_from_energies mà không cần dựng backbone:
    # hàm đó chỉ đọc self.theta (7 bảng [C, K_g]) và self.label_bias ([C]).
    def __init__(self, theta, bias):
        super().__init__()
        self.theta = [torch.as_tensor(t, dtype=torch.float32) for t in theta]
        self.label_bias = torch.as_tensor(bias, dtype=torch.float32)


def fit_ebm_tables(train_table, seed):
    """Học bảng cộng f_g(y, s) và hệ số chặn b_y bằng Explainable Boosting Machine trên (concept thật, chẩn đoán) của train."""
    import pandas as pd
    from interpret.glassbox import ExplainableBoostingClassifier

    # 7 tiêu chí dạng chuỗi (biến phân loại), đúng thứ tự CONCEPT_NAMES
    frame = pd.DataFrame({name: train_table[name].astype(str).to_numpy() for name in CONCEPT_NAMES})
    labels = train_table["label"].to_numpy()
    # trọng số mẫu = nghịch đảo tần suất lớp, giống sampler khi train mạng (lớp hiếm BCC, SK không bị lấn át)
    weights = 1.0 / np.bincount(labels, minlength=NUM_CLASSES)[labels]
    # interactions=0: chỉ hàm đơn của từng tiêu chí, để bảng có đúng dạng θ_g(y, s) của Additive ECBM
    ebm = ExplainableBoostingClassifier(interactions=0, feature_types=["nominal"] * len(CONCEPT_NAMES),
                                        random_state=seed)
    ebm.fit(frame, labels, sample_weight=weights)
    assert list(ebm.classes_) == list(range(NUM_CLASSES)), ebm.classes_

    # Đọc bảng bằng cách "dò": giữ mọi tiêu chí ở trạng thái 0, đổi lần lượt từng trạng thái của tiêu chí g,
    # rồi lấy phần đóng góp của riêng tiêu chí g (eval_terms trả về [số dòng, số tiêu chí, số lớp]).
    reference = {name: str(CONCEPT_STATES[name][0]) for name in CONCEPT_NAMES}
    tables = []
    for g, name in enumerate(CONCEPT_NAMES):
        probe = pd.DataFrame([{**reference, name: str(s)} for s in CONCEPT_STATES[name]])[CONCEPT_NAMES]
        tables.append(torch.tensor(ebm.eval_terms(probe)[:, g, :].T, dtype=torch.float32))   # [C, K_g]
    bias = torch.tensor(np.asarray(ebm.intercept_), dtype=torch.float32)

    # Kiểm: cộng bảng đã đọc phải ra đúng logit của EBM trên toàn bộ tập train
    states = np.stack([train_table[n].map(CONCEPT_STATES[n].index).to_numpy() for n in CONCEPT_NAMES], 1)
    rebuilt = bias[None].numpy() + sum(tables[g].numpy()[:, states[:, g]].T for g in range(len(CONCEPT_NAMES)))
    gap = float(np.abs(rebuilt - ebm.decision_function(frame)).max())
    assert gap < 1e-4, f"bảng dựng lại lệch logit EBM: {gap}"
    return tables, bias, gap


def score(saved, heads, image_weight, train_observed_states):
    """Chấm chẩn đoán, concept và can thiệp bằng posterior chính xác với bảng `heads` và trọng số nhánh ảnh cho trước.

    image_weight = 1: mô hình đầy đủ (ảnh + bảng). image_weight = 0: bỏ −E_class, chỉ còn concept (kiểu ACC-ECBM).
    """
    e_class, e_concepts = saved["e_class"], saved["e_concepts"]
    labels, values = saved["labels"].numpy(), saved["values"]
    weight = torch.full((len(labels),), float(image_weight))   # cùng một w cho mọi ca và mọi k
    # gọi hàm posterior của lớp mô hình như hàm thường, truyền vỏ Tables thay cho self
    posterior = lambda *args: GAECBM.posterior_from_energies(heads, *args)

    # k = 0: chưa xác minh nhóm nào
    log_p_y, p_concepts = posterior(e_class, e_concepts, None, None, weight)
    probabilities = log_p_y.exp().double().numpy()
    concept_pred = np.stack([p.argmax(1).numpy() for p in p_concepts], 1)   # concept đọc từ posterior p(c_g | x)

    def intervene(subset):
        # các nhóm trong subset cố định về trạng thái thật; nhóm còn lại lấy tổng theo xác suất (posterior chính xác)
        mask = torch.zeros(len(labels), len(CONCEPT_NAMES), dtype=torch.bool)
        mask[:, list(subset)] = True
        return posterior(e_class, e_concepts, mask, values, weight)[0].exp().double().numpy()

    # chấm trên mọi tập con của 7 nhóm, gộp theo số nhóm k = 0..7
    curve = score_interventions(labels, probabilities, intervene,
                                f"image branch x {image_weight:g}, exact posterior, all subsets")
    accs = [row["accuracy"] for row in curve["curve"]]
    # int AUC: diện tích dưới đường accuracy theo k/7 (hình thang), giống notebook Kaggle
    int_auc = float(sum(a + b for a, b in zip(accs[:-1], accs[1:])) / (2 * (len(accs) - 1)))
    m = multiclass_metrics(labels, probabilities)
    c = concept_metrics(values.numpy(), concept_pred, train_observed_states)
    return {"accuracy": m["accuracy"], "f1_macro": m["f1_macro"], "roc_auc": m["roc_auc"],
            "concept_accuracy": c["overall_concept_accuracy"], "concept_f1": c["overall_f1_macro_all_defined"],
            "int_auc": int_auc, "harm_k1_3": curve["harm_k1_3"], "accuracy_k7": curve["accuracy_k7"]}


def centred(tables):
    # trừ trung bình theo lớp ở mỗi trạng thái: phần hằng theo y không đổi posterior, bỏ đi trước khi so hai bảng
    return np.concatenate([(torch.as_tensor(t) - torch.as_tensor(t).mean(0, keepdim=True)).flatten().numpy()
                           for t in tables])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-group", required=True, help="thư mục nhóm kết quả chứa seed*/energies_val.pt")
    parser.add_argument("--seeds", default="42,123,2026,7,99")
    parser.add_argument("--data-root", default=str(REPO / "Derm7pt"), help="thư mục chứa Derm7pt release_v0")
    parser.add_argument("--output", default=None, help="mặc định <run-group>/additive_tables.json")
    args = parser.parse_args()
    from scipy.stats import spearmanr

    seeds = [int(s) for s in args.seeds.split(",")]
    data = Derm7ptData(args.data_root)            # đọc meta.csv + file chia tập, có kiểm sha256; không đọc test
    group = Path(args.run_group)
    keys = ["accuracy", "f1_macro", "roc_auc", "concept_accuracy", "concept_f1", "int_auc", "harm_k1_3", "accuracy_k7"]
    rows = ("theta_w1", "ebm_w1", "theta_w0", "ebm_w0")
    results = {}
    with torch.no_grad():
        for seed in seeds:
            run = next(group.glob(f"seed{seed}_e*"))                       # ví dụ seed42_e100_acc8
            saved = torch.load(run / "energies_val.pt", map_location="cpu", weights_only=False)
            stored = json.loads((run / "validation.json").read_text())
            own = Tables(saved["theta"], saved["label_bias"])                  # bảng của chính mô hình
            tables, bias, gap = fit_ebm_tables(data.train_table, seed)
            ebm = Tables(tables, bias)                                         # bảng học bởi EBM
            obs = data.train_observed_states
            row = {"theta_w1": score(saved, own, 1.0, obs), "ebm_w1": score(saved, ebm, 1.0, obs),
                   "theta_w0": score(saved, own, 0.0, obs), "ebm_w0": score(saved, ebm, 0.0, obs)}
            # kiểm khớp: bảng θ với w = 1 phải cho đúng số mô hình đã lưu lúc train
            for key, value in (("accuracy", stored["validation_metrics"]["accuracy"]),
                               ("f1_macro", stored["validation_metrics"]["f1_macro"])):
                assert abs(row["theta_w1"][key] - value) < 2e-3, (seed, key, row["theta_w1"][key], value)
            rho = float(spearmanr(centred(saved["theta"]), centred(tables)).correlation)
            results[seed] = {**row, "spearman_theta_vs_ebm": rho, "rebuild_gap": gap}
            print(f"seed {seed}: kiểm khớp qua | Spearman(θ, EBM) = {rho:.3f}", flush=True)

    # in bảng trung bình ± độ lệch chuẩn qua các seed
    print(f"\n{'':10s}" + "".join(f"{k:>18s}" for k in keys))
    summary = {}
    for name in rows:
        summary[name] = {k: (float(np.mean([results[s][name][k] for s in seeds])),
                             float(np.std([results[s][name][k] for s in seeds], ddof=1)) if len(seeds) > 1 else 0.0)
                         for k in keys}
        print(f"{name:10s}" + "".join(f"{summary[name][k][0]:11.4f}±{summary[name][k][1]:.3f}" for k in keys))
    print("\ntheta_w1: Additive ECBM | ebm_w1: bảng EBM thay θ | theta_w0 / ebm_w0: bỏ nhánh ảnh (kiểu ACC-ECBM)")

    out = Path(args.output) if args.output else group / "additive_tables.json"
    out.write_text(json.dumps({"seeds": seeds, "interpret_core": EBM_VERSION, "per_seed": results,
                               "mean_sd": summary}, indent=1, default=float))
    print("Đã lưu", out)


if __name__ == "__main__":
    main()
