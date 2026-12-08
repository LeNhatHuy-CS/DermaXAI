#!/usr/bin/env python
"""Chẩn đoán sửa concept sai / xác nhận concept đúng và biên lớp thật (PLAN_correct_vs_confirm.md, ghi trước khi chạy).

    python derm7pt_dx5/posthoc/correct_vs_confirm.py --models ga_ecbm_pert ga_ecbm_mlprn_pert

Dùng đặc trưng validation đã trích của run_posthoc.py (derm7pt_dx5/runs/posthoc_cache/). Chỉ validation.
- GA-ECBM concept xáo trộn: posterior dạng đóng, w = 1 (tắt cổng).
- Lượt 2 (bảng MLP của ECBM chuẩn hoá hàng, không cổng): posterior chính xác trên 8 640 tổ hợp, trọng số 1 : 1 : 1.
Can thiệp: các nhóm đã xác minh cố định về trạng thái thật (cả sửa lẫn xác nhận); hậu nghiệm từ toàn bộ bằng chứng.
"""
import argparse
import itertools
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import dx5  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402

from dx5.data import Derm7ptData  # noqa: E402
from dx5.runtime import get_device  # noqa: E402
from dx5.schema import CONCEPT_NAMES, CONCEPT_STATES, STATE_COUNTS  # noqa: E402
from exact import concept_energy_sum, ecbm_table, enumerate_combos, exact_posterior  # noqa: E402
from run_posthoc import load  # noqa: E402

CLASSES = ("BCC", "NEV", "MEL", "MISC", "SK")
GROUPS = len(STATE_COUNTS)
KS = (1, 2, 3)
CONFIRM_BINS = ((0.0, 0.6), (0.6, 0.8), (0.8, 1.0001))   # xác suất mô hình gán cho trạng thái được xác nhận (k = 1)
OUTPUT = HERE / "results" / "correct_vs_confirm.json"
TRAIN_LOG_P = None   # log P(c_g = s | y) đếm trên 413 ca train (+0.5); phân tích thêm, ghi SAU khi xem kết quả B


def train_log_prob():
    """[C, K_g] cho từng nhóm: log P(c_g = s | y) trên tập train, cộng 0.5 mỗi ô."""
    train = Derm7ptData(HERE.parents[1] / "Derm7pt", verbose=False).train_table
    y = train["label"].to_numpy()
    out = []
    for concept, states in CONCEPT_STATES.items():
        v = train[concept].map(states.index).to_numpy()
        counts = np.array([[((y == c) & (v == s)).sum() + 0.5 for s in range(len(states))] for c in range(len(CLASSES))])
        out.append(np.log(counts / counts.sum(1, keepdims=True)))
    return out


def posterior_fn(model_name, model, saved):
    """(E_class [N, C], hàm subset -> (log p(y | x, c_S) [N, C], p(c_g | x, c_S) từng nhóm)), w = 1."""
    features, values = saved["features"], saved["concepts"]
    with torch.no_grad():
        e_class = model.class_energies(features)
        e_concepts = model.concept_energies(features)
    n = len(features)
    if model_name == "ga_ecbm_mlprn_pert":
        combos = enumerate_combos(STATE_COUNTS)
        table = ecbm_table(model, combos, True)
        concept_sum = concept_energy_sum([e.double() for e in e_concepts], combos)

        def posterior(subset):
            return exact_posterior(e_class.double(), concept_sum, table, combos, (1.0, 1.0, 1.0), tuple(subset),
                                   values, STATE_COUNTS)
    else:
        def posterior(subset):
            mask = torch.zeros(n, GROUPS, dtype=torch.bool)
            mask[:, list(subset)] = True
            with torch.no_grad():
                log_p, p_c = model.posterior_from_energies(e_class, e_concepts, mask, values, torch.ones(n))
            return log_p.double(), [p.double() for p in p_c]
    return e_class.double().numpy(), posterior


def margin(log_p, labels):
    """log p(y thật) − max_{y ≠ y thật} log p(y), và lớp cạnh tranh cao nhất."""
    other = log_p.copy()
    other[np.arange(len(labels)), labels] = -np.inf
    return log_p[np.arange(len(labels)), labels] - other.max(1), other.argmax(1)


def analyse_seed(model_name, model, saved):
    labels, values = np.asarray(saved["labels"]), np.asarray(saved["concepts"])
    n = len(labels)
    e_class, posterior = posterior_fn(model_name, model, saved)
    log_p0, p_c0 = posterior(())
    log_p0 = log_p0.numpy()
    pred0 = log_p0.argmax(1)
    right0 = pred0 == labels
    concept_pred = np.stack([p.numpy().argmax(1) for p in p_c0], 1)
    concept_ok = concept_pred == values                                             # [N, G]
    p_true_state = np.stack([p.numpy()[np.arange(n), values[:, g]] for g, p in enumerate(p_c0)], 1)
    m0, rival0 = margin(log_p0, labels)
    image_part = -(e_class[np.arange(n), labels] - e_class[np.arange(n), rival0])    # phần nhánh ảnh của biên lúc k = 0
    concept_part = m0 - image_part
    out = {"n": n, "accuracy_k0": float(right0.mean()), "concept_accuracy_k0": float(concept_ok.mean()), "k": {}}

    for k in KS:
        subsets = list(itertools.combinations(range(GROUPS), k))
        after = {s: posterior(s)[0].numpy() for s in subsets}
        # Đối chứng "chỉ cập nhật khi giá trị concept đổi": tập con mà mọi nhóm đều đã đoán đúng thì không cập nhật gì.
        no_update = float(np.mean([concept_ok[:, list(s)].all(1).mean() for s in subsets]))

        # A. Sửa và xác nhận trên cùng nhóm ca (≥ k nhóm sai và ≥ k nhóm đúng); trung bình theo tập con rồi theo ca.
        n_wrong, n_right = (~concept_ok).sum(1), concept_ok.sum(1)
        eligible = np.where((n_wrong >= k) & (n_right >= k))[0]
        per_case = {"correct": [], "confirm": []}
        confirm_pairs = []
        for i in eligible:
            y = labels[i]
            for kind, want in (("correct", False), ("confirm", True)):
                rows = []
                for s in subsets:
                    if not (concept_ok[i, list(s)] == want).all():
                        continue
                    lp = after[s][i]
                    ok = lp.argmax() == y
                    rows.append((lp[y] - log_p0[i, y], float(not right0[i] and ok), float(right0[i] and not ok)))
                    if kind == "confirm" and k == 1:
                        confirm_pairs.append((p_true_state[i, s[0]], *rows[-1]))
                per_case[kind].append(np.mean(rows, 0))
        block = {"eligible_fraction": float(len(eligible) / n), "eligible_cases": int(len(eligible)),
                 "no_update_fraction_skip_rule": no_update}
        for kind, rows in per_case.items():
            arr = np.array(rows) if rows else np.zeros((0, 3))
            block[kind] = {"delta_log_p_true": float(arr[:, 0].mean()) if len(arr) else None,
                           "help": float(arr[:, 1].mean()) if len(arr) else None,
                           "harm": float(arr[:, 2].mean()) if len(arr) else None,
                           "net": float(arr[:, 1].mean() - arr[:, 2].mean()) if len(arr) else None}
        if k == 1:
            pairs = np.array(confirm_pairs)
            block["confirm_by_probability"] = {}
            for low, high in CONFIRM_BINS:
                sel = pairs[(pairs[:, 0] >= low) & (pairs[:, 0] < high)] if len(pairs) else pairs
                block["confirm_by_probability"][f"{low:.1f}-{min(high, 1):.1f}"] = {
                    "pairs": int(len(sel)),
                    "delta_log_p_true": float(sel[:, 1].mean()) if len(sel) else None,
                    "help": float(sel[:, 2].mean()) if len(sel) else None,
                    "harm": float(sel[:, 3].mean()) if len(sel) else None}

        # B. Biên lớp thật trên ca chẩn đoán sai lúc k = 0, khi sửa k nhóm sai.
        wrong_cases = np.where(~right0 & (n_wrong >= k))[0]
        case_delta, categories = [], Counter()
        split = {c: [] for c in ("flip", "up_negative", "down")}
        down_by_group, all_by_group, down_by_pair = Counter(), Counter(), Counter()
        direction = Counter()   # k = 1: dữ liệu train nghiêng về lớp thật hay lớp cạnh tranh, theo loại thay đổi biên
        for i in wrong_cases:
            deltas = []
            for s in subsets:
                if concept_ok[i, list(s)].any():
                    continue
                m1 = margin(after[s][i:i + 1], labels[i:i + 1])[0][0]
                d = m1 - m0[i]
                deltas.append(d)
                cat = "flip" if m1 > 0 else ("up_negative" if d > 0 else "down")
                categories[cat] += 1
                split[cat].append((image_part[i], concept_part[i], m0[i], m1))
                for g in s:
                    all_by_group[CONCEPT_NAMES[g]] += 1
                    if cat == "down":
                        down_by_group[CONCEPT_NAMES[g]] += 1
                if cat == "down":
                    down_by_pair[f"{CLASSES[labels[i]]}->{CLASSES[pred0[i]]}"] += 1
                if k == 1:
                    g, state = s[0], values[i, s[0]]
                    d = TRAIN_LOG_P[g][labels[i], state] - TRAIN_LOG_P[g][pred0[i], state]
                    direction[f"{'down' if cat == 'down' else 'up'}/{'toward_true' if d > 0 else 'toward_rival'}"] += 1
            case_delta.append(np.mean(deltas))
        total = sum(categories.values())
        wrong0 = np.where(~right0)[0]
        block["margin"] = {
            "misclassified_cases": int(len(wrong_cases)),
            "share_cases_margin_up": float(np.mean(np.array(case_delta) > 0)) if case_delta else None,
            "median_case_delta": float(np.median(case_delta)) if case_delta else None,
            "mean_case_delta": float(np.mean(case_delta)) if case_delta else None,
            "share_pairs": {c: categories[c] / total for c in ("flip", "up_negative", "down")} if total else None,
            "pairs": total,
            "initial_gap_by_category": {c: {"image_part": float(np.mean([r[0] for r in rows])),
                                            "concept_part": float(np.mean([r[1] for r in rows])),
                                            "margin_before": float(np.mean([r[2] for r in rows])),
                                            "margin_after": float(np.mean([r[3] for r in rows]))}
                                        for c, rows in split.items() if rows},
            "down_by_group": {g: [down_by_group[g], all_by_group[g]] for g in CONCEPT_NAMES if all_by_group[g]},
            "down_by_class_pair": dict(down_by_pair.most_common()),
        }
        if k == 1:
            block["margin"]["train_direction_k1"] = dict(direction)
        if k == 1:   # tách biên lúc k = 0 trên mọi ca sai (không phụ thuộc k)
            out["initial_gap_misclassified"] = {
                "cases": int(len(wrong0)),
                "mean_image_part": float(image_part[wrong0].mean()),
                "mean_concept_part": float(concept_part[wrong0].mean()),
                "share_image_part_negative": float((image_part[wrong0] < 0).mean()),
                "share_concept_part_negative": float((concept_part[wrong0] < 0).mean()),
                "share_image_more_negative": float((image_part[wrong0] < concept_part[wrong0]).mean())}
        out["k"][str(k)] = block
    return out


def mean_over_seeds(per_seed):
    """Trung bình 3 seed các số vô hướng (bỏ qua bảng đếm)."""
    def walk(items):
        first = items[0]
        if isinstance(first, dict):
            return {key: walk([it[key] for it in items]) for key in first
                    if key not in ("down_by_group", "down_by_class_pair", "train_direction_k1")
                    and all(key in it for it in items)}
        if isinstance(first, (int, float)) and all(isinstance(it, (int, float)) for it in items):
            return st.mean(items)
        return None
    merged = walk(list(per_seed.values()))
    for k in map(str, KS):
        groups, pairs = Counter(), Counter()
        for seed in per_seed.values():
            for g, (down, total) in seed["k"][k]["margin"]["down_by_group"].items():
                groups[g + "/down"] += down
                groups[g + "/all"] += total
            pairs.update(seed["k"][k]["margin"]["down_by_class_pair"])
        merged["k"][k]["margin"]["down_by_group_pooled"] = {
            g: f"{groups[g + '/down']}/{groups[g + '/all']}" for g in CONCEPT_NAMES if groups[g + "/all"]}
        merged["k"][k]["margin"]["down_by_class_pair_pooled"] = dict(pairs.most_common())
        if k == "1":
            direction = Counter()
            for seed in per_seed.values():
                direction.update(seed["k"][k]["margin"]["train_direction_k1"])
            merged["k"][k]["margin"]["train_direction_k1_pooled"] = dict(direction)
    return merged


def report(name, m):
    print(f"\n=== {name} (val, trung bình 3 seed) ===")
    print(f"acc k0 {m['accuracy_k0']:.4f} | concept acc k0 {m['concept_accuracy_k0']:.4f}")
    g = m["initial_gap_misclassified"]
    print(f"biên lúc k=0 trên {g['cases']:.1f} ca sai: phần ảnh {g['mean_image_part']:+.3f}, phần concept "
          f"{g['mean_concept_part']:+.3f}; ảnh âm {g['share_image_part_negative']:.0%}, concept âm "
          f"{g['share_concept_part_negative']:.0%}, ảnh âm hơn concept {g['share_image_more_negative']:.0%}")
    for k in map(str, KS):
        b = m["k"][k]
        print(f"k={k}: đủ điều kiện {b['eligible_fraction']:.1%} | không cập nhật (quy tắc bỏ qua) "
              f"{b['no_update_fraction_skip_rule']:.1%}")
        for kind in ("correct", "confirm"):
            r = b[kind]
            print(f"   {kind:8s} Δlog p(y) {r['delta_log_p_true']:+.4f} | giúp {r['help']:.2%} gây hại {r['harm']:.2%} "
                  f"lợi ròng {r['net']:+.2%}")
        if k == "1":
            for label, r in b["confirm_by_probability"].items():
                if r["pairs"]:
                    print(f"   xác nhận p∈[{label}): {r['pairs']:.1f} cặp, Δlog p(y) {r['delta_log_p_true']:+.4f}, "
                          f"giúp {r['help']:.2%}, gây hại {r['harm']:.2%}")
        mg = b["margin"]
        sp = mg["share_pairs"]
        print(f"   biên ({mg['misclassified_cases']:.1f} ca sai): ca có Δbiên>0 {mg['share_cases_margin_up']:.1%}, "
              f"trung vị Δ {mg['median_case_delta']:+.3f}, TB Δ {mg['mean_case_delta']:+.3f} | cặp: đổi đúng "
              f"{sp['flip']:.1%}, tăng vẫn âm {sp['up_negative']:.1%}, giảm {sp['down']:.1%}")
        for cat, r in mg["initial_gap_by_category"].items():
            print(f"      {cat:12s} biên trước {r['margin_before']:+.3f} (ảnh {r['image_part']:+.3f}, concept "
                  f"{r['concept_part']:+.3f}) -> sau {r['margin_after']:+.3f}")
        if k == "1":
            print(f"   biên giảm theo nhóm (gộp 3 seed): {mg['down_by_group_pooled']}")
            print(f"   biên giảm theo cặp lớp thật->đoán: {mg['down_by_class_pair_pooled']}")
            d = mg["train_direction_k1_pooled"]
            for cat in ("down", "up"):
                total = d.get(f"{cat}/toward_true", 0) + d.get(f"{cat}/toward_rival", 0)
                if total:
                    print(f"   biên {'giảm' if cat == 'down' else 'tăng'}: trạng thái thật, theo đếm train, nghiêng về lớp "
                          f"cạnh tranh ở {d.get(f'{cat}/toward_rival', 0)}/{total} cặp "
                          f"({d.get(f'{cat}/toward_rival', 0) / total:.0%})")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=["ga_ecbm_pert", "ga_ecbm_mlprn_pert"],
                        choices=["ga_ecbm_pert", "ga_ecbm_mlprn_pert"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    args = parser.parse_args(argv)
    device = get_device("cpu")
    global TRAIN_LOG_P
    TRAIN_LOG_P = train_log_prob()
    results = json.loads(OUTPUT.read_text()) if OUTPUT.exists() else {}
    trainers = {}
    for model_name in args.models:
        per_seed = {}
        for seed in args.seeds:
            model, saved, reference, _ = load(model_name, seed, device, trainers)
            assert reference["test_evaluated"] is False
            per_seed[str(seed)] = analyse_seed(model_name, model, saved)
            print(f"{model_name} seed {seed}: xong", flush=True)
        results[model_name] = {"per_seed": per_seed, "mean": mean_over_seeds(per_seed)}
        report(model_name, results[model_name]["mean"])
        OUTPUT.write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
