"""
KITTI 检测结果评估脚本（接入 BEV / 3D AP）
- 同时计算 AP_2D / AP_BEV / AP_3D
- 按 KITTI 官方协议：Car 用 IoU 0.7，Pedestrian/Cyclist 用 IoU 0.5；R40 插值
- 三难度分级 Easy / Moderate / Hard

用法:
  python scripts/evaluate.py \\
      --gt   E:/yolo_kitti/labels_kitti/val \\
      --pred runs/detect/yolov8s_val/labels
"""

import os
import sys
import argparse
import numpy as np
from collections import defaultdict
from typing import List, Dict, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.kitti_utils import (
    KITTILabel, KITTI_CLASS_NAMES, KITTIObject
)
from utils.box3d_utils import (
    compute_iou_2d, compute_iou_bev, compute_iou_3d, Box3D
)


# KITTI 官方难度
DIFFICULTY_DEFS = {
    0: {"min_height": 40, "max_trunc": 0.15, "max_occ": 0},   # Easy
    1: {"min_height": 25, "max_trunc": 0.30, "max_occ": 1},   # Moderate
    2: {"min_height": 25, "max_trunc": 0.50, "max_occ": 2},   # Hard
}
DIFFICULTY_NAMES = {0: "Easy", 1: "Moderate", 2: "Hard"}

# KITTI 官方 IoU 阈值
DEFAULT_IOU_THRES = {
    "Car":        {"2d": 0.7, "bev": 0.7, "3d": 0.7},
    "Pedestrian": {"2d": 0.5, "bev": 0.5, "3d": 0.5},
    "Cyclist":    {"2d": 0.5, "bev": 0.5, "3d": 0.5},
}


def is_valid_gt(obj: KITTIObject, difficulty: int) -> bool:
    d = DIFFICULTY_DEFS[difficulty]
    height = obj.bbox2d[3] - obj.bbox2d[1]
    return (height >= d["min_height"]
            and obj.truncated <= d["max_trunc"]
            and obj.occluded <= d["max_occ"])


def is_ignored_gt(obj: KITTIObject, cls_name: str, difficulty: int) -> bool:
    """KITTI 评估中部分 GT 既不算 TP 也不算 FP（被忽略）：
    - 类别接近但不严格匹配（如 Car vs Van、Pedestrian vs Person_sitting）
    - 难度高于当前评估难度（仍属于该类，但不计入 recall 分母）
    返回 True 表示当目标命中此 GT 不应被算作 FP。
    """
    aliases = {
        "Car":        ("Car", "Van", "Truck"),
        "Pedestrian": ("Pedestrian", "Person_sitting"),
        "Cyclist":    ("Cyclist",),
    }
    if cls_name in aliases and obj.obj_type in aliases[cls_name] and obj.obj_type != cls_name:
        return True
    if obj.obj_type == cls_name and not is_valid_gt(obj, difficulty):
        return True
    return False


def obj_to_box3d(obj: KITTIObject) -> Box3D:
    h, w, l = obj.dimensions
    x, y, z = obj.location
    b = Box3D(h=float(h), w=float(w), l=float(l),
              x=float(x), y=float(y), z=float(z),
              ry=float(obj.rotation_y),
              cls_name=obj.obj_type, score=float(obj.score))
    b.bbox2d = obj.bbox2d
    return b


def compute_pair_iou(pred: KITTIObject, gt: KITTIObject, mode: str) -> float:
    if mode == "2d":
        return compute_iou_2d(pred.bbox2d, gt.bbox2d)
    pb = obj_to_box3d(pred); gb = obj_to_box3d(gt)
    if mode == "bev":
        return compute_iou_bev(pb, gb)
    if mode == "3d":
        return compute_iou_3d(pb, gb)
    raise ValueError(f"未知 IoU 模式: {mode}")


def compute_ap_r40(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """KITTI 官方 R40 AP 插值（自 2019 起替代 R11）"""
    thresholds = np.linspace(1.0 / 40, 1.0, 40)
    ap = 0.0
    for t in thresholds:
        mask = recalls >= t
        if mask.any():
            ap += precisions[mask].max()
    return ap / len(thresholds)


def eval_class_difficulty(gts: Dict[str, KITTILabel],
                           preds: Dict[str, KITTILabel],
                           cls_name: str,
                           difficulty: int,
                           iou_thres: float,
                           mode: str) -> float:
    """评估单类、单难度、单 IoU 模式 -> AP"""
    all_scores: List[float] = []
    all_tp:     List[int]   = []
    all_fp:     List[int]   = []
    n_gt_total = 0

    for fid in gts:
        gt_label   = gts[fid]
        pred_label = preds.get(fid, KITTILabel())

        # 有效 GT（该类 + 难度过滤）
        valid_gts = [o for o in gt_label.objects
                     if o.obj_type == cls_name and is_valid_gt(o, difficulty)]
        n_gt_total += len(valid_gts)

        # 被忽略 GT（类别接近 / 难度过高）
        ignored_gts = [o for o in gt_label.objects
                       if is_ignored_gt(o, cls_name, difficulty)]

        # 预测：仅取该类，按 score 降序
        pred_objs = [o for o in pred_label.objects if o.obj_type == cls_name]
        pred_objs.sort(key=lambda o: -o.score)

        matched_valid   = set()
        matched_ignored = set()

        for pred in pred_objs:
            best_iou_v, best_idx_v = 0.0, -1
            best_iou_i, best_idx_i = 0.0, -1

            for j, gt in enumerate(valid_gts):
                if j in matched_valid:
                    continue
                iou = compute_pair_iou(pred, gt, mode)
                if iou > best_iou_v:
                    best_iou_v, best_idx_v = iou, j
            for j, gt in enumerate(ignored_gts):
                if j in matched_ignored:
                    continue
                iou = compute_pair_iou(pred, gt, mode)
                if iou > best_iou_i:
                    best_iou_i, best_idx_i = iou, j

            if best_iou_v >= iou_thres and best_idx_v >= 0:
                matched_valid.add(best_idx_v)
                all_scores.append(pred.score); all_tp.append(1); all_fp.append(0)
            elif best_iou_i >= iou_thres and best_idx_i >= 0:
                # 命中忽略 GT：不计 TP 也不计 FP
                matched_ignored.add(best_idx_i)
            else:
                all_scores.append(pred.score); all_tp.append(0); all_fp.append(1)

    if n_gt_total == 0:
        return float("nan")

    order = np.argsort(all_scores)[::-1]
    tp = np.array(all_tp, dtype=np.float64)[order]
    fp = np.array(all_fp, dtype=np.float64)[order]

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls    = tp_cum / (n_gt_total + 1e-8)
    precisions = tp_cum / (tp_cum + fp_cum + 1e-8)

    return compute_ap_r40(recalls, precisions)


RELAX_IOU_THRES = {  # KITTI 论文常用的宽松标准（IoU=0.5/0.25）
    "Car":        {"2d": 0.5, "bev": 0.5, "3d": 0.5},
    "Pedestrian": {"2d": 0.5, "bev": 0.25, "3d": 0.25},
    "Cyclist":    {"2d": 0.5, "bev": 0.25, "3d": 0.25},
}


def evaluate(gt_dir: str, pred_dir: str,
             classes: List[str] = None,
             iou_thres_override: Dict = None) -> dict:
    classes = classes or KITTI_CLASS_NAMES

    frame_ids = sorted([os.path.splitext(f)[0]
                        for f in os.listdir(pred_dir) if f.endswith(".txt")])
    print(f"评估 {len(frame_ids)} 帧（按预测集对齐 GT）")

    iou_table = iou_thres_override or DEFAULT_IOU_THRES

    gts   = {fid: KITTILabel.from_file(os.path.join(gt_dir,   f"{fid}.txt"))
             for fid in frame_ids}
    preds = {fid: KITTILabel.from_file(os.path.join(pred_dir, f"{fid}.txt"))
             for fid in frame_ids}

    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for cls in classes:
        results[cls] = {}
        iou_set = iou_table.get(cls, DEFAULT_IOU_THRES[cls])
        for diff in (0, 1, 2):
            dname = DIFFICULTY_NAMES[diff]
            results[cls][dname] = {
                "AP_2D":  eval_class_difficulty(gts, preds, cls, diff, iou_set["2d"],  "2d"),
                "AP_BEV": eval_class_difficulty(gts, preds, cls, diff, iou_set["bev"], "bev"),
                "AP_3D":  eval_class_difficulty(gts, preds, cls, diff, iou_set["3d"],  "3d"),
            }
    return results, frame_ids, gts, preds


def print_results(results: dict, frame_ids, gts, preds, header_note: str = ""):
    print("\n" + "=" * 84)
    title = "KITTI 3D 目标检测评估 (R40 插值)"
    if header_note:
        title += "  " + header_note
    print("  " + title)
    print("=" * 84)
    header = f"{'Class':<12}{'Metric':<10}{'Easy':>10}{'Moderate':>12}{'Hard':>10}"
    print(header)
    print("-" * 84)

    def fmt(v):
        return "  nan  " if np.isnan(v) else f"{v*100:7.2f}"

    moderate_3d_aps = []
    for cls, diffs in results.items():
        for metric_key, label in [("AP_2D", "AP_2D"), ("AP_BEV", "AP_BEV"), ("AP_3D", "AP_3D")]:
            e = diffs["Easy"][metric_key]; m = diffs["Moderate"][metric_key]; h = diffs["Hard"][metric_key]
            print(f"{cls:<12}{label:<10}{fmt(e):>10}{fmt(m):>12}{fmt(h):>10}")
            if metric_key == "AP_3D" and not np.isnan(m):
                moderate_3d_aps.append(m)
        print("-" * 84)

    mAP_3D = (np.mean(moderate_3d_aps) if moderate_3d_aps else float("nan"))
    print(f"{'mAP (3D Moderate, all classes)':<40} {fmt(mAP_3D):>10}")
    print("=" * 84)

    total_gt   = sum(len(gts[f].objects)   for f in gts)
    total_pred = sum(len(preds[f].objects) for f in preds)
    print(f"\n帧数: {len(frame_ids)}    GT目标: {total_gt}    预测: {total_pred}")
    return mAP_3D


def save_results_csv(results: dict, save_path: str):
    import csv
    os.makedirs(os.path.dirname(os.path.abspath(save_path)) or ".", exist_ok=True)
    rows = [["Class", "Metric", "Easy", "Moderate", "Hard"]]
    for cls, diffs in results.items():
        for metric in ("AP_2D", "AP_BEV", "AP_3D"):
            row = [cls, metric]
            for d in ("Easy", "Moderate", "Hard"):
                v = diffs[d][metric]
                row.append(f"{v*100:.2f}" if not np.isnan(v) else "nan")
            rows.append(row)
    with open(save_path, "w", newline="") as f:
        import csv as _csv
        _csv.writer(f).writerows(rows)
    print(f"结果已保存: {save_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="KITTI 3D 检测评估 (AP_2D/BEV/3D, R40)")
    parser.add_argument("--gt",   type=str, required=True, help="真值 KITTI label_2 目录")
    parser.add_argument("--pred", type=str, required=True, help="预测 KITTI label 目录（含 score）")
    parser.add_argument("--classes", nargs="+", default=["Car", "Pedestrian", "Cyclist"])
    parser.add_argument("--save", type=str, default="", help="保存 CSV 路径")
    parser.add_argument("--relax-iou", action="store_true",
                        help="同时输出宽松 IoU 阈值的评估 (Car 0.5 / Ped/Cyc 0.25)，"
                             "几何法单目 3D 检测的标准报告口径")
    return parser.parse_args()


def main():
    args = parse_args()
    if not os.path.isdir(args.gt):
        print(f"[错误] GT 目录不存在: {args.gt}"); sys.exit(1)
    if not os.path.isdir(args.pred):
        print(f"[错误] 预测目录不存在: {args.pred}"); sys.exit(1)

    print("=" * 60)
    print("  KITTI 3D 目标检测评估")
    print("=" * 60)
    print(f"GT:   {args.gt}")
    print(f"Pred: {args.pred}")
    print(f"类别: {args.classes}")

    results, frame_ids, gts, preds = evaluate(args.gt, args.pred, args.classes)
    mAP = print_results(results, frame_ids, gts, preds,
                        "[严格 IoU: Car=0.7, Ped/Cyc=0.5]")

    if args.save:
        save_results_csv(results, args.save)

    if args.relax_iou:
        results_r, _, _, _ = evaluate(args.gt, args.pred, args.classes,
                                       iou_thres_override=RELAX_IOU_THRES)
        print_results(results_r, frame_ids, gts, preds,
                      "[宽松 IoU: Car=0.5, Ped/Cyc=0.25  单目几何法常用口径]")
        if args.save:
            base, ext = os.path.splitext(args.save)
            save_results_csv(results_r, f"{base}_relax{ext}")

    val = (mAP*100) if not np.isnan(mAP) else float("nan")
    print(f"\n最终 mAP_3D (Moderate, 严格): {val:.2f}%")


if __name__ == "__main__":
    main()
