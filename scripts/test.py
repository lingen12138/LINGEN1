"""
测试脚本：在验证集上评估训练好的模型
用法：python scripts/test.py [--weights weights/best.pt] [--quick]
"""

import os
import sys
import argparse
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def run_ultralytics_val(weights: str, data: str, imgsz: int, device: str):
    """使用 ultralytics 官方 val 快速得到 2D mAP"""
    from ultralytics import YOLO
    print("\n[步骤 1/2] Ultralytics 验证 (2D mAP)...")
    model = YOLO(weights)
    results = model.val(
        data=os.path.abspath(data),
        imgsz=imgsz,
        device=device,
        verbose=True,
    )
    return results


def save_kitti_predictions(weights: str, val_img_dir: str, calib_dir: str,
                            save_dir: str, imgsz: int, device: str,
                            conf: float = 0.25, max_frames: int = None) -> str:
    """对验证集运行 3D 检测，将结果保存为 KITTI label 格式供 evaluate.py 使用"""
    from scripts.detect_3d import Detector3D
    from utils.kitti_utils import KITTICalibration

    os.makedirs(save_dir, exist_ok=True)

    detector = Detector3D(
        weights=weights, conf_thres=conf,
        iou_thres=0.45, device=device, img_size=imgsz
    )

    img_files = sorted(Path(val_img_dir).glob("*.png"))
    if max_frames:
        img_files = img_files[:max_frames]

    print(f"\n[步骤 2/2] 对 {len(img_files)} 张验证图推理并保存预测...")

    fake_P2 = np.array([
        [721.5, 0, 609.6, 0],
        [0, 721.5, 172.9, 0],
        [0, 0, 1, 0],
    ], dtype=float)

    for img_path in tqdm(img_files, desc="推理"):
        fid = img_path.stem
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        calib = None
        if calib_dir:
            cp = os.path.join(calib_dir, f"{fid}.txt")
            if os.path.exists(cp):
                try:
                    calib = KITTICalibration.from_file(cp)
                except Exception:
                    pass

        boxes = detector.detect_3d(img, calib)

        h_img, w_img = img.shape[:2]
        pred_path = os.path.join(save_dir, f"{fid}.txt")

        with open(pred_path, "w") as f:
            for box in boxes:
                # 优先使用检测时保存的原始 2D 框，避免 3D→2D 反投影误差
                if box.bbox2d is not None:
                    x1, y1, x2, y2 = box.bbox2d.tolist()
                else:
                    x1, y1, x2, y2 = 0.0, 0.0, 1.0, 1.0

                f.write(
                    f"{box.cls_name} 0.00 0 0.00 "
                    f"{x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} "
                    f"{box.h:.2f} {box.w:.2f} {box.l:.2f} "
                    f"{box.x:.2f} {box.y:.2f} {box.z:.2f} "
                    f"0.00 {box.score:.4f}\n"
                )

    return save_dir


def run_kitti_eval(gt_dir: str, pred_dir: str) -> float:
    """调用 evaluate.py 计算 KITTI 风格 AP"""
    from scripts.evaluate import evaluate, print_results, save_results_csv

    if not os.path.exists(gt_dir):
        print(f"[警告] GT 目录不存在，跳过 KITTI 评估: {gt_dir}")
        return 0.0

    results, frame_ids, gts, preds = evaluate(
        gt_dir, pred_dir,
        classes=["Car", "Pedestrian", "Cyclist"],
    )
    mAP = print_results(results, frame_ids, gts, preds)

    csv_path = os.path.join(os.path.dirname(pred_dir), "eval_results.csv")
    save_results_csv(results, csv_path)

    return mAP


def parse_args():
    parser = argparse.ArgumentParser(description="验证集测试与评估")
    parser.add_argument("--weights",    type=str, default="weights/best.pt",
                        help="模型权重路径")
    parser.add_argument("--data",       type=str, default="E:/yolo_kitti/kitti.yaml",
                        help="数据集 YAML")
    parser.add_argument("--val_imgs",   type=str, default="E:/yolo_kitti/images/val",
                        help="验证集图像目录")
    parser.add_argument("--calib",      type=str, default="D:/kitti_data/training/calib",
                        help="KITTI 标定文件目录")
    parser.add_argument("--gt",         type=str, default="D:/kitti_data/training/label_2",
                        help="真值标签目录")
    parser.add_argument("--pred_dir",   type=str, default="runs/eval/predictions",
                        help="预测结果保存目录")
    parser.add_argument("--imgsz",      type=int, default=416)
    parser.add_argument("--device",     type=str, default="0",
                        help="推理设备: '0' GPU / 'cpu'")
    parser.add_argument("--conf",       type=float, default=0.25)
    parser.add_argument("--quick",      action="store_true",
                        help="仅运行 ultralytics val，跳过 KITTI 格式评估")
    parser.add_argument("--max_frames", type=int, default=None,
                        help="限制推理帧数（调试用）")
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("  YOLOv5 KITTI 验证集测试")
    print("=" * 60)
    print(f"权重:    {args.weights}")
    print(f"数据:    {args.data}")
    print(f"设备:    {args.device}")
    print(f"推理尺寸: {args.imgsz}")
    print("-" * 60)

    if not os.path.exists(args.weights):
        print(f"[错误] 权重文件不存在: {args.weights}")
        sys.exit(1)

    # --- 步骤 1：ultralytics 官方 val（快速 2D mAP）---
    try:
        val_results = run_ultralytics_val(
            args.weights, args.data, args.imgsz, args.device)
        print("\n" + "=" * 60)
        print("  Ultralytics 2D 检测结果")
        print("=" * 60)
        print(f"  mAP@0.50:      {val_results.box.map50 * 100:.2f}%")
        print(f"  mAP@0.50:0.95: {val_results.box.map   * 100:.2f}%")
        print(f"  Precision:     {val_results.box.mp     * 100:.2f}%")
        print(f"  Recall:        {val_results.box.mr     * 100:.2f}%")
        print("=" * 60)
    except Exception as e:
        print(f"[警告] ultralytics val 出错: {e}")

    if args.quick:
        print("\n[--quick 模式] 跳过 KITTI 格式评估")
        return

    # --- 步骤 2：KITTI 格式评估 ---
    pred_dir = save_kitti_predictions(
        args.weights, args.val_imgs, args.calib,
        args.pred_dir, args.imgsz, args.device,
        args.conf, args.max_frames
    )

    mAP = run_kitti_eval(args.gt, pred_dir)
    print(f"\n[完成] KITTI mAP (Moderate): {mAP:.2f}%")
    print(f"预测文件保存在: {pred_dir}")


if __name__ == "__main__":
    main()
