"""
KITTI 验证集批量 3D 预测脚本
- 输入: 训练好的 YOLO 权重 + KITTI 验证集图像/标定
- 输出: 每帧一个 KITTI 格式 label 文件（含 score），喂给 evaluate.py 算 AP_2D/BEV/3D

用法:
  python scripts/batch_predict.py \\
      --weights weights/yolov8m_best.pt \\
      --images  E:/yolo_kitti/images/val \\
      --calib   E:/yolo_kitti/calib/val \\
      --out     runs/detect/yolov8m_val/labels
"""
import os
import sys
import argparse
from pathlib import Path
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.kitti_utils import KITTICalibration, load_kitti_image
from scripts.detect_3d import Detector3D


def write_kitti_label(boxes, save_path: str):
    """写入 KITTI 标签格式。to_kitti_str 输出 16 字段，含 score。"""
    lines = []
    for b in boxes:
        # 用真实 2D 框替换 to_kitti_str() 里的 0 0 0 0 占位
        b2d = getattr(b, "bbox2d", None)
        if b2d is None:
            x1 = y1 = x2 = y2 = 0.0
        else:
            x1, y1, x2, y2 = float(b2d[0]), float(b2d[1]), float(b2d[2]), float(b2d[3])
        lines.append(
            f"{b.cls_name} 0.00 0 0.00 "
            f"{x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} "
            f"{b.h:.2f} {b.w:.2f} {b.l:.2f} "
            f"{b.x:.2f} {b.y:.2f} {b.z:.2f} "
            f"{b.ry:.2f} {b.score:.4f}"
        )
    with open(save_path, "w") as f:
        f.write("\n".join(lines))


def parse_args():
    p = argparse.ArgumentParser(description="KITTI 验证集批量 3D 预测 -> KITTI label")
    p.add_argument("--weights", type=str, required=True)
    p.add_argument("--images",  type=str, required=True, help="图像目录 (xxx.png)")
    p.add_argument("--calib",   type=str, required=True, help="标定目录 (xxx.txt)")
    p.add_argument("--out",     type=str, required=True, help="预测 label 输出目录")
    p.add_argument("--conf",    type=float, default=0.05,
                   help="评估场景下置信度阈值建议小，让 PR 曲线完整")
    p.add_argument("--iou",     type=float, default=0.45)
    p.add_argument("--imgsz",   type=int, default=640)
    p.add_argument("--device",  type=str, default="")
    p.add_argument("--limit",   type=int, default=0, help="仅处理前 N 帧（调试用，0=全部）")
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.isfile(args.weights):
        raise SystemExit(f"[错误] 权重文件不存在: {args.weights}\n"
                         f"请检查训练输出路径，或在 weights/ 下手动放置 best.pt")
    os.makedirs(args.out, exist_ok=True)

    img_files = sorted(
        f for f in os.listdir(args.images)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )
    if args.limit > 0:
        img_files = img_files[:args.limit]
    print(f"待处理图像: {len(img_files)}")

    detector = Detector3D(
        weights=args.weights, conf_thres=args.conf, iou_thres=args.iou,
        device=args.device, img_size=args.imgsz,
    )

    written = 0
    for fname in tqdm(img_files, desc="批量预测"):
        fid = os.path.splitext(fname)[0]
        img_path   = os.path.join(args.images, fname)
        calib_path = os.path.join(args.calib,  f"{fid}.txt")
        out_path   = os.path.join(args.out,    f"{fid}.txt")

        img = load_kitti_image(img_path)
        calib = (KITTICalibration.from_file(calib_path)
                 if os.path.exists(calib_path) else None)
        boxes = detector.detect_3d(img, calib)
        write_kitti_label(boxes, out_path)
        written += 1

    print(f"[完成] 共写入 {written} 个 label 到 {args.out}")


if __name__ == "__main__":
    main()
