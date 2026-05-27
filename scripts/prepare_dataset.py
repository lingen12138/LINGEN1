"""
数据集准备脚本
用法：python scripts/prepare_dataset.py --kitti_root data/kitti --output data/yolo_kitti
"""

import os
import sys
import argparse

# 确保能找到项目根目录
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.convert_kitti import KITTIToYOLOConverter


def parse_args():
    parser = argparse.ArgumentParser(description="KITTI数据集转YOLO格式")
    parser.add_argument("--kitti_root", type=str, default="data/kitti",
                        help="KITTI原始数据集根目录")
    parser.add_argument("--output", type=str, default="data/yolo_kitti",
                        help="输出目录（YOLO格式）")
    parser.add_argument("--classes", nargs="+",
                        default=["Car", "Pedestrian", "Cyclist"],
                        help="要检测的类别")
    parser.add_argument("--train_ratio", type=float, default=0.8,
                        help="训练集比例")
    parser.add_argument("--use_3d_proj", action="store_true",
                        help="使用3D框投影（更精确，但需要标定文件）")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子")
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("  KITTI → YOLO 数据集转换")
    print("=" * 60)
    print(f"KITTI路径: {args.kitti_root}")
    print(f"输出路径:  {args.output}")
    print(f"类别:      {args.classes}")
    print(f"训练比例:  {args.train_ratio}")
    print(f"使用3D投影: {args.use_3d_proj}")
    print("-" * 60)

    # 检查KITTI目录
    img_dir = os.path.join(args.kitti_root, "training", "image_2")
    if not os.path.exists(img_dir):
        print(f"\n[错误] 未找到KITTI图像目录: {img_dir}")
        print("\nKITTI目录结构应为:")
        print("  data/kitti/")
        print("  ├── training/")
        print("  │   ├── image_2/    (*.png 图像)")
        print("  │   ├── label_2/    (*.txt 标签)")
        print("  │   └── calib/      (*.txt 标定)")
        print("  └── testing/")
        print("        └── image_2/")
        print("\n请从以下地址下载KITTI数据集:")
        print("  http://www.cvlibs.net/datasets/kitti/eval_object.php")
        sys.exit(1)

    converter = KITTIToYOLOConverter(
        kitti_root=args.kitti_root,
        output_root=args.output,
        classes=args.classes,
        train_ratio=args.train_ratio,
        seed=args.seed,
    )

    train_count, val_count = converter.convert(use_3d_proj=args.use_3d_proj)

    print("\n数据集类别分布统计:")
    stats = converter.get_stats()
    for cls_name, counts in stats.items():
        print(f"  {cls_name}: 训练={counts['train']}, 验证={counts['val']}")

    print(f"\n数据集YAML配置: {os.path.join(args.output, 'kitti.yaml')}")
    print("\n[完成] 数据集转换成功！")
    print(f"下一步执行训练: python scripts/train.py")


if __name__ == "__main__":
    main()
