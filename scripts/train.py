"""
YOLOv5 KITTI训练脚本
用法：python scripts/train.py [选项]
"""

import os
import sys
import argparse
import subprocess
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv5 KITTI训练")
    # 默认升级到 m 规格 + 150 epoch + cos_lr（KITTI 单目检测常见配置）
    parser.add_argument("--model",      type=str, default="yolov8m",
                        help="基础模型: yolov5n/s/m/l/x / yolov8s/m/l / yolo11s/m/l")
    parser.add_argument("--data",       type=str, default="data/yolo_kitti/kitti.yaml")
    parser.add_argument("--epochs",     type=int, default=150)
    parser.add_argument("--batch",      type=int, default=16)
    parser.add_argument("--imgsz",      type=int, default=640)
    parser.add_argument("--device",     type=str, default="")
    parser.add_argument("--workers",    type=int, default=8)
    parser.add_argument("--project",    type=str, default="runs/train")
    parser.add_argument("--name",       type=str, default="kitti_exp")
    parser.add_argument("--resume",     action="store_true")
    parser.add_argument("--pretrained", action="store_true", default=True)
    parser.add_argument("--patience",   type=int, default=30,
                        help="Early stopping 轮次（缩短，配合长训练）")
    parser.add_argument("--save_period", type=int, default=10)
    # 一级方案推荐：cos_lr + 适度增强（KITTI 是前视，关闭 mosaic 末段）
    parser.add_argument("--cos_lr",      action="store_true", default=True,
                        help="启用余弦学习率衰减")
    parser.add_argument("--close_mosaic", type=int, default=15,
                        help="最后 N 个 epoch 关闭 Mosaic 增强（提升收敛末段精度）")
    parser.add_argument("--optimizer",   type=str, default="SGD",
                        help="优化器: SGD/Adam/AdamW")
    parser.add_argument("--lr0",         type=float, default=0.01)
    parser.add_argument("--lrf",         type=float, default=0.01,
                        help="最终学习率系数 (lr_final = lr0 * lrf)")
    parser.add_argument("--cache",       type=str, default="",
                        help="数据缓存: ram / disk / 空字符串(关闭)")
    return parser.parse_args()


def check_data(data_yaml: str) -> bool:
    """检查数据集是否存在"""
    if not os.path.exists(data_yaml):
        print(f"[错误] 数据集配置文件不存在: {data_yaml}")
        print("请先运行: python scripts/prepare_dataset.py")
        return False
    with open(data_yaml) as f:
        cfg = yaml.safe_load(f)
    base = cfg.get("path", "")
    train_dir = os.path.join(base, cfg.get("train", ""))
    if not os.path.exists(train_dir):
        print(f"[错误] 训练图像目录不存在: {train_dir}")
        return False
    return True


def train_with_ultralytics(args):
    """使用 ultralytics 库训练（推荐方式）"""
    print("使用 ultralytics 库训练...")
    try:
        from ultralytics import YOLO

        model_name = f"{args.model}.pt" if args.pretrained else f"{args.model}.yaml"
        model = YOLO(model_name)

        # ultralytics 8.x 新版会把相对 project 嵌套到 runs/detect/ 下，
        # 传绝对路径避免出现 runs/detect/runs/train/... 这种二级嵌套。
        results = model.train(
            data=os.path.abspath(args.data),
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device if args.device else None,
            workers=args.workers,
            project=os.path.abspath(args.project),
            name=args.name,
            patience=args.patience,
            save_period=args.save_period,
            resume=args.resume,
            pretrained=args.pretrained,
            cos_lr=args.cos_lr,
            close_mosaic=args.close_mosaic,
            optimizer=args.optimizer,
            lr0=args.lr0,
            lrf=args.lrf,
            cache=args.cache if args.cache else False,
            verbose=True,
        )

        # 找到最佳权重
        save_dir = results.save_dir
        best_pt = os.path.join(save_dir, "weights", "best.pt")
        if os.path.exists(best_pt):
            import shutil
            os.makedirs("weights", exist_ok=True)
            shutil.copy2(best_pt, "weights/best.pt")
            print(f"\n最佳权重已复制到: weights/best.pt")

        return True

    except ImportError:
        print("[警告] ultralytics 未安装，尝试使用 YOLOv5 官方方式...")
        return False


def train_with_yolov5_repo(args):
    """使用 YOLOv5 官方仓库训练（备用方式）"""
    yolov5_dir = os.path.join(ROOT, "yolov5")
    train_script = os.path.join(yolov5_dir, "train.py")

    if not os.path.exists(train_script):
        print(f"[错误] 未找到 YOLOv5 仓库: {yolov5_dir}")
        print("请执行: git clone https://github.com/ultralytics/yolov5 yolov5")
        return False

    model_cfg = f"{args.model}.yaml"
    if args.pretrained:
        weights = f"{args.model}.pt"
    else:
        weights = ""

    cmd = [
        sys.executable, train_script,
        "--data",        os.path.abspath(args.data),
        "--cfg",         model_cfg,
        "--weights",     weights,
        "--epochs",      str(args.epochs),
        "--batch-size",  str(args.batch),
        "--imgsz",       str(args.imgsz),
        "--workers",     str(args.workers),
        "--project",     args.project,
        "--name",        args.name,
        "--save-period", str(args.save_period),
        "--patience",    str(args.patience),
    ]

    if args.device:
        cmd += ["--device", args.device]
    if args.resume:
        cmd += ["--resume"]

    print("执行命令:", " ".join(cmd))
    result = subprocess.run(cmd, cwd=yolov5_dir)
    return result.returncode == 0


def main():
    args = parse_args()

    print("=" * 60)
    print("  YOLOv5 KITTI 目标检测训练")
    print("=" * 60)
    print(f"模型:   {args.model}")
    print(f"数据:   {args.data}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch:  {args.batch}")
    print(f"ImgSz:  {args.imgsz}")
    print(f"设备:   {args.device or '自动'}")
    print("-" * 60)

    if not check_data(args.data):
        sys.exit(1)

    # 优先用 ultralytics
    success = train_with_ultralytics(args)
    if not success:
        success = train_with_yolov5_repo(args)

    if success:
        print("\n[完成] 训练结束！")
        print(f"结果保存在: {args.project}/{args.name}/")
        print(f"下一步评估: python scripts/evaluate.py")
    else:
        print("\n[错误] 训练失败，请检查配置和依赖")
        sys.exit(1)


if __name__ == "__main__":
    main()
