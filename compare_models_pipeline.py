#!/usr/bin/env python3
"""
多YOLO版本 3D目标检测 对比流水线
支持：YOLOv5s / YOLOv8s / YOLO11s 一键训练、评估、可视化、报告生成

用法（最简单）：
    python compare_models_pipeline.py

用法（跳过训练，使用已有权重）：
    python compare_models_pipeline.py --skip-train

用法（指定模型、轮数）：
    python compare_models_pipeline.py --models yolov8s yolo11s --epochs 100

输出（全部保存在 runs/comparison/）：
    comparison_charts.png  —— 6张对比子图
    REPORT.md              —— 论文用对比表格 + 图
    results.json           —— 原始数字，方便二次处理
    visual_compare/        —— 各模型3D检测结果横向拼图
    weights/best_final.pt  —— 最优模型权重（自动选择）
"""

import os
import sys
import time
import json
import shutil
import logging
import argparse
import subprocess
from pathlib import Path
from datetime import datetime

import numpy as np
import cv2

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ────────────────────────────────────────────────────────
# 路径 & 常量
# ────────────────────────────────────────────────────────
ROOT        = Path(__file__).parent.resolve()
KITTI_ROOT  = ROOT / "data" / "kitti"

# kitti.yaml 可能在两个位置，优先使用已存在的那个
_YAML_CANDIDATES = [
    ROOT / "data" / "kitti.yaml",             # prepare_dataset 默认输出位置
    ROOT / "data" / "yolo_kitti" / "kitti.yaml",  # 旧版脚本输出位置
]
DATA_YAML = next((p for p in _YAML_CANDIDATES if p.exists()), _YAML_CANDIDATES[1])
WEIGHTS_DIR = ROOT / "weights"
RUNS_DIR    = ROOT / "runs"
REPORT_DIR  = ROOT / "runs" / "comparison"

# 要对比的三个模型（ultralytics 命名）
MODEL_CFG = {
    "yolov5su": {"display": "YOLOv5s",  "color": "#4C72B0"},
    "yolov8s":  {"display": "YOLOv8s",  "color": "#DD8452"},
    "yolo11s":  {"display": "YOLO11s",  "color": "#55A868"},
}

KITTI_CLASSES = ["Car", "Pedestrian", "Cyclist"]

# ────────────────────────────────────────────────────────
# 日志
# ────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════
# 工具
# ════════════════════════════════════════════════════════
def banner(title: str):
    width = 65
    print("\n" + "═" * width)
    print(f"  {title}")
    print("═" * width)

def phase_header(n: int, title: str):
    print(f"\n{'─'*65}")
    print(f"  阶段 {n}  {title}")
    print(f"{'─'*65}")

def ckpt_path(model_name: str) -> Path:
    """各模型对应的最终权重路径"""
    return WEIGHTS_DIR / f"{model_name}_best.pt"


# ════════════════════════════════════════════════════════
# 阶段 0：参数解析
# ════════════════════════════════════════════════════════
def parse_args():
    p = argparse.ArgumentParser(
        description="多YOLO版本3D目标检测对比流水线",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--models", nargs="+",
                   default=list(MODEL_CFG.keys()),
                   help="要对比的模型，空格分隔（默认全部三个）")
    p.add_argument("--epochs",  type=int, default=50,
                   help="每个模型训练轮数（默认50，建议100以获更优结果）")
    p.add_argument("--batch",   type=int, default=16)
    p.add_argument("--imgsz",   type=int, default=640)
    p.add_argument("--device",  type=str, default="",
                   help="'0' 指定GPU，'cpu' 强制CPU，'' 自动")
    p.add_argument("--data",    type=str, default=str(DATA_YAML),
                   help="数据集YAML路径")
    p.add_argument("--kitti-gt", type=str,
                   default=str(KITTI_ROOT / "training" / "label_2"),
                   help="KITTI GT标签目录（用于AP评估，可选）")
    p.add_argument("--skip-train", action="store_true",
                   help="跳过训练，直接使用已有权重")
    p.add_argument("--skip-eval",  action="store_true",
                   help="跳过评估，仅重新生成报告（需 results.json 已存在）")
    p.add_argument("--sample-imgs", type=int, default=8,
                   help="3D可视化对比采样图像数（默认8）")
    p.add_argument("--fps-imgs",    type=int, default=50,
                   help="FPS基准测试图像数（默认50）")
    p.add_argument("--workers",     type=int, default=4,
                   help="DataLoader工作进程数（默认4，内存不足时设为2或0）")
    return p.parse_args()


# ════════════════════════════════════════════════════════
# 阶段 1：环境 & 数据集检查
# ════════════════════════════════════════════════════════
def check_env():
    phase_header(1, "环境检查")
    errors = []

    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"
        log.info(f"PyTorch {torch.__version__}  |  {gpu}")
    except ImportError:
        errors.append("PyTorch 未安装：pip install torch torchvision")

    try:
        import ultralytics
        log.info(f"ultralytics {ultralytics.__version__}")
    except ImportError:
        errors.append("ultralytics 未安装：pip install ultralytics")

    for pkg in ("cv2", "matplotlib", "numpy", "tqdm"):
        try:
            __import__(pkg)
        except ImportError:
            errors.append(f"{pkg} 未安装")

    if errors:
        for e in errors:
            log.error(e)
        sys.exit(1)

    log.info("环境检查通过")


def _fix_yaml_path_to_absolute(data_yaml: str):
    """
    将 kitti.yaml 里的 path 字段改为绝对路径。
    ultralytics 用相对 path 时会拼接自己的 datasets_dir，导致找不到数据。
    只在 path 确实是相对路径时才改写，避免重复操作。
    """
    import yaml

    with open(data_yaml, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_path = cfg.get("path", "")
    if not raw_path:
        return

    p = Path(raw_path)
    if p.is_absolute() and p.exists():
        return  # 已经是正确的绝对路径

    # 尝试相对于 yaml 文件所在目录 / 项目根目录 两种解析方式
    yaml_dir = Path(data_yaml).parent
    candidates = [
        yaml_dir / raw_path,
        ROOT / raw_path,
    ]
    for candidate in candidates:
        if candidate.exists():
            cfg["path"] = str(candidate.resolve())
            with open(data_yaml, "w", encoding="utf-8") as f:
                yaml.dump(cfg, f, allow_unicode=True, default_flow_style=False)
            log.info(f"kitti.yaml path 已更新为绝对路径: {cfg['path']}")
            return

    log.warning(f"无法解析 path='{raw_path}'，请手动检查 {data_yaml}")


def check_dataset(data_yaml: str) -> bool:
    """检查YOLO格式数据集，不存在则尝试自动转换；同时修复相对路径问题"""
    import yaml

    if not os.path.exists(data_yaml):
        log.warning(f"数据集配置不存在: {data_yaml}")
        log.info("尝试运行 scripts/prepare_dataset.py 自动转换...")
        try:
            ret = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "prepare_dataset.py")],
                cwd=str(ROOT),
            )
            if ret.returncode != 0:
                return False
        except Exception as e:
            log.error(f"自动转换失败: {e}")
            return False

    # 修复 path 字段为绝对路径（避免 ultralytics 拼接 datasets_dir 找错位置）
    _fix_yaml_path_to_absolute(data_yaml)

    with open(data_yaml, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    base = cfg.get("path", "")
    train_rel = cfg.get("train", "images/train")
    train_dir = Path(base) / train_rel
    imgs = list(train_dir.glob("*.png")) + list(train_dir.glob("*.jpg"))
    log.info(f"数据集就绪：{len(imgs)} 张训练图像  ({train_dir})")
    return bool(imgs)


# ════════════════════════════════════════════════════════
# 阶段 2：多模型训练
# ════════════════════════════════════════════════════════
def _do_train(model, train_kwargs: dict, use_amp: bool = True):
    """
    执行训练，AMP 检查失败时自动降级为 amp=False 重试。
    AMP 检查依赖 yolo26n.pt，网络不稳定时该文件可能损坏/缺失。
    """
    try:
        return model.train(**train_kwargs, amp=use_amp)
    except (RuntimeError, AssertionError) as e:
        msg = str(e)
        if use_amp and ("yolo26n" in msg or "zip archive" in msg
                        or "central directory" in msg or "amp" in msg.lower()):
            log.warning("AMP 检查失败（yolo26n.pt 损坏或下载失败），关闭 AMP 重试...")
            log.warning("训练速度会稍慢，但结果不受影响")
            return model.train(**train_kwargs, amp=False)
        raise


def train_one(model_name: str, args) -> Path:
    """训练单个模型，返回 best.pt 路径"""
    from ultralytics import YOLO

    dst = ckpt_path(model_name)
    if dst.exists():
        log.info(f"[跳过] {model_name} 权重已存在: {dst}")
        return dst

    log.info(f"开始训练 {model_name}  (epochs={args.epochs})")
    t0 = time.time()

    # 切换到项目根目录：ultralytics AMP 检查用相对路径查找 yolo26n.pt，
    # 必须在项目目录下才能找到已有文件，否则会尝试从 GitHub 下载。
    _prev_cwd = os.getcwd()
    os.chdir(str(ROOT))

    try:
        model = YOLO(f"{model_name}.pt")
        train_kwargs = dict(
            data=os.path.abspath(args.data),
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device if args.device else None,
            workers=args.workers,
            project=str(RUNS_DIR / "train"),
            name=model_name,
            patience=30,
            verbose=False,
            exist_ok=True,
        )
        result = _do_train(model, train_kwargs)
    finally:
        os.chdir(_prev_cwd)   # 无论成败都恢复工作目录

    best_src = Path(result.save_dir) / "weights" / "best.pt"
    if not best_src.exists():
        # ultralytics 某些版本 save_dir 路径不同，兜底搜索
        candidates = list((RUNS_DIR / "train" / model_name).rglob("best.pt"))
        if candidates:
            best_src = candidates[0]
        else:
            raise FileNotFoundError(f"找不到训练输出的 best.pt: {result.save_dir}")

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_src, dst)

    elapsed = (time.time() - t0) / 60
    log.info(f"[完成] {model_name}  训练耗时 {elapsed:.1f} 分钟  →  {dst}")
    return dst


def train_all_models(models: list, args) -> dict:
    phase_header(2, "多模型训练")
    weights = {}
    for m in models:
        print(f"\n{'·'*40}")
        log.info(f"模型: {m}  ({MODEL_CFG.get(m, {}).get('display', m)})")
        weights[m] = train_one(m, args)
    return weights


# ════════════════════════════════════════════════════════
# 阶段 3：多维度评估
# ════════════════════════════════════════════════════════
def count_params(weight: str) -> float:
    """返回参数量（单位 M）"""
    from ultralytics import YOLO
    model = YOLO(weight)
    total = sum(p.numel() for p in model.model.parameters())
    return total / 1e6


def eval_ultralytics_metrics(model_name: str, weight: str, args) -> dict:
    """ultralytics 官方验证：mAP50 / mAP50-95 / P / R"""
    from ultralytics import YOLO

    model = YOLO(weight)
    m = model.val(
        data=os.path.abspath(args.data),
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device if args.device else None,
        verbose=False,
        project=str(RUNS_DIR / "val"),
        name=model_name,
        exist_ok=True,
    )
    return {
        "mAP50":     float(m.box.map50),
        "mAP50_95":  float(m.box.map),
        "precision": float(m.box.mp),
        "recall":    float(m.box.mr),
    }


def benchmark_fps(model_name: str, weight: str, args) -> float:
    """在验证集图像上测量纯推理 FPS（不含数据 IO）"""
    import yaml
    from ultralytics import YOLO

    with open(args.data, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    val_dir = Path(cfg.get("path", "")) / cfg.get("val", "images/val")
    imgs = sorted(list(val_dir.glob("*.png")) + list(val_dir.glob("*.jpg")))
    imgs = imgs[:args.fps_imgs]

    if not imgs:
        log.warning(f"  找不到验证集图像，跳过 FPS 测试")
        return 0.0

    model = YOLO(weight)
    device = args.device if args.device else None

    # 预热（避免首帧 CUDA 初始化影响计时）
    warmup_imgs = imgs[:min(3, len(imgs))]
    for p in warmup_imgs:
        model.predict(cv2.imread(str(p)), verbose=False,
                      imgsz=args.imgsz, device=device)

    t0 = time.time()
    for p in imgs:
        model.predict(cv2.imread(str(p)), verbose=False,
                      imgsz=args.imgsz, conf=0.25, iou=0.45, device=device)
    fps = len(imgs) / (time.time() - t0)
    return fps


def generate_kitti_preds(model_name: str, weight: str, args,
                          max_frames: int = 500) -> str:
    """
    用模型对验证集推理，输出 KITTI 格式预测文件（用于 KITTI AP 评估）。
    只写 2D bbox，3D 字段用先验值填充（与现有 evaluate.py 兼容）。
    """
    import yaml
    from ultralytics import YOLO

    with open(args.data, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    val_dir = Path(cfg.get("path", "")) / cfg.get("val", "images/val")
    imgs = sorted(list(val_dir.glob("*.png")) + list(val_dir.glob("*.jpg")))
    imgs = imgs[:max_frames]

    pred_dir = RUNS_DIR / "kitti_preds" / model_name
    pred_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(weight)
    device = args.device if args.device else None

    for img_path in imgs:
        fid = img_path.stem
        img = cv2.imread(str(img_path))

        results = model.predict(img, verbose=False, imgsz=args.imgsz,
                                conf=0.25, iou=0.45, device=device)
        lines = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf  = float(box.conf[0])
                cid   = int(box.cls[0])
                cls   = KITTI_CLASSES[cid] if cid < len(KITTI_CLASSES) else "Car"
                # KITTI txt: type trunc occ alpha x1 y1 x2 y2 h w l x y z ry score
                lines.append(
                    f"{cls} 0.00 0 0.00 "
                    f"{x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} "
                    f"1.50 1.60 3.90 0.00 1.50 20.00 0.00 {conf:.4f}"
                )

        with open(pred_dir / f"{fid}.txt", "w") as f:
            f.write("\n".join(lines))

    return str(pred_dir)


def eval_kitti_ap(model_name: str, pred_dir: str, kitti_gt: str) -> dict:
    """调用 scripts/evaluate.py 计算 KITTI AP（Easy / Moderate / Hard）"""
    if not os.path.exists(kitti_gt):
        log.warning(f"  KITTI GT 不存在：{kitti_gt}，跳过 KITTI AP")
        return {}

    try:
        from scripts.evaluate import evaluate as kitti_evaluate
    except ImportError:
        log.warning("  无法导入 scripts/evaluate.py，跳过 KITTI AP")
        return {}

    try:
        results, frame_ids, gts, preds = kitti_evaluate(
            kitti_gt, pred_dir, classes=KITTI_CLASSES
        )
    except Exception as e:
        log.warning(f"  KITTI AP 评估异常: {e}")
        return {}

    cls_res = {}
    for cls, diff_res in results.items():
        cls_res[cls] = {
            diff: diff_res.get(diff, {}).get("AP_2D", 0.0) * 100
            for diff in ("Easy", "Moderate", "Hard")
        }

    mAP_mod = float(np.mean([v["Moderate"] for v in cls_res.values()]))
    log.info(f"  KITTI mAP(Moderate): {mAP_mod:.2f}%")
    return {"classes": cls_res, "mAP_moderate": mAP_mod}


def evaluate_all(models: list, weights: dict, args) -> dict:
    phase_header(3, "多维度评估")
    all_results = {}

    for m in models:
        print(f"\n{'·'*40}")
        log.info(f"评估 {m} ...")
        w = str(weights[m])
        res = {
            "model":   m,
            "display": MODEL_CFG.get(m, {}).get("display", m),
        }

        # 3-1 参数量
        try:
            res["params_M"] = count_params(w)
            log.info(f"  参数量：{res['params_M']:.2f}M")
        except Exception as e:
            log.warning(f"  参数量统计失败: {e}")
            res["params_M"] = 0.0

        # 3-2 ultralytics 验证集指标
        try:
            ul = eval_ultralytics_metrics(m, w, args)
            res.update(ul)
            log.info(f"  mAP@50={ul['mAP50']*100:.2f}%  "
                     f"mAP@50-95={ul['mAP50_95']*100:.2f}%  "
                     f"P={ul['precision']*100:.2f}%  "
                     f"R={ul['recall']*100:.2f}%")
        except Exception as e:
            log.warning(f"  ultralytics 评估失败: {e}")
            res.update({"mAP50": 0.0, "mAP50_95": 0.0,
                        "precision": 0.0, "recall": 0.0})

        # 3-3 推理速度
        try:
            res["fps"] = benchmark_fps(m, w, args)
            log.info(f"  推理 FPS：{res['fps']:.1f}")
        except Exception as e:
            log.warning(f"  FPS 测试失败: {e}")
            res["fps"] = 0.0

        # 3-4 KITTI AP（需要 KITTI 原始 GT）
        try:
            pred_dir = generate_kitti_preds(m, w, args)
            res["kitti"] = eval_kitti_ap(m, pred_dir, args.kitti_gt)
        except Exception as e:
            log.warning(f"  KITTI AP 流程失败: {e}")
            res["kitti"] = {}

        all_results[m] = res

    return all_results


# ════════════════════════════════════════════════════════
# 阶段 4：3D 检测可视化对比
# ════════════════════════════════════════════════════════
def run_3d_visual_compare(models: list, weights: dict, args) -> list:
    """
    对相同的 N 张图像，用每个模型跑一遍 Detector3D，
    将各模型结果水平拼接成对比图（每行一张图）。
    """
    phase_header(4, "3D 检测可视化对比")

    import yaml

    try:
        from scripts.detect_3d import Detector3D
        from utils.kitti_utils import KITTICalibration
    except ImportError as e:
        log.warning(f"导入检测模块失败: {e}，跳过可视化对比")
        return []

    with open(args.data, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    val_dir = Path(cfg.get("path", "")) / cfg.get("val", "images/val")
    imgs = sorted(list(val_dir.glob("*.png")) + list(val_dir.glob("*.jpg")))

    n = args.sample_imgs
    step = max(1, len(imgs) // n)
    samples = imgs[::step][:n]

    vis_dir = REPORT_DIR / "visual_compare"
    vis_dir.mkdir(parents=True, exist_ok=True)

    # 加载所有检测器
    detectors = {}
    for m in models:
        try:
            det = Detector3D(weights=str(weights[m]),
                             conf_thres=0.25, iou_thres=0.45)
            detectors[m] = det
            log.info(f"  加载 {m} 检测器 OK")
        except Exception as e:
            log.warning(f"  加载 {m} 检测器失败: {e}")

    saved = []
    label_h = 35   # 模型名称标签高度（像素）

    for img_path in samples:
        fid = img_path.stem
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue

        # 尝试加载对应标定文件
        calib = None
        calib_path = KITTI_ROOT / "training" / "calib" / f"{fid}.txt"
        if calib_path.exists():
            try:
                calib = KITTICalibration.from_file(str(calib_path))
            except Exception:
                pass

        col_imgs = []
        for m in models:
            vis = img_bgr.copy()
            if m in detectors:
                try:
                    boxes = detectors[m].detect_3d(img_bgr.copy(), calib)
                    vis = detectors[m].visualize(
                        img_bgr.copy(), boxes, calib,
                        show_2d=True, show_3d=True, show_depth=True,
                    )
                except Exception:
                    pass

            # 在图像顶部添加黑色模型名称条
            H, W = vis.shape[:2]
            header = np.zeros((label_h, W, 3), dtype=np.uint8)
            label_text = MODEL_CFG.get(m, {}).get("display", m)
            cv2.putText(header, label_text, (8, label_h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
            col_imgs.append(np.vstack([header, vis]))

        if not col_imgs:
            continue

        # 统一列宽（取最小）后水平拼接
        min_h = min(c.shape[0] for c in col_imgs)
        min_w = min(c.shape[1] for c in col_imgs)
        cols = [cv2.resize(c, (min_w, min_h)) for c in col_imgs]
        combined = np.hstack(cols)

        out = vis_dir / f"{fid}_compare.jpg"
        cv2.imwrite(str(out), combined, [cv2.IMWRITE_JPEG_QUALITY, 88])
        saved.append(str(out))

    log.info(f"可视化对比图：{len(saved)} 张  →  {vis_dir}")
    return saved


# ════════════════════════════════════════════════════════
# 阶段 5：生成对比报告
# ════════════════════════════════════════════════════════
def plot_charts(all_results: dict, save_dir: Path) -> Path:
    """生成 6 张对比子图（深色主题）"""
    ml = list(all_results.keys())
    names  = [all_results[m]["display"] for m in ml]
    colors = [MODEL_CFG.get(m, {}).get("color", "#888888") for m in ml]

    fig = plt.figure(figsize=(18, 12))
    fig.patch.set_facecolor("#1a1a2e")
    gs = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

    # ── 辅助：统一轴样式 ──
    def style(ax, title, xlabel="", ylabel=""):
        ax.set_facecolor("#16213e")
        ax.set_title(title, color="white", fontsize=11, fontweight="bold", pad=10)
        if xlabel:
            ax.set_xlabel(xlabel, color="#aaaaaa", fontsize=9)
        if ylabel:
            ax.set_ylabel(ylabel, color="#aaaaaa", fontsize=9)
        ax.tick_params(colors="#aaaaaa", labelsize=9)
        for sp in ax.spines.values():
            sp.set_edgecolor("#333366")
        ax.grid(axis="y", color="#333366", alpha=0.5, linestyle="--")

    def bar_chart(ax, vals, title, ylabel, fmt="{:.1f}%", ylim_pad=1.2):
        bars = ax.bar(names, vals, color=colors, width=0.5,
                      edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2,
                    b.get_height() + 0.3,
                    fmt.format(v),
                    ha="center", va="bottom",
                    color="white", fontsize=9, fontweight="bold")
        style(ax, title, ylabel=ylabel)
        top = max(vals) if max(vals) > 0 else 1
        ax.set_ylim(0, top * ylim_pad + 1)

    # 1. mAP@50
    bar_chart(
        fig.add_subplot(gs[0, 0]),
        [all_results[m].get("mAP50", 0) * 100 for m in ml],
        "mAP@0.5 对比", "mAP (%)",
    )

    # 2. mAP@50-95
    bar_chart(
        fig.add_subplot(gs[0, 1]),
        [all_results[m].get("mAP50_95", 0) * 100 for m in ml],
        "mAP@0.5:0.95 对比", "mAP (%)",
    )

    # 3. FPS
    bar_chart(
        fig.add_subplot(gs[0, 2]),
        [all_results[m].get("fps", 0) for m in ml],
        "推理速度 (FPS)", "FPS",
        fmt="{:.1f}",
    )

    # 4. 参数量
    bar_chart(
        fig.add_subplot(gs[1, 0]),
        [all_results[m].get("params_M", 0) for m in ml],
        "模型参数量", "参数量 (M)",
        fmt="{:.1f}M",
    )

    # 5. KITTI Moderate AP（分类别）
    ax5 = fig.add_subplot(gs[1, 1])
    has_kitti = any(all_results[m].get("kitti", {}).get("classes") for m in ml)
    if has_kitti:
        x = np.arange(len(KITTI_CLASSES))
        w = 0.25
        for i, m in enumerate(ml):
            kitti_cls = all_results[m].get("kitti", {}).get("classes", {})
            vals = [kitti_cls.get(c, {}).get("Moderate", 0) for c in KITTI_CLASSES]
            ax5.bar(x + i * w, vals, w,
                    label=all_results[m]["display"],
                    color=colors[i], edgecolor="white", linewidth=0.4)
        ax5.set_xticks(x + w)
        ax5.set_xticklabels(KITTI_CLASSES, color="#aaaaaa", fontsize=9)
        ax5.legend(facecolor="#16213e", labelcolor="white", fontsize=8)
    else:
        ax5.text(0.5, 0.5, "无 KITTI GT\n（跳过 AP 评估）",
                 ha="center", va="center", color="#888888",
                 fontsize=11, transform=ax5.transAxes)
    style(ax5, "KITTI AP – Moderate", ylabel="AP (%)")

    # 6. 精度–速度权衡气泡图
    ax6 = fig.add_subplot(gs[1, 2])
    for m, c in zip(ml, colors):
        fps  = all_results[m].get("fps", 0)
        mAP  = all_results[m].get("mAP50", 0) * 100
        size = all_results[m].get("params_M", 5) * 80
        ax6.scatter(fps, mAP, s=size, color=c, alpha=0.85,
                    edgecolors="white", linewidths=1.5, zorder=5)
        ax6.annotate(all_results[m]["display"], (fps, mAP),
                     textcoords="offset points", xytext=(8, 4),
                     color="white", fontsize=9)
    style(ax6, "精度–速度权衡\n（气泡大小 = 参数量）",
          xlabel="FPS", ylabel="mAP@0.5 (%)")

    plt.suptitle("多 YOLO 版本 3D 目标检测性能对比",
                 color="white", fontsize=14, fontweight="bold", y=0.99)

    out = save_dir / "comparison_charts.png"
    plt.savefig(str(out), dpi=150, bbox_inches="tight", facecolor="#1a1a2e")
    plt.close()
    log.info(f"对比图表：{out}")
    return out


def generate_report(all_results: dict, vis_pairs: list,
                    chart_path: str, save_dir: Path) -> Path:
    """生成 Markdown 格式的对比报告（可直接贴入论文附录）"""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "# 多 YOLO 版本 3D 目标检测对比报告",
        "",
        f"> **生成时间：** {ts}  ",
        "> **数据集：** KITTI Object Detection（Car / Pedestrian / Cyclist）  ",
        "> **评估指标：** mAP@0.5、mAP@0.5:0.95、Precision、Recall、FPS、参数量",
        "",
        "---",
        "",
        "## 一、综合性能对比",
        "",
        "| 模型 | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | FPS | 参数量 |",
        "|:-----|--------:|------------:|---------:|------:|----:|------:|",
    ]
    for m, r in all_results.items():
        lines.append(
            f"| {r['display']} "
            f"| {r.get('mAP50',0)*100:.2f}% "
            f"| {r.get('mAP50_95',0)*100:.2f}% "
            f"| {r.get('precision',0)*100:.2f}% "
            f"| {r.get('recall',0)*100:.2f}% "
            f"| {r.get('fps',0):.1f} "
            f"| {r.get('params_M',0):.2f}M |"
        )

    lines += ["", "---", "", "## 二、KITTI 标准评估（AP，IoU ≥ 0.5）", ""]

    has_kitti = any(r.get("kitti", {}).get("classes") for r in all_results.values())
    if has_kitti:
        lines += [
            "| 模型 | Car Easy | Car Mod | Car Hard | Ped Easy | Ped Mod | Ped Hard | Cyc Easy | Cyc Mod | Cyc Hard | **mAP (Mod)** |",
            "|:-----|--------:|-------:|--------:|--------:|-------:|--------:|--------:|-------:|--------:|-------------:|",
        ]
        for m, r in all_results.items():
            kc  = r.get("kitti", {}).get("classes", {})
            car = kc.get("Car", {})
            ped = kc.get("Pedestrian", {})
            cyc = kc.get("Cyclist", {})
            mod = r.get("kitti", {}).get("mAP_moderate", 0)
            lines.append(
                f"| {r['display']} "
                f"| {car.get('Easy',0):.2f} | {car.get('Moderate',0):.2f} | {car.get('Hard',0):.2f} "
                f"| {ped.get('Easy',0):.2f} | {ped.get('Moderate',0):.2f} | {ped.get('Hard',0):.2f} "
                f"| {cyc.get('Easy',0):.2f} | {cyc.get('Moderate',0):.2f} | {cyc.get('Hard',0):.2f} "
                f"| **{mod:.2f}** |"
            )
    else:
        lines.append("> KITTI GT 数据不在配置路径，已跳过 KITTI AP 评估。")
        lines.append("> 如需评估，请设置 `--kitti-gt` 参数指向正确的 label_2 目录。")

    lines += [
        "",
        "---",
        "",
        "## 三、性能对比图表",
        "",
        "![对比图表](comparison_charts.png)",
        "",
        "---",
        "",
        "## 四、3D 检测结果示例",
        "",
        "每张拼图从左到右依次为：" +
        " → ".join(all_results[m]["display"] for m in all_results),
        "",
    ]
    for vp in vis_pairs[:4]:
        try:
            rel = Path(vp).relative_to(save_dir.parent)
            lines.append(f"![对比图]({rel})")
        except ValueError:
            lines.append(f"![对比图]({vp})")
        lines.append("")

    # 结论
    best_acc = max(all_results, key=lambda m: all_results[m].get("mAP50", 0))
    best_fps = max(all_results, key=lambda m: all_results[m].get("fps", 0))
    best_lt  = min(all_results, key=lambda m: all_results[m].get("params_M", 999))

    lines += [
        "---",
        "",
        "## 五、结论",
        "",
        f"综合 mAP@0.5 指标，**{all_results[best_acc]['display']}** 精度最高"
        f"（mAP@0.5 = {all_results[best_acc].get('mAP50',0)*100:.2f}%）。",
        "",
        "| 评估维度 | 最优模型 | 数值 |",
        "|:---------|:---------|-----:|",
        f"| 最高精度 | {all_results[best_acc]['display']} | mAP@0.5 = {all_results[best_acc].get('mAP50',0)*100:.2f}% |",
        f"| 最快推理 | {all_results[best_fps]['display']} | FPS = {all_results[best_fps].get('fps',0):.1f} |",
        f"| 最轻量  | {all_results[best_lt]['display']} | {all_results[best_lt].get('params_M',0):.2f}M 参数 |",
        "",
        "---",
        f"*由 `compare_models_pipeline.py` 自动生成，{ts}*",
    ]

    out = save_dir / "REPORT.md"
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log.info(f"Markdown 报告：{out}")
    return out


def save_json(all_results: dict, save_dir: Path):
    def _serial(o):
        if isinstance(o, (np.float32, np.float64, np.floating)):
            return float(o)
        if isinstance(o, (np.int32, np.int64, np.integer)):
            return int(o)
        if isinstance(o, Path):
            return str(o)
        raise TypeError(type(o))

    out = save_dir / "results.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2, default=_serial)
    log.info(f"JSON 结果：{out}")


# ════════════════════════════════════════════════════════
# 阶段 6：选最优模型 → weights/best_final.pt
# ════════════════════════════════════════════════════════
def select_best(all_results: dict, weights: dict) -> Path:
    phase_header(6, "最优模型选择")

    best_m = max(all_results, key=lambda m: all_results[m].get("mAP50", 0))
    src = weights[best_m]
    dst = WEIGHTS_DIR / "best_final.pt"
    shutil.copy2(src, dst)

    res = all_results[best_m]
    print(f"\n  最优模型 : {res['display']}")
    print(f"  mAP@0.5  : {res.get('mAP50',0)*100:.2f}%")
    print(f"  FPS      : {res.get('fps',0):.1f}")
    print(f"  参数量   : {res.get('params_M',0):.2f}M")
    print(f"  权重已复制至: {dst}")
    return dst


# ════════════════════════════════════════════════════════
# 主流程
# ════════════════════════════════════════════════════════
def main():
    args = parse_args()

    banner("多 YOLO 版本 3D 目标检测 对比流水线")
    print(f"  模型列表 : {args.models}")
    print(f"  训练轮数 : {args.epochs}  批次：{args.batch}  尺寸：{args.imgsz}")
    print(f"  跳过训练 : {args.skip_train}")
    print(f"  输出目录 : {REPORT_DIR}")

    t_start = time.time()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # ── 阶段 1：环境检查 ──────────────────────────────
    check_env()

    # ── 数据集检查 ─────────────────────────────────────
    phase_header("1b", "数据集检查")
    if not check_dataset(args.data):
        log.error("数据集准备失败，请手动运行: python scripts/prepare_dataset.py")
        sys.exit(1)

    # ── 阶段 2：训练 ───────────────────────────────────
    if not args.skip_train:
        weights = train_all_models(args.models, args)
    else:
        phase_header(2, "训练（已跳过）")
        weights = {}
        for m in args.models:
            wp = ckpt_path(m)
            if wp.exists():
                weights[m] = wp
                log.info(f"[OK] {m} : {wp}")
            else:
                # 兜底：如果是 yolov5su 且项目自带 best.pt
                fallback = WEIGHTS_DIR / "best.pt"
                if m == "yolov5su" and fallback.exists():
                    weights[m] = fallback
                    log.info(f"[OK] {m} : {fallback}  (使用已有 best.pt)")
                else:
                    log.warning(f"找不到 {m} 权重: {wp}  (该模型将被跳过)")

    valid_models = [m for m in args.models if m in weights]
    if not valid_models:
        log.error("没有可用的权重文件，流水线终止")
        sys.exit(1)

    # ── 阶段 3：评估 ───────────────────────────────────
    json_cache = REPORT_DIR / "results.json"
    if args.skip_eval and json_cache.exists():
        phase_header(3, "评估（加载缓存）")
        with open(json_cache, encoding="utf-8") as f:
            all_results = json.load(f)
        log.info(f"从缓存加载: {json_cache}")
    else:
        all_results = evaluate_all(valid_models, weights, args)
        save_json(all_results, REPORT_DIR)

    # ── 阶段 4：3D 可视化对比 ─────────────────────────
    vis_pairs = []
    try:
        vis_pairs = run_3d_visual_compare(valid_models, weights, args)
    except Exception as e:
        log.warning(f"3D 可视化对比失败（不影响报告生成）: {e}")

    # ── 阶段 5：生成报告 ──────────────────────────────
    phase_header(5, "生成对比报告")

    try:
        chart_path = plot_charts(all_results, REPORT_DIR)
    except Exception as e:
        log.warning(f"图表生成失败: {e}")
        chart_path = ""

    report_path = generate_report(
        all_results, vis_pairs, str(chart_path), REPORT_DIR
    )

    # ── 阶段 6：最优模型 ──────────────────────────────
    try:
        best_pt = select_best(all_results, weights)
    except Exception as e:
        log.warning(f"最优模型选择失败: {e}")
        best_pt = ""

    # ── 完成摘要 ──────────────────────────────────────
    elapsed = (time.time() - t_start) / 60
    banner("流水线完成")
    print(f"\n  总耗时   : {elapsed:.1f} 分钟")
    print(f"  报告目录 : {REPORT_DIR}")
    print(f"  对比图表 : {REPORT_DIR / 'comparison_charts.png'}")
    print(f"  MD 报告  : {report_path}")
    print(f"  JSON     : {REPORT_DIR / 'results.json'}")
    if best_pt:
        print(f"  最优权重 : {best_pt}")

    print(f"\n  下一步：python run_gui.py  (自动使用 weights/best_final.pt)")
    print()


if __name__ == "__main__":
    main()
