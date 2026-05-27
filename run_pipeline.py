"""
一键流水线：训练 → 批量预测 → KITTI 3D AP 评估 → 汇总对比表

单条命令完成多个 YOLO 骨干的完整对比实验。

典型用法（默认对比 yolov8m / yolo11m / yolov5mu，150 epoch，cos_lr）：
    python run_pipeline.py

仅评估已有权重（跳过训练）：
    python run_pipeline.py --skip-train

只跑指定模型：
    python run_pipeline.py --models yolov8m

修改 epoch 和 batch:
    python run_pipeline.py --epochs 100 --batch 12
"""
from __future__ import annotations
import os, sys, argparse, time, csv, subprocess, shutil
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# ============= 默认路径（按 memory 中 E 盘只读、D 盘 KITTI 原始数据） =============
DATA_YAML   = Path("E:/yolo_kitti/kitti.yaml")
VAL_IMAGES  = Path("E:/yolo_kitti/images/val")
KITTI_CALIB = Path("D:/kitti_data/training/calib")
KITTI_GT    = Path("D:/kitti_data/training/label_2")

OUT_ROOT    = ROOT / "runs" / "pipeline"
PRED_ROOT   = OUT_ROOT / "predictions"
EVAL_ROOT   = OUT_ROOT / "evaluations"
WEIGHTS_DIR = ROOT / "weights"

PYTHON = sys.executable


def log(msg: str):
    print(f"[pipeline] {msg}", flush=True)


def run(cmd: List[str], cwd: Path = None, check: bool = True) -> int:
    """运行子进程，实时打印输出"""
    log(">>> " + " ".join(str(c) for c in cmd))
    p = subprocess.Popen(cmd, cwd=str(cwd or ROOT))
    p.communicate()
    if check and p.returncode != 0:
        raise RuntimeError(f"子进程失败 (code={p.returncode}): {cmd}")
    return p.returncode


# ================= 步骤 1：训练 =================
def train_one(model: str, epochs: int, batch: int,
              imgsz: int, device: str, workers: int,
              cache: str = "") -> Path:
    """训练单个 YOLO 模型，返回 best.pt 路径"""
    run_name = model
    cmd = [
        PYTHON, "scripts/train.py",
        "--model",   model,
        "--data",    str(DATA_YAML),
        "--epochs",  str(epochs),
        "--batch",   str(batch),
        "--imgsz",   str(imgsz),
        "--workers", str(workers),
        "--name",    run_name,
        "--patience", "30",
        "--cos_lr",
        "--close_mosaic", "15",
    ]
    if device:
        cmd += ["--device", device]
    if cache:
        cmd += ["--cache", cache]
    run(cmd)
    return _find_best_weight(run_name)


def _find_best_weight(run_name: str) -> Path:
    """递归在 runs/ 下找 <run_name>[N]/weights/best.pt，按修改时间取最新。
    兼容 ultralytics 8.x 把 project 嵌套到 runs/detect/ 下、以及重名时追加 yolov5mu2/yolov5mu3 等情况。"""
    runs_root = ROOT / "runs"
    if not runs_root.exists():
        raise RuntimeError(f"runs 目录不存在: {runs_root}")
    matched = []
    for p in runs_root.rglob("best.pt"):
        # 形如 .../<run_name>(数字后缀可选)/weights/best.pt
        if p.parent.name != "weights":
            continue
        parent = p.parent.parent.name
        if parent == run_name or (parent.startswith(run_name)
                                  and parent[len(run_name):].isdigit()):
            matched.append(p)
    if not matched:
        # 兜底：runs/ 下任意最新 best.pt
        all_best = list(runs_root.rglob("best.pt"))
        if not all_best:
            raise RuntimeError(f"训练后未找到任何 best.pt for {run_name}")
        log(f"[警告] 未匹配到 {run_name} 名称，使用最新 best.pt")
        return max(all_best, key=lambda p: p.stat().st_mtime)
    return max(matched, key=lambda p: p.stat().st_mtime)


# ================= 步骤 2：批量预测 =================
def predict_one(model: str, weights: Path) -> Path:
    pred_dir = PRED_ROOT / model
    pred_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        PYTHON, "scripts/batch_predict.py",
        "--weights", str(weights),
        "--images",  str(VAL_IMAGES),
        "--calib",   str(KITTI_CALIB),
        "--out",     str(pred_dir),
        "--conf",    "0.05",
    ]
    run(cmd)
    return pred_dir


# ================= 步骤 3：评估 =================
def evaluate_one(model: str, pred_dir: Path) -> Path:
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    csv_path = EVAL_ROOT / f"{model}.csv"
    cmd = [
        PYTHON, "scripts/evaluate.py",
        "--gt",   str(KITTI_GT),
        "--pred", str(pred_dir),
        "--save", str(csv_path),
    ]
    run(cmd)
    return csv_path


# ================= 步骤 4：汇总对比表 =================
def summarize(models: List[str]) -> Path:
    """读取每个模型的 evaluate CSV，生成统一 Markdown + CSV 对比表"""
    rows = []
    header = ["Model", "Class", "Metric", "Easy", "Moderate", "Hard"]
    for m in models:
        csv_path = EVAL_ROOT / f"{m}.csv"
        if not csv_path.exists():
            log(f"[警告] 缺少 {csv_path}，跳过 {m}")
            continue
        with open(csv_path) as f:
            r = csv.reader(f)
            next(r)
            for row in r:
                rows.append([m] + row)

    # 合并 CSV
    summary_csv = OUT_ROOT / "summary.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

    # Markdown 表
    md_lines = ["# KITTI 3D 检测对比报告", "",
                f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}", "",
                f"模型: {', '.join(models)}", "",
                "## 详细结果", "",
                "| Model | Class | Metric | Easy | Moderate | Hard |",
                "|---|---|---|---|---|---|"]
    for row in rows:
        md_lines.append("| " + " | ".join(row) + " |")

    # 关键指标速览：每模型 Car AP_3D Moderate
    md_lines += ["", "## 关键指标速览（Car AP_3D, R40）", "",
                 "| Model | Easy | Moderate | Hard |",
                 "|---|---|---|---|"]
    for m in models:
        car_3d = {"Easy": "-", "Moderate": "-", "Hard": "-"}
        for row in rows:
            if row[0] == m and row[1] == "Car" and row[2] == "AP_3D":
                car_3d["Easy"], car_3d["Moderate"], car_3d["Hard"] = row[3], row[4], row[5]
        md_lines.append(f"| {m} | {car_3d['Easy']} | {car_3d['Moderate']} | {car_3d['Hard']} |")

    summary_md = OUT_ROOT / "summary.md"
    summary_md.write_text("\n".join(md_lines), encoding="utf-8")
    log(f"汇总报告: {summary_md}")
    log(f"汇总CSV:  {summary_csv}")
    return summary_md


# ================= 主流程 =================
def main():
    ap = argparse.ArgumentParser(description="KITTI 3D 检测 一键流水线")
    ap.add_argument("--models", nargs="+",
                    default=["yolov5mu", "yolov8m", "yolo11m"],
                    help="待对比的 YOLO 模型（一级方案推荐 m 规格）")
    ap.add_argument("--epochs",  type=int, default=150)
    ap.add_argument("--batch",   type=int, default=16)
    ap.add_argument("--imgsz",   type=int, default=640)
    ap.add_argument("--device",  type=str, default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache",   type=str, default="",
                    help="训练数据缓存: ram / disk / 空(关闭)")
    ap.add_argument("--skip-train",   action="store_true",
                    help="跳过训练，直接用 weights/<model>_best.pt 预测+评估")
    ap.add_argument("--skip-predict", action="store_true",
                    help="跳过预测，直接评估 runs/pipeline/predictions/<model>/")
    ap.add_argument("--skip-eval",    action="store_true",
                    help="跳过评估，只做训练/预测")
    args = ap.parse_args()

    # 路径自检
    log("=" * 70)
    log("KITTI 3D 一键流水线")
    log("=" * 70)
    log(f"模型:     {args.models}")
    log(f"data:     {DATA_YAML}")
    log(f"val img:  {VAL_IMAGES}")
    log(f"KITTI gt: {KITTI_GT}")
    log(f"calib:    {KITTI_CALIB}")
    log(f"输出:     {OUT_ROOT}")
    log("=" * 70)
    for p, name in [(DATA_YAML, "data yaml"), (VAL_IMAGES, "val 图像"),
                    (KITTI_CALIB, "标定"), (KITTI_GT, "GT label_2")]:
        if not p.exists():
            log(f"[错误] 路径不存在: {name} = {p}")
            sys.exit(1)

    PRED_ROOT.mkdir(parents=True, exist_ok=True)
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    weights_map = {}
    for m in args.models:
        log(f"\n========== 处理模型: {m} ==========")
        t0 = time.time()

        # 1) 训练
        if args.skip_train:
            best = WEIGHTS_DIR / f"{m}_best.pt"
            if not best.exists():
                try:
                    best = _find_best_weight(m)
                except RuntimeError:
                    log(f"[警告] 找不到 {m} 的权重，跳过该模型")
                    continue
        else:
            best = train_one(m, args.epochs, args.batch,
                              args.imgsz, args.device, args.workers,
                              args.cache)
            # 同步一份到 weights/
            target = WEIGHTS_DIR / f"{m}_best.pt"
            try:
                shutil.copy2(best, target)
                log(f"权重已同步: {target}")
            except Exception as e:
                log(f"权重同步失败: {e}")
        weights_map[m] = best
        log(f"权重: {best}")

        # 2) 预测
        if not args.skip_predict:
            predict_one(m, best)

        # 3) 评估
        if not args.skip_eval:
            evaluate_one(m, PRED_ROOT / m)

        log(f"模型 {m} 处理完成，耗时 {time.time() - t0:.1f}s")

    # 4) 汇总
    if not args.skip_eval:
        log("\n========== 汇总对比 ==========")
        summarize(args.models)

    log("\n[完成] 全部流水线结束")


if __name__ == "__main__":
    main()
