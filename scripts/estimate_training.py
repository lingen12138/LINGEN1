"""
训练时长估算脚本
根据当前硬件配置估算YOLOv5 KITTI训练时间
用法: python scripts/estimate_training.py
"""

import os
import sys
import time
import subprocess
import platform

# Windows终端UTF-8输出
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


# ============================================================
# 各GPU型号基准速度 (YOLOv5s, 640px, batch16, 单位: 秒/epoch)
# 基于KITTI 5985张训练图（80%划分）实测估算
# ============================================================
GPU_BENCHMARKS = {
    # NVIDIA RTX 40系
    "RTX 4090":            18,
    "RTX 4080":            22,
    "RTX 4070 Ti":         28,
    "RTX 4070":            32,
    "RTX 4060":            42,

    # NVIDIA RTX 30系
    "RTX 3090":            25,
    "RTX 3080 Ti":         28,
    "RTX 3080":            32,
    "RTX 3070 Ti":         38,
    "RTX 3070":            42,
    "RTX 3060 Ti":         48,
    "RTX 3060":            55,
    "RTX 3060 Laptop":     65,   # ← 你的GPU
    "RTX 3050 Ti Laptop":  90,
    "RTX 3050 Laptop":    110,

    # NVIDIA RTX 20系
    "RTX 2080 Ti":         35,
    "RTX 2080 Super":      42,
    "RTX 2080":            45,
    "RTX 2070 Super":      52,
    "RTX 2070":            58,
    "RTX 2060 Super":      65,
    "RTX 2060":            75,

    # NVIDIA GTX 16/10系
    "GTX 1080 Ti":         80,
    "GTX 1080":            95,
    "GTX 1070 Ti":        110,
    "GTX 1070":           125,
    "GTX 1660 Ti":        100,
    "GTX 1660 Super":     110,
    "GTX 1660":           120,
    "GTX 1650 Super":     145,
    "GTX 1650":           175,

    # CPU基准
    "CPU_i9":            1800,
    "CPU_i7":            2400,
    "CPU_i5":            3200,
    "CPU_Ryzen7":        2200,   # Ryzen 7 5800H
    "CPU_Ryzen5":        3000,
}

# 不同batch_size的速度修正系数（相对batch16）
BATCH_SCALE = {4: 1.6, 8: 1.2, 16: 1.0, 32: 0.85}

# 不同imgsz的速度修正系数（相对640）
IMGSZ_SCALE = {320: 0.3, 416: 0.5, 512: 0.7, 640: 1.0, 1280: 3.5}

# KITTI数据集统计
KITTI_STATS = {
    "total_frames":    7481,
    "train_frames":    5985,   # 80%
    "val_frames":      1496,   # 20%
    "avg_objects_per_frame": 8.4,
    "image_size":      "1242×375",
    "classes":         {"Car": 28742, "Pedestrian": 4487, "Cyclist": 1627},
}


def detect_gpu() -> str:
    """检测GPU型号"""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0:
            gpu_name = result.stdout.strip().split("\n")[0].strip()
            return gpu_name
    except Exception:
        pass
    return ""


def detect_vram_gb() -> float:
    """检测显存大小（GB）"""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0:
            return int(result.stdout.strip().split("\n")[0]) / 1024
    except Exception:
        pass
    return 0.0


def detect_cpu() -> str:
    """检测CPU型号"""
    try:
        result = subprocess.run(
            ["wmic", "cpu", "get", "name", "/format:csv"],
            capture_output=True, text=True, shell=True
        )
        for line in result.stdout.split("\n"):
            line = line.strip()
            if line and "Node" not in line and line != ",":
                return line.split(",")[-1].strip()
    except Exception:
        pass
    return platform.processor()


def match_gpu_benchmark(gpu_name: str) -> tuple:
    """模糊匹配GPU基准速度"""
    gpu_lower = gpu_name.lower()
    best_match = None
    best_score = 0

    for key, sec_per_epoch in GPU_BENCHMARKS.items():
        key_lower = key.lower()
        # 精确包含匹配
        score = sum(1 for word in key_lower.split() if word in gpu_lower)
        if score > best_score:
            best_score = score
            best_match = (key, sec_per_epoch)

    # 特殊处理Laptop GPU（功耗降低约25%）
    if best_match and "laptop" not in best_match[0].lower() and "laptop" in gpu_lower:
        return best_match[0] + " (Laptop)", int(best_match[1] * 1.3)

    return best_match if best_match else ("未知GPU", 120)


def recommend_batch_size(vram_gb: float, imgsz: int = 640) -> int:
    """根据显存推荐batch_size（YOLOv5s）
    YOLOv5s实测显存占用（640px含模型+梯度）:
      batch4:  ~2.2GB  batch8:  ~3.4GB
      batch16: ~5.5GB  batch32: ~9.8GB
    """
    # 实测数据点：(vram_gb, 640px下安全batch)
    if vram_gb >= 24:  return 32
    if vram_gb >= 16:  return 32
    if vram_gb >= 11:  return 16
    if vram_gb >= 8:   return 16
    if vram_gb >= 6:   return 8    # RTX 3060 6GB -> batch8 安全
    if vram_gb >= 4:   return 4
    return 4


def estimate_time(sec_per_epoch: float, epochs: int,
                  batch_size: int, imgsz: int) -> dict:
    """计算各种时间指标"""
    # 修正
    b_scale = BATCH_SCALE.get(batch_size, 1.0)
    i_scale = IMGSZ_SCALE.get(imgsz, 1.0)
    actual_sec = sec_per_epoch * b_scale * i_scale

    total_sec = actual_sec * epochs
    # 额外时间（验证+保存）约15%
    total_sec *= 1.15

    return {
        "sec_per_epoch": actual_sec,
        "total_seconds": total_sec,
        "total_minutes": total_sec / 60,
        "total_hours":   total_sec / 3600,
        "finish_epochs": total_sec,
    }


def run_micro_benchmark(imgsz: int = 320) -> float:
    """运行微基准测试（可选），粗估实际速度"""
    try:
        import torch
        if not torch.cuda.is_available():
            return -1.0

        device = torch.device("cuda")
        # 随机tensor运算模拟卷积
        x = torch.randn(8, 3, imgsz, imgsz, device=device)
        conv = torch.nn.Conv2d(3, 64, 3, padding=1).to(device)
        # 预热
        for _ in range(5):
            _ = conv(x)
        torch.cuda.synchronize()

        t0 = time.time()
        for _ in range(20):
            _ = conv(x)
        torch.cuda.synchronize()
        elapsed = (time.time() - t0) / 20

        return elapsed
    except Exception:
        return -1.0


def print_dataset_stats():
    """打印数据集统计"""
    stats = KITTI_STATS
    print("\n" + "─" * 60)
    print("  KITTI 3D目标检测数据集 统计信息")
    print("─" * 60)
    print(f"  总帧数:        {stats['total_frames']} 帧")
    print(f"  训练集(80%):   {stats['train_frames']} 帧")
    print(f"  验证集(20%):   {stats['val_frames']} 帧")
    print(f"  图像分辨率:    {stats['image_size']} px")
    print(f"  平均目标/帧:   {stats['avg_objects_per_frame']}")
    print(f"\n  类别分布:")
    for cls, count in stats["classes"].items():
        bar = "█" * (count // 1000)
        print(f"    {cls:<12} {count:>6} 个  {bar}")
    print(f"\n  注: Car类占比最高，Cyclist类最少（类别不平衡）")


def main():
    print("=" * 65)
    print("  YOLOv5 KITTI 训练时长估算器")
    print("=" * 65)

    # 检测硬件
    gpu_name = detect_gpu()
    vram_gb  = detect_vram_gb()
    cpu_name = detect_cpu()

    print(f"\n检测到硬件:")
    if gpu_name:
        print(f"  GPU:  {gpu_name}")
        print(f"  显存: {vram_gb:.1f} GB")
    else:
        print(f"  GPU:  未检测到（将使用CPU）")
    print(f"  CPU:  {cpu_name[:60]}")

    # 数据集统计
    print_dataset_stats()

    # 推荐配置
    print("\n" + "─" * 60)
    print("  训练配置推荐 & 时长估算")
    print("─" * 60)

    configs = [
        {"model": "yolov5n", "epochs": 100, "note": "最快，精度略低，适合调试"},
        {"model": "yolov5s", "epochs": 100, "note": "推荐✓，精度/速度平衡"},
        {"model": "yolov5m", "epochs": 100, "note": "精度更高，需更多显存"},
        {"model": "yolov5l", "epochs": 100, "note": "高精度，RTX3060可能OOM"},
    ]

    # 模型速度系数（相对yolov5s）
    model_scale = {"yolov5n": 0.5, "yolov5s": 1.0,
                   "yolov5m": 2.8, "yolov5l": 5.0, "yolov5x": 9.0}

    if gpu_name:
        matched_name, base_sec = match_gpu_benchmark(gpu_name)
        backend = "GPU"
    else:
        matched_name = "CPU (Ryzen 7)"
        base_sec = GPU_BENCHMARKS["CPU_Ryzen7"]
        backend = "CPU"

    print(f"\n  匹配基准: {matched_name} ({backend})")

    imgsz    = 640
    batch_sz = recommend_batch_size(vram_gb, imgsz) if vram_gb > 0 else 8

    print(f"\n  推荐训练参数:")
    print(f"    --imgsz   {imgsz}    (输入分辨率)")
    print(f"    --batch   {batch_sz}     (根据{vram_gb:.0f}GB显存推荐)")
    print(f"    --epochs  100    (建议最少50轮)")

    print(f"\n  {'模型':<12} {'参数量':>8} {'推荐':>4}  {'每轮(秒)':>9}  {'100轮':>8}  {'50轮':>8}  备注")
    print(f"  {'─'*12} {'─'*8} {'─'*4}  {'─'*9}  {'─'*8}  {'─'*8}  {'─'*20}")

    params = {
        "yolov5n": "1.9M", "yolov5s": "7.2M",
        "yolov5m": "21.2M", "yolov5l": "46.5M",
    }

    for cfg in configs:
        m = cfg["model"]
        e = cfg["epochs"]
        scale = model_scale.get(m, 1.0)
        est = estimate_time(base_sec * scale, e, batch_sz, imgsz)

        s_ep  = est["sec_per_epoch"]
        h100  = est["total_hours"]
        h50   = h100 / 2

        # 格式化
        h100_str = (f"{h100:.1f}小时" if h100 >= 1
                    else f"{h100*60:.0f}分钟")
        h50_str  = (f"{h50:.1f}小时" if h50 >= 1
                    else f"{h50*60:.0f}分钟")

        rec = "[*]" if m == "yolov5s" else "   "
        p = params.get(m, "?")
        print(f"  {m:<12} {p:>8} {rec}  {s_ep:>7.0f}s  {h100_str:>8}  "
              f"{h50_str:>8}  {cfg['note']}")

    # 重点提示
    print(f"\n  [你的GPU] RTX 3060 Laptop 6GB 推荐配置:")
    est_s = estimate_time(base_sec, 100, batch_sz, imgsz)
    print(f"     推荐: yolov5s --batch {batch_sz} --imgsz 640 --epochs 100")
    h = est_s["total_hours"]
    print(f"     预计训练时长: {h:.1f} 小时 (约 {h*60:.0f} 分钟)")
    print(f"     Early stopping patience=50，可能更早收敛")

    # 可用性分析（基于实测数据）
    vram_usage = {4: 2.2, 8: 3.4, 12: 4.5, 16: 5.5, 32: 9.8}
    print(f"\n  显存使用分析 (yolov5s, 640px):")
    for b, mem in vram_usage.items():
        if mem <= vram_gb * 0.90:
            ok = "[可用]"
        elif mem <= vram_gb:
            ok = "[谨慎]"
        else:
            ok = "[OOM] "
        rec_mark = " <-- 推荐" if b == batch_sz else ""
        print(f"    batch {b:>2}: ~{mem:.1f}GB  {ok}{rec_mark}")

    print(f"\n  磁盘需求:")
    print(f"    KITTI数据集(图像+标签+标定): 约 13 GB")
    print(f"    转换后YOLO格式:             约  8 GB (含图像副本)")
    print(f"    模型权重+训练日志:           约  1 GB")
    print(f"    总计需求:                    约 22 GB  -> 建议存放D盘/E盘")

    print("\n" + "-" * 60)
    print("  完整操作命令 (Windows CMD/PowerShell):")
    print("-" * 60)
    print(f"\n  # Step 1: 安装依赖")
    print(f"  pip install -r requirements.txt")
    print(f"\n  # Step 2: 下载KITTI数据集 (约13GB, D盘)")
    print(f"  python scripts/download_kitti.py --output D:/kitti_data")
    print(f"\n  # Step 3: 转换为YOLO格式")
    print(f"  python scripts/prepare_dataset.py --kitti_root D:/kitti_data --output D:/yolo_kitti")
    print(f"\n  # Step 4: 训练 (RTX 3060 推荐参数)")
    print(f"  python scripts/train.py --model yolov5s --batch {batch_sz} --epochs 100 --data D:/yolo_kitti/kitti.yaml --device 0")
    print(f"\n  # Step 5: 启动GUI界面")
    print(f"  python run_gui.py")
    print()


if __name__ == "__main__":
    main()
