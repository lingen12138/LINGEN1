"""
用 PyTorch CUDA event 直接测 YOLO 模型的纯 forward 时间（GPU 时间，毫秒）。

对应论文表 4 中"模型前向"这一行。预处理/后处理用 Ultralytics 的 speed dict
取平均，3D 反投影用本仓库的相同逻辑估算。

用法:
    python benchmark_speed.py [path/to/best.pt] [--imgsz 512]
"""
from __future__ import annotations
import sys, time
import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
VAL_IMG = Path("E:/yolo_kitti/images/val")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", nargs="?",
                    default=str(ROOT / "weights" / "yolov5su_best.pt"))
    ap.add_argument("--imgsz", type=int, default=512)
    return ap.parse_args()


def cuda_time_forward(model, imgsz: int, n_warmup=30, n_bench=200):
    """用 CUDA event 测纯 forward 时间"""
    device = next(model.parameters()).device
    x = torch.randn(1, 3, imgsz, imgsz, device=device, dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(x)
        torch.cuda.synchronize()

        starts = [torch.cuda.Event(enable_timing=True) for _ in range(n_bench)]
        ends   = [torch.cuda.Event(enable_timing=True) for _ in range(n_bench)]
        for i in range(n_bench):
            starts[i].record()
            _ = model(x)
            ends[i].record()
        torch.cuda.synchronize()

    times = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    times.sort()
    # 去掉首尾 5% 极端值
    k = max(1, n_bench // 20)
    trimmed = times[k:-k]
    return sum(trimmed) / len(trimmed)


def ultralytics_speed(weights: str, imgsz: int, n_imgs=200, n_warmup=10):
    """跑 Ultralytics predict 取 preprocess/postprocess 平均（inference 由 cuda_time 给）"""
    yolo = YOLO(weights)
    imgs = sorted(VAL_IMG.glob("*.png"))[: n_warmup + n_imgs]
    pre, post = [], []
    n_det_total = 0
    for idx, r in enumerate(yolo.predict(
            source=[str(p) for p in imgs],
            stream=True, verbose=False,
            imgsz=imgsz, device=0)):
        if idx < n_warmup:
            continue
        pre.append(r.speed["preprocess"])
        post.append(r.speed["postprocess"])
        n_det_total += len(r.boxes) if r.boxes is not None else 0
    return (sum(pre) / len(pre), sum(post) / len(post),
            n_det_total / n_imgs, yolo.model)


def time_3d_reproj(avg_det_per_frame: float, n_iter=10000):
    """估算 N 个检测的 3D 反投影耗时（纯 CPU numpy 计算）"""
    import numpy as np
    fx, fy, cx, cy = 721.0, 721.0, 609.6, 172.9
    N = max(1, int(round(avg_det_per_frame)))

    # warmup
    xyxy = np.random.rand(N, 4) * 400
    for _ in range(100):
        ph = 1.5
        pixel_h = np.maximum(xyxy[:, 3] - xyxy[:, 1], 1.0)
        depth = fy * ph / pixel_h
        u = (xyxy[:, 0] + xyxy[:, 2]) / 2
        v = (xyxy[:, 1] + xyxy[:, 3]) / 2
        _ = (u - cx) * depth / fx
        _ = (v - cy) * depth / fy

    t0 = time.perf_counter()
    for _ in range(n_iter):
        ph = 1.5
        pixel_h = np.maximum(xyxy[:, 3] - xyxy[:, 1], 1.0)
        depth = fy * ph / pixel_h
        u = (xyxy[:, 0] + xyxy[:, 2]) / 2
        v = (xyxy[:, 1] + xyxy[:, 3]) / 2
        _ = (u - cx) * depth / fx
        _ = (v - cy) * depth / fy
    return (time.perf_counter() - t0) / n_iter * 1000.0


def main():
    args = parse_args()
    weights = Path(args.weights)
    print(f"[bench] 权重 : {weights}")
    print(f"[bench] imgsz: {args.imgsz}")

    # Step 1: Ultralytics 测 preprocess/postprocess
    print("[bench] 测预处理/NMS（Ultralytics）…")
    pre_ms, post_ms, avg_det, raw_model = ultralytics_speed(
        str(weights), args.imgsz)

    # Step 2: CUDA event 测纯 forward
    print("[bench] 测模型前向（CUDA event）…")
    inf_ms = cuda_time_forward(raw_model, args.imgsz)

    # Step 3: 3D 反投影
    print(f"[bench] 测 3D 反投影（平均 {avg_det:.1f} 检测/帧）…")
    t3d_ms = time_3d_reproj(avg_det)

    total = pre_ms + inf_ms + post_ms + t3d_ms
    fps_model = 1000.0 / (pre_ms + inf_ms + post_ms)
    fps_full  = 1000.0 / total

    print(f"\n========== {weights.stem} ==========")
    print(f"预处理         : {pre_ms:.2f} ms")
    print(f"模型前向       : {inf_ms:.2f} ms  (CUDA event)")
    print(f"后处理 (NMS)   : {post_ms:.2f} ms")
    print(f"单目 3D 反投影 : {t3d_ms:.2f} ms")
    print(f"单帧总耗时     : {total:.2f} ms")
    print(f"仅模型 FPS     : {fps_model:.0f}")
    print(f"含 3D FPS      : {fps_full:.0f}")


if __name__ == "__main__":
    main()
