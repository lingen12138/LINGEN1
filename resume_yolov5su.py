"""
一次性续训脚本：从 runs/train/yolov5su-2/weights/last.pt 续训到 100 epoch。

背景：21:51 启动的 100 epoch 训练在 epoch 85 验证完毕、close_mosaic 重建
dataloader 时，因 cache=ram + workers=8 在 Windows spawn 模式下 pickle.load 爆内存。
已手动改 args.yaml: cache=false, workers=2，绕过该问题。

用法：
    python resume_yolov5su.py
"""
from pathlib import Path
from ultralytics import YOLO

LAST = Path(__file__).resolve().parent / "runs" / "train" / "yolov5su-2" / "weights" / "last.pt"

if __name__ == "__main__":
    if not LAST.exists():
        raise FileNotFoundError(LAST)
    print(f"[resume] 续训权重: {LAST}")
    model = YOLO(str(LAST))
    model.train(resume=True)
    print("[resume] 续训完成")
