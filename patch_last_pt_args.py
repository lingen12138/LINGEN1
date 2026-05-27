"""
就地修改 last.pt 里存的 train_args，让 Ultralytics resume 时用新的 cache/workers。

原因：Ultralytics 的 resume=True 会从 last.pt 内部读取 train_args，
覆盖 args.yaml 和 model.train() 传入的 kwargs。所以必须直接改 checkpoint。
"""
import torch
from pathlib import Path

LAST = Path(__file__).resolve().parent / "runs" / "train" / "yolov5su-2" / "weights" / "last.pt"
BACKUP = LAST.with_suffix(".pt.bak")

print(f"[patch] 加载: {LAST}")
ckpt = torch.load(str(LAST), map_location="cpu", weights_only=False)
print(f"[patch] checkpoint keys: {list(ckpt.keys())}")

# Ultralytics 把训练参数挂在 ckpt['train_args']（dict）
train_args = ckpt.get("train_args")
if train_args is None:
    raise SystemExit("[patch] 未找到 train_args，结构异常")

print(f"[patch] 修改前: cache={train_args.get('cache')}, workers={train_args.get('workers')}")
train_args["cache"] = False
train_args["workers"] = 2
print(f"[patch] 修改后: cache={train_args.get('cache')}, workers={train_args.get('workers')}")

# 先备份
if not BACKUP.exists():
    import shutil
    shutil.copy2(LAST, BACKUP)
    print(f"[patch] 备份: {BACKUP}")

torch.save(ckpt, str(LAST))
print(f"[patch] 写回完成: {LAST}")
