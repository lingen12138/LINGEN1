"""
KITTI 3D目标检测数据集下载脚本
自动下载: 训练图像、标签、标定文件
下载源: KITTI官方 AWS S3

用法: python scripts/download_kitti.py --output D:/kitti_data
"""

import os
import sys
import argparse
import zipfile
import hashlib
import time
import urllib.request
from pathlib import Path


# KITTI官方下载链接
KITTI_FILES = [
    {
        "name":  "训练图像 (左彩色, 约12GB)",
        "url":   "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_image_2.zip",
        "file":  "data_object_image_2.zip",
        "size":  "~12 GB",
        "required": True,
    },
    {
        "name":  "标签文件 (约5MB)",
        "url":   "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_label_2.zip",
        "file":  "data_object_label_2.zip",
        "size":  "~5 MB",
        "required": True,
    },
    {
        "name":  "相机标定 (约16MB)",
        "url":   "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_calib.zip",
        "file":  "data_object_calib.zip",
        "size":  "~16 MB",
        "required": True,
    },
    {
        "name":  "激光雷达点云 (可选, 约29GB)",
        "url":   "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_velodyne.zip",
        "file":  "data_object_velodyne.zip",
        "size":  "~29 GB",
        "required": False,
    },
]


class DownloadProgressBar:
    """下载进度条"""
    def __init__(self, filename: str, total: int = 0):
        self.filename = filename
        self.total = total
        self.downloaded = 0
        self.start_time = time.time()
        self.last_print = 0

    def update(self, block_count: int, block_size: int, total_size: int):
        self.downloaded = block_count * block_size
        self.total = total_size

        now = time.time()
        if now - self.last_print < 0.5 and self.downloaded < self.total:
            return
        self.last_print = now

        elapsed = max(now - self.start_time, 1e-8)
        speed = self.downloaded / elapsed / 1024 / 1024  # MB/s
        dl_mb = self.downloaded / 1024 / 1024
        total_mb = self.total / 1024 / 1024 if self.total > 0 else 0

        if self.total > 0:
            pct = min(100, self.downloaded / self.total * 100)
            eta = (self.total - self.downloaded) / max(speed * 1024 * 1024, 1)
            eta_str = f"剩余 {int(eta//60)}分{int(eta%60)}秒"
            bar_len = 30
            filled = int(bar_len * pct / 100)
            bar = "█" * filled + "░" * (bar_len - filled)
            print(f"\r  [{bar}] {pct:5.1f}%  "
                  f"{dl_mb:7.1f}/{total_mb:.1f}MB  "
                  f"{speed:5.1f}MB/s  {eta_str}    ",
                  end="", flush=True)
        else:
            print(f"\r  已下载: {dl_mb:.1f}MB  速度: {speed:.1f}MB/s    ",
                  end="", flush=True)


def download_file(url: str, save_path: str) -> bool:
    """下载单个文件，支持断点续传"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # 检查是否已下载
    if os.path.exists(save_path):
        size = os.path.getsize(save_path)
        if size > 1024 * 1024:  # > 1MB 认为已下载
            print(f"  文件已存在，跳过: {os.path.basename(save_path)} ({size//1024//1024}MB)")
            return True

    tmp_path = save_path + ".tmp"
    start_byte = 0

    # 断点续传：检查临时文件
    if os.path.exists(tmp_path):
        start_byte = os.path.getsize(tmp_path)
        if start_byte > 0:
            print(f"  检测到未完成下载，从 {start_byte//1024//1024}MB 处续传...")

    try:
        req = urllib.request.Request(url)
        if start_byte > 0:
            req.add_header("Range", f"bytes={start_byte}-")

        fname = os.path.basename(save_path)
        progress = DownloadProgressBar(fname)

        with urllib.request.urlopen(req, timeout=60) as response:
            total = int(response.headers.get("Content-Length", 0)) + start_byte
            progress.total = total
            progress.downloaded = start_byte

            mode = "ab" if start_byte > 0 else "wb"
            with open(tmp_path, mode) as f:
                block_size = 8192 * 8  # 64KB
                block_count = start_byte // block_size
                while True:
                    chunk = response.read(block_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    block_count += 1
                    progress.update(block_count, block_size, total)

        print()  # 换行
        os.rename(tmp_path, save_path)
        return True

    except KeyboardInterrupt:
        print("\n  [中断] 下载已中断，临时文件已保留，下次运行可续传")
        return False
    except Exception as e:
        print(f"\n  [错误] 下载失败: {e}")
        return False


def extract_zip(zip_path: str, extract_to: str) -> bool:
    """解压ZIP文件"""
    print(f"  解压中: {os.path.basename(zip_path)} → {extract_to}")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            total = len(zf.namelist())
            for i, member in enumerate(zf.namelist()):
                zf.extract(member, extract_to)
                if i % 500 == 0 or i == total - 1:
                    print(f"\r  解压进度: {i+1}/{total} ({(i+1)/total*100:.0f}%)    ",
                          end="", flush=True)
        print()
        return True
    except Exception as e:
        print(f"\n  [错误] 解压失败: {e}")
        return False


def setup_symlink(kitti_root: str, project_root: str):
    """在项目data目录创建指向实际数据的链接/配置"""
    cfg_path = os.path.join(project_root, "configs", "default.yaml")
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            content = f.read()
        # 更新数据集路径
        import re
        content = re.sub(
            r'root: "[^"]*"',
            f'root: "{kitti_root.replace(chr(92), "/")}"',
            content
        )
        with open(cfg_path, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"  配置已更新: {cfg_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="KITTI数据集下载工具")
    parser.add_argument("--output", type=str, default="D:/kitti_data",
                        help="下载保存目录（建议D盘，需约15GB空间）")
    parser.add_argument("--no_lidar", action="store_true", default=True,
                        help="不下载激光雷达点云（节省29GB）")
    parser.add_argument("--extract", action="store_true", default=True,
                        help="下载完成后自动解压")
    parser.add_argument("--skip_download", action="store_true",
                        help="跳过下载，只做解压和配置")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = os.path.abspath(args.output)

    print("=" * 65)
    print("  KITTI 3D目标检测数据集 下载工具")
    print("=" * 65)
    print(f"保存目录: {output_dir}")

    import shutil
    try:
        _, _, free = shutil.disk_usage(output_dir[:3])
        free_gb = free // 1024 ** 3
        print(f"可用空间: {free_gb} GB")
        if free_gb < 13:
            print(f"[警告] 磁盘空间可能不足！训练图像约12GB，建议至少15GB空闲")
    except Exception:
        pass

    print()
    print("将下载以下文件（不含激光雷达）:")
    required_files = [f for f in KITTI_FILES
                      if f["required"] and not (args.no_lidar and "激光" in f["name"])]
    for f in required_files:
        print(f"  - {f['name']}  {f['size']}")
    print()

    zip_dir = os.path.join(output_dir, "zips")
    os.makedirs(zip_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    success_count = 0

    for file_info in required_files:
        print(f"\n[{success_count+1}/{len(required_files)}] {file_info['name']}")
        zip_path = os.path.join(zip_dir, file_info["file"])

        if not args.skip_download:
            ok = download_file(file_info["url"], zip_path)
            if not ok:
                print(f"  跳过: {file_info['name']}")
                continue
        else:
            if not os.path.exists(zip_path):
                print(f"  ZIP不存在，跳过: {zip_path}")
                continue

        if args.extract and os.path.exists(zip_path):
            extract_zip(zip_path, output_dir)

        success_count += 1

    print("\n" + "=" * 65)

    # 验证目录结构
    expected_dirs = [
        os.path.join(output_dir, "training", "image_2"),
        os.path.join(output_dir, "training", "label_2"),
        os.path.join(output_dir, "training", "calib"),
    ]
    print("\n验证数据集结构:")
    all_ok = True
    for d in expected_dirs:
        exists = os.path.exists(d)
        count = len(os.listdir(d)) if exists else 0
        status = f"✓ {count}个文件" if exists else "✗ 未找到"
        print(f"  {status}  {d}")
        if not exists:
            all_ok = False

    if all_ok:
        print("\n[完成] 数据集下载并验证成功！")
        # 更新项目配置
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        setup_symlink(output_dir, project_root)
        print("\n下一步执行:")
        print(f"  python scripts/prepare_dataset.py --kitti_root {output_dir} --output D:/yolo_kitti")
    else:
        print("\n[注意] 部分文件未找到，请检查下载是否完整")
        print("KITTI解压后结构应为:")
        print(f"  {output_dir}/")
        print("  ├── training/")
        print("  │   ├── image_2/   (*.png 图像)")
        print("  │   ├── label_2/   (*.txt 标签)")
        print("  │   └── calib/     (*.txt 标定)")
        print("  └── testing/")
        print("      └── image_2/")


if __name__ == "__main__":
    main()
