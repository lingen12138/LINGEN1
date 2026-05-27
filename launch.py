"""
YOLOv5 3D目标检测系统 - 统一启动器
支持直接运行: python launch.py
也被 setup_and_run.bat 调用
"""

import sys
import os
import subprocess
import platform

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def run(cmd, **kwargs):
    return subprocess.run(cmd, **kwargs)


def check_deps() -> list[str]:
    missing = []
    for pkg, mod in [("PyQt5", "PyQt5"), ("opencv-python", "cv2"),
                     ("numpy", "numpy"), ("ultralytics", "ultralytics")]:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    return missing


def install_deps(missing: list[str]):
    print(f"正在安装缺少的依赖: {', '.join(missing)}")
    result = run([sys.executable, "-m", "pip", "install"] + missing + ["--quiet"])
    if result.returncode != 0:
        print("[警告] 部分依赖安装失败，可继续使用基本功能")
    else:
        print("依赖安装完成")


def show_hardware_info():
    try:
        from scripts.estimate_training import detect_gpu, detect_vram_gb
        gpu = detect_gpu()
        vram = detect_vram_gb()
        if gpu:
            print(f"  GPU: {gpu} ({vram:.0f}GB 显存)")
        else:
            print("  GPU: 未检测到 (将使用CPU训练)")
    except Exception:
        pass


def menu():
    print()
    print("=" * 60)
    print("  YOLOv5 3D 自动驾驶目标检测系统")
    print("=" * 60)
    print(f"  Python {sys.version.split()[0]}  |  {platform.system()} {platform.version()[:20]}")
    show_hardware_info()
    print()
    print("  请选择操作:")
    print("  [1] 启动 GUI 界面")
    print("  [2] 估算训练时长 (硬件检测)")
    print("  [3] 下载 KITTI 数据集 (~13GB 到 D 盘)")
    print("  [4] 转换数据集格式")
    print("  [5] 开始训练")
    print("  [0] 退出")
    print()


def start_gui():
    print("启动 GUI 界面...")
    try:
        from PyQt5.QtWidgets import QApplication
        from PyQt5.QtCore import Qt
        from PyQt5.QtGui import QFont
        from gui.main_window import MainWindow

        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
        app = QApplication(sys.argv)
        app.setFont(QFont("Microsoft YaHei", 9))
        window = MainWindow()
        window.show()
        window.stats_panel.add_log("系统启动成功")
        window.stats_panel.add_log("1. 点击「加载模型」选择 .pt 权重文件")
        window.stats_panel.add_log("2. 点击「打开图片/视频」选择输入")
        window.stats_panel.add_log("3. 点击「开始检测」运行3D目标检测")
        sys.exit(app.exec_())
    except ImportError as e:
        print(f"[错误] GUI 启动失败: {e}")
        print("请运行: pip install PyQt5")


def estimate_training():
    script = os.path.join(ROOT, "scripts", "estimate_training.py")
    run([sys.executable, script])


def download_kitti():
    out = input("请输入 KITTI 数据集保存路径 (直接回车使用 D:/kitti_data): ").strip()
    if not out:
        out = "D:/kitti_data"
    script = os.path.join(ROOT, "scripts", "download_kitti.py")
    run([sys.executable, script, "--output", out])


def convert_dataset():
    kitti = input("KITTI 原始数据路径 (直接回车使用 D:/kitti_data): ").strip() or "D:/kitti_data"
    out = input("输出路径 (直接回车使用 D:/yolo_kitti): ").strip() or "D:/yolo_kitti"
    script = os.path.join(ROOT, "scripts", "prepare_dataset.py")
    run([sys.executable, script, "--kitti_root", kitti, "--output", out])


def train():
    data = input("data.yaml 路径 (直接回车使用 D:/yolo_kitti/kitti.yaml): ").strip() or "D:/yolo_kitti/kitti.yaml"
    model = input("模型 (n/s/m/l, 直接回车用 s): ").strip() or "s"
    batch = input("batch size (直接回车用 4): ").strip() or "4"
    epochs = input("epochs (直接回车用 100): ").strip() or "100"
    script = os.path.join(ROOT, "scripts", "train.py")
    run([sys.executable, script,
         "--model", f"yolov5{model}",
         "--batch", batch,
         "--epochs", epochs,
         "--data", data,
         "--device", "cpu"])


def main():
    # 依赖检查（首次运行）
    missing = check_deps()
    if missing:
        print(f"检测到缺少依赖: {', '.join(missing)}")
        ans = input("是否自动安装? (y/n, 直接回车=y): ").strip().lower()
        if ans != "n":
            install_deps(missing)

    actions = {
        "1": start_gui,
        "2": estimate_training,
        "3": download_kitti,
        "4": convert_dataset,
        "5": train,
    }

    while True:
        menu()
        choice = input("请输入选项: ").strip()
        if choice == "0":
            print("退出")
            break
        action = actions.get(choice)
        if action:
            print()
            action()
            if choice == "1":
                break
            input("\n按 Enter 返回菜单...")
        else:
            print("无效选项，请重新输入")


if __name__ == "__main__":
    main()
