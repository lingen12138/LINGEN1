# YOLOv5 3D自动驾驶目标检测系统

基于YOLOv5的KITTI数据集3D目标检测毕业设计，含PyQt5可视化界面。

---

## 项目结构

```
kitti_yolov5_3d/
├── configs/
│   └── default.yaml          # 系统配置
├── data/
│   ├── kitti.yaml            # 数据集配置
│   └── kitti/                # KITTI原始数据集（需手动下载）
│       └── training/
│           ├── image_2/      # 图像
│           ├── label_2/      # 标签
│           └── calib/        # 标定文件
├── gui/                      # PyQt5 GUI模块
│   ├── main_window.py        # 主窗口
│   ├── widgets/
│   │   ├── image_viewer.py   # 图像显示控件
│   │   ├── control_panel.py  # 控制面板
│   │   └── stats_panel.py    # 统计面板
│   ├── dialogs/
│   │   └── settings_dialog.py
│   └── utils/
│       └── worker.py         # 后台检测线程
├── scripts/
│   ├── prepare_dataset.py    # 数据集转换
│   ├── train.py              # 模型训练
│   ├── detect_3d.py          # 3D推理
│   └── evaluate.py           # 评估指标
├── utils/
│   ├── kitti_utils.py        # KITTI数据工具
│   ├── convert_kitti.py      # 格式转换
│   ├── box3d_utils.py        # 3D框操作
│   └── visualization.py      # 可视化
├── weights/                  # 模型权重
├── requirements.txt
├── run_gui.py                # GUI启动入口
└── README.md
```

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 下载KITTI数据集

从 [KITTI官网](http://www.cvlibs.net/datasets/kitti/eval_object.php) 下载：
- **Left color images** (image_2)
- **Training labels** (label_2)
- **Camera calibration** (calib)

解压到 `data/kitti/training/` 目录。

### 3. 数据集转换

```bash
python scripts/prepare_dataset.py \
    --kitti_root data/kitti \
    --output data/yolo_kitti \
    --classes Car Pedestrian Cyclist
```

### 4. 模型训练

```bash
python scripts/train.py \
    --model yolov5s \
    --data data/yolo_kitti/kitti.yaml \
    --epochs 100 \
    --batch 16 \
    --imgsz 640
```

训练完成后最佳权重自动保存到 `weights/best.pt`。

### 5. 3D目标检测推理

```bash
# 单张图像
python scripts/detect_3d.py \
    --source data/kitti/testing/image_2/000001.png \
    --weights weights/best.pt

# 整个目录
python scripts/detect_3d.py \
    --source data/kitti/testing/image_2/ \
    --weights weights/best.pt \
    --calib data/kitti/testing/calib/

# 视频文件
python scripts/detect_3d.py \
    --source test_video.mp4 \
    --weights weights/best.pt
```

### 6. 评估指标

```bash
python scripts/evaluate.py \
    --gt data/kitti/training/label_2 \
    --pred runs/detect/exp/labels
```

### 7. 启动GUI界面

```bash
python run_gui.py
```

---

## GUI使用说明

1. **加载模型**：点击左侧「浏览」选择 `.pt` 权重文件，点击「加载模型」
2. **打开输入**：支持图片（PNG/JPG）、视频（MP4/AVI）、实时摄像头
3. **调节参数**：置信度阈值、IoU阈值可实时调节
4. **开始检测**：点击「开始检测」运行3D目标检测
5. **查看结果**：
   - 中心区域：带2D+3D框的检测图
   - 下方：BEV鸟瞰图
   - 右侧：实时统计（FPS、目标数、深度分布）
6. **保存结果**：点击「保存结果」导出检测图像

---

## 3D检测原理

本系统采用**单目3D目标检测**方法：

1. **2D检测**：YOLOv5检测图像中的2D边界框
2. **深度估计**：利用类别先验尺寸和相机焦距估计目标深度
   ```
   depth = focal_y × H_real / pixel_height
   ```
3. **3D反投影**：利用相机内参将2D框反投影到3D空间
   ```
   X = (u - cx) × depth / fx
   Z = depth
   ```
4. **3D NMS**：对3D框做非极大值抑制

---

## 评估指标

| 指标 | 说明 |
|------|------|
| AP_2D (Easy) | 2D框IoU≥0.5，高度≥40px |
| AP_2D (Moderate) | 2D框IoU≥0.5，高度≥25px |
| AP_2D (Hard) | 2D框IoU≥0.5，所有目标 |
| mAP | 三类别Moderate AP均值 |

---

## 类别信息

| 类别 | ID | 平均尺寸 (H×W×L) |
|------|----|--------------------|
| Car | 0 | 1.56×1.63×3.88 m |
| Pedestrian | 1 | 1.73×0.66×0.84 m |
| Cyclist | 2 | 1.74×0.60×1.76 m |

---

## 技术栈

- **深度学习框架**：PyTorch
- **目标检测**：YOLOv5 (ultralytics)
- **数据集**：KITTI 3D Object Detection
- **GUI**：PyQt5
- **图像处理**：OpenCV
- **可视化**：matplotlib, seaborn

---

## 多版本 YOLO 横向对比

在 KITTI 验证集上对 YOLOv5s、YOLOv8s、YOLO11s 三个同规格小模型进行了完整训练与评测，详见 `runs/comparison/REPORT.md`：

| 模型 | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | FPS | 参数量 |
|:-----|--------:|------------:|---------:|------:|----:|------:|
| YOLOv5s | 89.61% | 63.03% | **92.23%** | 82.63% | 40.6 | **9.12M** |
| **YOLOv8s** | **90.39%** | **64.55%** | 91.03% | **84.51%** | **44.7** | 11.14M |
| YOLO11s | 89.53% | 63.24% | 89.94% | 82.75% | 37.6 | 9.43M |

**结论**：YOLOv8s 在 mAP@0.5、mAP@0.5:0.95、Recall、FPS 四项指标上均取得最优，是本项目推荐的主力模型。

### 训练曲线

- YOLOv5s：`runs/train/yolov5su/results.png`
- YOLOv8s：`runs/train/yolov8s/results.png`
- YOLO11s：`runs/train/yolo11s/results.png`

### 3D 检测可视化对比

`runs/comparison/visual_compare/` 下提供了 8 组场景的三模型并排对比图（不含在 GitHub 仓库中，请通过百度网盘下载完整工程查看）。

---

## 资源下载

由于训练权重和完整数据集体积较大，未直接放入 GitHub 仓库，请通过以下网盘链接获取：

| 资源 | 内容 | 体积 | 链接 |
|------|------|------|------|
| 完整代码包 | 源码 + 训练权重 .pt | ~700 MB | <!-- BAIDU_CODE_LINK --> 待补充 |
| KITTI 数据集 | YOLO 格式 images/labels | ~5.9 GB | <!-- BAIDU_DATA_LINK --> 待补充 |

仅需运行代码的话，从本仓库 clone 后下载权重包解压到 `weights/` 即可。

