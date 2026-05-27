# 多 YOLO 版本 3D 目标检测对比报告

> **生成时间：** 2026-05-15 05:34  
> **数据集：** KITTI Object Detection（Car / Pedestrian / Cyclist）  
> **评估指标：** mAP@0.5、mAP@0.5:0.95、Precision、Recall、FPS、参数量

---

## 一、综合性能对比

| 模型 | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | FPS | 参数量 |
|:-----|--------:|------------:|---------:|------:|----:|------:|
| YOLOv5s | 89.61% | 63.03% | 92.23% | 82.63% | 40.6 | 9.12M |
| YOLOv8s | 90.39% | 64.55% | 91.03% | 84.51% | 44.7 | 11.14M |
| YOLO11s | 89.53% | 63.24% | 89.94% | 82.75% | 37.6 | 9.43M |

---

## 二、KITTI 标准评估（AP，IoU ≥ 0.5）

> KITTI GT 数据不在配置路径，已跳过 KITTI AP 评估。
> 如需评估，请设置 `--kitti-gt` 参数指向正确的 label_2 目录。

---

## 三、性能对比图表

![对比图表](comparison_charts.png)

---

## 四、3D 检测结果示例

每张拼图从左到右依次为：YOLOv5s → YOLOv8s → YOLO11s

![对比图](comparison\visual_compare\000003_compare.jpg)

![对比图](comparison\visual_compare\000937_compare.jpg)

![对比图](comparison\visual_compare\001943_compare.jpg)

![对比图](comparison\visual_compare\002732_compare.jpg)

---

## 五、结论

综合 mAP@0.5 指标，**YOLOv8s** 精度最高（mAP@0.5 = 90.39%）。

| 评估维度 | 最优模型 | 数值 |
|:---------|:---------|-----:|
| 最高精度 | YOLOv8s | mAP@0.5 = 90.39% |
| 最快推理 | YOLOv8s | FPS = 44.7 |
| 最轻量  | YOLOv5s | 9.12M 参数 |

---
*由 `compare_models_pipeline.py` 自动生成，2026-05-15 05:34*