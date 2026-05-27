# KITTI 3D 检测 多模型完整对比报告

生成时间: 2026-05-18 00:07:57
包含模型: yolo11s, yolov5mu, yolov5su, yolov8s_smoke

> ⚠️ **注意**: yolov8s_smoke 为烟雾测试（小样本评估），数字仅供参考，不建议直接写入论文。

## 一、AP_2D 横向对比

### Car

| Model | Easy | Moderate | Hard |
|---|---|---|---|
| yolo11s | 96.80 | 96.72 | 91.53 |
| yolov5mu | 96.35 | 96.77 | 94.09 |
| yolov5su | 96.81 | 96.74 | 91.58 |
| yolov8s_smoke | 97.41 | 96.98 | 89.13 |

### Pedestrian

| Model | Easy | Moderate | Hard |
|---|---|---|---|
| yolo11s | 94.39 | 86.22 | 79.14 |
| yolov5mu | 95.16 | 87.57 | 82.58 |
| yolov5su | 93.07 | 85.20 | 79.95 |
| yolov8s_smoke | 97.50 | 96.43 | 89.66 |

### Cyclist

| Model | Easy | Moderate | Hard |
|---|---|---|---|
| yolo11s | 95.49 | 89.90 | 87.21 |
| yolov5mu | 96.45 | 93.60 | 91.32 |
| yolov5su | 96.04 | 92.30 | 89.87 |
| yolov8s_smoke | 97.50 | 97.50 | 97.50 |

## 二、AP_BEV / AP_3D（单目方案预期接近 0）

### Car AP_BEV

| Model | Easy | Moderate | Hard |
|---|---|---|---|
| yolo11s | 0.00 | 0.00 | 0.00 |
| yolov5mu | 0.00 | 0.00 | 0.00 |
| yolov5su | 0.00 | 0.00 | 0.00 |
| yolov8s_smoke | 0.00 | 0.00 | 0.00 |

### Pedestrian AP_BEV

| Model | Easy | Moderate | Hard |
|---|---|---|---|
| yolo11s | 0.73 | 0.76 | 0.56 |
| yolov5mu | 0.83 | 0.63 | 0.56 |
| yolov5su | 0.89 | 0.85 | 0.60 |
| yolov8s_smoke | 3.75 | 3.75 | 2.50 |

### Car AP_3D

| Model | Easy | Moderate | Hard |
|---|---|---|---|
| yolo11s | 0.00 | 0.00 | 0.00 |
| yolov5mu | 0.00 | 0.00 | 0.00 |
| yolov5su | 0.00 | 0.00 | 0.00 |
| yolov8s_smoke | 0.00 | 0.00 | 0.00 |

### Pedestrian AP_3D

| Model | Easy | Moderate | Hard |
|---|---|---|---|
| yolo11s | 0.41 | 0.39 | 0.37 |
| yolov5mu | 0.48 | 0.43 | 0.38 |
| yolov5su | 0.74 | 0.51 | 0.49 |
| yolov8s_smoke | 3.75 | 3.75 | 2.50 |

## 三、全量详细结果

| Model | Class | Metric | Easy | Moderate | Hard |
|---|---|---|---|---|---|
| yolo11s | Car | AP_2D | 96.80 | 96.72 | 91.53 |
| yolo11s | Car | AP_BEV | 0.00 | 0.00 | 0.00 |
| yolo11s | Car | AP_3D | 0.00 | 0.00 | 0.00 |
| yolo11s | Pedestrian | AP_2D | 94.39 | 86.22 | 79.14 |
| yolo11s | Pedestrian | AP_BEV | 0.73 | 0.76 | 0.56 |
| yolo11s | Pedestrian | AP_3D | 0.41 | 0.39 | 0.37 |
| yolo11s | Cyclist | AP_2D | 95.49 | 89.90 | 87.21 |
| yolo11s | Cyclist | AP_BEV | 0.00 | 0.00 | 0.00 |
| yolo11s | Cyclist | AP_3D | 0.00 | 0.00 | 0.00 |
| yolov5mu | Car | AP_2D | 96.35 | 96.77 | 94.09 |
| yolov5mu | Car | AP_BEV | 0.00 | 0.00 | 0.00 |
| yolov5mu | Car | AP_3D | 0.00 | 0.00 | 0.00 |
| yolov5mu | Pedestrian | AP_2D | 95.16 | 87.57 | 82.58 |
| yolov5mu | Pedestrian | AP_BEV | 0.83 | 0.63 | 0.56 |
| yolov5mu | Pedestrian | AP_3D | 0.48 | 0.43 | 0.38 |
| yolov5mu | Cyclist | AP_2D | 96.45 | 93.60 | 91.32 |
| yolov5mu | Cyclist | AP_BEV | 0.00 | 0.00 | 0.00 |
| yolov5mu | Cyclist | AP_3D | 0.00 | 0.00 | 0.00 |
| yolov5su | Car | AP_2D | 96.81 | 96.74 | 91.58 |
| yolov5su | Car | AP_BEV | 0.00 | 0.00 | 0.00 |
| yolov5su | Car | AP_3D | 0.00 | 0.00 | 0.00 |
| yolov5su | Pedestrian | AP_2D | 93.07 | 85.20 | 79.95 |
| yolov5su | Pedestrian | AP_BEV | 0.89 | 0.85 | 0.60 |
| yolov5su | Pedestrian | AP_3D | 0.74 | 0.51 | 0.49 |
| yolov5su | Cyclist | AP_2D | 96.04 | 92.30 | 89.87 |
| yolov5su | Cyclist | AP_BEV | 0.00 | 0.00 | 0.00 |
| yolov5su | Cyclist | AP_3D | 0.00 | 0.00 | 0.00 |
| yolov8s_smoke | Car | AP_2D | 97.41 | 96.98 | 89.13 |
| yolov8s_smoke | Car | AP_BEV | 0.00 | 0.00 | 0.00 |
| yolov8s_smoke | Car | AP_3D | 0.00 | 0.00 | 0.00 |
| yolov8s_smoke | Pedestrian | AP_2D | 97.50 | 96.43 | 89.66 |
| yolov8s_smoke | Pedestrian | AP_BEV | 3.75 | 3.75 | 2.50 |
| yolov8s_smoke | Pedestrian | AP_3D | 3.75 | 3.75 | 2.50 |
| yolov8s_smoke | Cyclist | AP_2D | 97.50 | 97.50 | 97.50 |
| yolov8s_smoke | Cyclist | AP_BEV | 0.00 | 0.00 | 0.00 |
| yolov8s_smoke | Cyclist | AP_3D | 0.00 | 0.00 | 0.00 |
