@echo off
REM ============================================================
REM YOLOv5s 一键训练 + 推理 + 评估脚本
REM - 与 YOLOv5m 共用相同超参数，保证同代对比公平性
REM - 训练完成后自动执行 batch_predict + evaluate
REM ============================================================

cd /d E:\code\kitti_yolov5_3d
echo [v5s pipeline] 当前目录: %CD%
echo [v5s pipeline] 开始时间: %DATE% %TIME%
echo.

REM 同 v5m 的超参：150 epoch，batch=16，imgsz=640，SGD，cos_lr，patience=30
REM 如果显存有余，可把 --batch 提到 24 或 32 加快训练
F:\anaconda\python.exe run_pipeline.py ^
    --models yolov5su ^
    --epochs 150 ^
    --batch 16 ^
    --imgsz 640 ^
    --workers 8

set EXITCODE=%ERRORLEVEL%
echo.
echo [v5s pipeline] 结束时间: %DATE% %TIME%
echo [v5s pipeline] 退出码: %EXITCODE%

if %EXITCODE%==0 (
    echo.
    echo ============================================================
    echo [完成] YOLOv5s 训练-预测-评估全流程成功
    echo 权重:        runs\detect\runs\train\yolov5su\weights\best.pt
    echo 预测 label:  runs\pipeline\predictions\yolov5su\
    echo 评估 CSV:    runs\pipeline\evaluations\yolov5su.csv
    echo 汇总报告:    runs\pipeline\summary.md / summary.csv
    echo ============================================================
) else (
    echo.
    echo [错误] 流水线失败，请查看上方日志定位问题
)

pause
