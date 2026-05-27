@echo off
REM ============================================================
REM  KITTI 3D 检测 一键训练 + 评估 (Windows)
REM ------------------------------------------------------------
REM  覆盖一级方案改进点：
REM    1) 模型升级到 m 规格 (yolov5mu / yolov8m / yolo11m)
REM    2) 训练加长到 150 epoch + cos_lr + close_mosaic 15
REM    3) 评估接 KITTI 官方 AP_2D / AP_BEV / AP_3D (R40)
REM    4) 朝向用 Deep3DBox MultiBin 启发式 (utils/orientation.py)
REM
REM  默认对比三模型；如只跑一个：run_all.bat yolov8m
REM  如已训练好只想评估：run_all.bat --skip-train
REM ============================================================
setlocal

cd /d %~dp0

if "%~1"=="" (
    python run_pipeline.py
) else (
    python run_pipeline.py %*
)

if errorlevel 1 (
    echo.
    echo [错误] 流水线失败，请查看上方日志
    exit /b 1
)

echo.
echo [完成] 查看汇总报告: runs\pipeline\summary.md
endlocal
