@echo off
title YOLOv5 3D Detection System

cd /d "%~dp0"

echo ============================================================
echo  YOLOv5 3D Object Detection - Setup ^& Run
echo ============================================================
echo.

:: Find python - try common Anaconda locations first
set PYTHON=
if exist "F:\anaconda\python.exe"         set PYTHON=F:\anaconda\python.exe
if exist "F:\python\python.exe"           if not defined PYTHON set PYTHON=F:\python\python.exe
if exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" if not defined PYTHON set PYTHON=%LOCALAPPDATA%\Programs\Python\Python313\python.exe

:: Fallback to PATH python
if not defined PYTHON (
    python --version >nul 2>&1
    if %errorlevel%==0 set PYTHON=python
)

if not defined PYTHON (
    echo [ERROR] Python not found. Please install Anaconda or Python 3.8+
    echo         and add it to system PATH.
    pause
    exit /b 1
)

echo [1/3] Python found: %PYTHON%
"%PYTHON%" --version

echo.
echo [2/3] Checking dependencies...
"%PYTHON%" -c "import PyQt5, cv2, numpy" >nul 2>&1
if %errorlevel% neq 0 (
    echo Installing dependencies...
    "%PYTHON%" -m pip install PyQt5 opencv-python numpy scipy tqdm seaborn pandas --quiet
)
echo Dependencies OK

echo.
echo [3/4] Checking dataset...
if exist "E:\yolo_kitti\kitti.yaml" goto :dataset_ok

set KITTI_ROOT=
if exist "data\kitti\training\image_2" set KITTI_ROOT=data/kitti
if not defined KITTI_ROOT if exist "D:\kitti_data\training\image_2" set KITTI_ROOT=D:/kitti_data
if not defined KITTI_ROOT (
    echo [ERROR] KITTI raw data not found.
    echo Please place KITTI data at D:\kitti_data\ or data\kitti\
    pause
    exit /b 1
)
echo KITTI data found at: %KITTI_ROOT%
echo Converting KITTI to YOLO format...
if not exist "E:\yolo_kitti" mkdir "E:\yolo_kitti"
"%PYTHON%" scripts/prepare_dataset.py --kitti_root %KITTI_ROOT% --output E:/yolo_kitti --train_ratio 0.8
if %errorlevel% neq 0 (
    echo [ERROR] Dataset conversion failed.
    pause
    exit /b 1
)
echo Dataset conversion complete.

:dataset_ok
echo Dataset OK

echo.
echo [4/4] Starting GPU training...
"%PYTHON%" scripts/train.py ^
    --device 0 ^
    --model yolov5su ^
    --epochs 50 ^
    --batch 32 ^
    --imgsz 416 ^
    --patience 15 ^
    --save_period 10 ^
    --workers 4 ^
    --data E:/yolo_kitti/kitti.yaml ^
    --project E:/kitti_runs/train

echo.
echo Training finished. Press any key to exit.
pause
