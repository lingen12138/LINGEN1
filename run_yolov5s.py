"""
YOLOv5s 一键训练 + 推理 + 评估脚本（Python 版）
- 与 YOLOv5m 共用相同超参数保证对比公平
- 自动生成日志文件到 runs/pipeline/logs/yolov5s_<timestamp>.log
- 训练完成后会调用 batch_predict + evaluate（由 run_pipeline.py 内部串联）
"""
import os
import sys
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(r'E:\code\kitti_yolov5_3d')
PYTHON = r'F:\anaconda\python.exe'

LOG_DIR = ROOT / 'runs' / 'pipeline' / 'logs'
LOG_DIR.mkdir(parents=True, exist_ok=True)
ts = datetime.now().strftime('%Y%m%d_%H%M%S')
LOG_PATH = LOG_DIR / f'yolov5s_{ts}.log'

CMD = [
    PYTHON, str(ROOT / 'run_pipeline.py'),
    '--models', 'yolov5su',
    '--epochs', '100',
    '--batch', '16',
    '--imgsz', '512',
    '--workers', '8',
    '--cache', 'ram',
]


def main():
    print('=' * 70)
    print('YOLOv5s 一键训练-推理-评估流水线')
    print('=' * 70)
    print(f'工作目录:    {ROOT}')
    print(f'Python:      {PYTHON}')
    print(f'日志文件:    {LOG_PATH}')
    print(f'命令:        {" ".join(CMD)}')
    print(f'开始时间:    {datetime.now():%Y-%m-%d %H:%M:%S}')
    print('=' * 70 + '\n')

    t0 = time.time()
    # 同时把输出写入控制台和日志文件
    with open(LOG_PATH, 'w', encoding='utf-8') as logf:
        proc = subprocess.Popen(
            CMD, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding='utf-8', errors='replace', bufsize=1,
        )
        for line in proc.stdout:
            print(line, end='')
            logf.write(line)
            logf.flush()
        rc = proc.wait()

    dur = time.time() - t0
    print('\n' + '=' * 70)
    print(f'结束时间:    {datetime.now():%Y-%m-%d %H:%M:%S}')
    print(f'总耗时:      {dur / 3600:.2f} 小时 ({dur:.0f} 秒)')
    print(f'退出码:      {rc}')

    if rc == 0:
        print(f'\n[完成] YOLOv5s 全流程成功')
        print(f'  权重:        runs/detect/runs/train/yolov5su/weights/best.pt')
        print(f'  预测 label:  runs/pipeline/predictions/yolov5su/')
        print(f'  评估 CSV:    runs/pipeline/evaluations/yolov5su.csv')
        print(f'  汇总报告:    runs/pipeline/summary.md')
        print(f'  完整日志:    {LOG_PATH}')
    else:
        print(f'\n[错误] 流水线失败，详见日志: {LOG_PATH}')

    sys.exit(rc)


if __name__ == '__main__':
    main()
