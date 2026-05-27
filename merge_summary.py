"""
合并 runs/pipeline/evaluations/ 下所有干净评估 CSV，生成统一对比表。

- 跳过 *_relax*.csv（早期 relaxed-threshold 测试）
- 标注 *_smoke*.csv（小样本烟雾测试，结果可能不可靠）
- 输出 runs/pipeline/summary_full.md 和 summary_full.csv
"""
from __future__ import annotations
import csv, re, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EVAL_DIR = ROOT / "runs" / "pipeline" / "evaluations"
OUT_DIR  = ROOT / "runs" / "pipeline"

SKIP_PATTERN = re.compile(r"_relax")  # 跳过 _relax 变体


def load_eval(csv_path: Path):
    """读单个评估 csv，返回 [(Class, Metric, Easy, Moderate, Hard)]"""
    rows = []
    with open(csv_path, encoding="utf-8") as f:
        r = csv.reader(f)
        next(r)  # header
        for row in r:
            rows.append(row)
    return rows


def main():
    csvs = sorted(p for p in EVAL_DIR.glob("*.csv") if not SKIP_PATTERN.search(p.stem))
    if not csvs:
        print("[merge] 未找到任何评估 csv")
        return

    print(f"[merge] 发现 {len(csvs)} 个模型评估:")
    for p in csvs:
        print(f"  - {p.stem}")

    # 收集所有行
    all_rows = []
    smoke_models = []
    for p in csvs:
        model = p.stem
        if "smoke" in model:
            smoke_models.append(model)
        for row in load_eval(p):
            all_rows.append([model] + row)

    # 写完整 CSV
    full_csv = OUT_DIR / "summary_full.csv"
    with open(full_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Model", "Class", "Metric", "Easy", "Moderate", "Hard"])
        w.writerows(all_rows)
    print(f"[merge] 写出: {full_csv}")

    # 写 Markdown
    lines = [
        "# KITTI 3D 检测 多模型完整对比报告",
        "",
        f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"包含模型: {', '.join(p.stem for p in csvs)}",
        "",
    ]
    if smoke_models:
        lines += [
            f"> ⚠️ **注意**: {', '.join(smoke_models)} 为烟雾测试（小样本评估），数字仅供参考，"
            f"不建议直接写入论文。",
            "",
        ]

    # 表 1：2D AP 横向对比（按类别）
    lines += ["## 一、AP_2D 横向对比", ""]
    for cls in ["Car", "Pedestrian", "Cyclist"]:
        lines += [f"### {cls}", "",
                  "| Model | Easy | Moderate | Hard |",
                  "|---|---|---|---|"]
        for p in csvs:
            for row in load_eval(p):
                if row[0] == cls and row[1] == "AP_2D":
                    lines.append(f"| {p.stem} | {row[2]} | {row[3]} | {row[4]} |")
        lines.append("")

    # 表 2：3D / BEV
    lines += ["## 二、AP_BEV / AP_3D（单目方案预期接近 0）", ""]
    for metric in ["AP_BEV", "AP_3D"]:
        lines += [f"### Car {metric}", "",
                  "| Model | Easy | Moderate | Hard |",
                  "|---|---|---|---|"]
        for p in csvs:
            for row in load_eval(p):
                if row[0] == "Car" and row[1] == metric:
                    lines.append(f"| {p.stem} | {row[2]} | {row[3]} | {row[4]} |")
        lines.append("")
        lines += [f"### Pedestrian {metric}", "",
                  "| Model | Easy | Moderate | Hard |",
                  "|---|---|---|---|"]
        for p in csvs:
            for row in load_eval(p):
                if row[0] == "Pedestrian" and row[1] == metric:
                    lines.append(f"| {p.stem} | {row[2]} | {row[3]} | {row[4]} |")
        lines.append("")

    # 表 3：详细全量
    lines += ["## 三、全量详细结果", "",
              "| Model | Class | Metric | Easy | Moderate | Hard |",
              "|---|---|---|---|---|---|"]
    for row in all_rows:
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    full_md = OUT_DIR / "summary_full.md"
    full_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[merge] 写出: {full_md}")


if __name__ == "__main__":
    main()
