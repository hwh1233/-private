#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对照实验脚本：批量跑不同参数组合的重建，并汇总对比表（论文实验章节用）。

变量示例：相机模型 SIMPLE_RADIAL / OPENCV；网格简化比例 0.05 / 0.1 / 0.2。
每个组合在独立 workspace 中运行，结束后自动生成 markdown 对比表。
用法:
    python scripts/run_experiments.py --image_path data/xxx/images \
        --base workspace/exp --camera_models SIMPLE_RADIAL,OPENCV \
        --ratios 0.05,0.1,0.2 [--dry_run]

设计要点：本脚本不重复实现任何重建逻辑，只做"参数网格 × 子进程调度"——
每组参数起一次 2reconstruct.py（完整流水线）+ 一次 3evaluate_model.py
（指标采集），互不干扰、断点可查；--dry_run 先打印全部命令确认无误再实跑。
"""
import argparse
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))  # scripts 目录，用于定位兄弟脚本
PY = sys.executable  # 用当前解释器（同一环境/同一虚拟环境）跑子进程，避免 python 版本漂移


def main():
    ap = argparse.ArgumentParser(description="参数对照实验")
    ap.add_argument("--image_path", required=True)
    ap.add_argument("--base", required=True, help="实验根目录")
    # 逗号分隔的候选值列表，两者做笛卡尔积形成参数网格
    ap.add_argument("--camera_models", default="SIMPLE_RADIAL")
    ap.add_argument("--ratios", default="0.1")
    ap.add_argument("--dry_run", action="store_true", help="只打印命令不执行")
    args = ap.parse_args()

    # 参数全组合：如 2 个相机模型 × 3 个简化比例 = 6 组实验
    combos = [(cm, r) for cm in args.camera_models.split(",")
              for r in args.ratios.split(",")]
    report_rows = []  # (相机模型, 比例, 评估报告路径)，供最后汇总
    for cm, ratio in combos:
        # 每组一个独立子目录，命名 相机模型_简化比例，天然隔离中间产物
        ws = os.path.join(args.base, f"{cm}_{ratio}")
        cmd = [PY, os.path.join(HERE, "2reconstruct.py"),
               "--image_path", args.image_path, "--workspace", ws,
               "--camera_model", cm, "--target_face_ratio", ratio]
        print("\n" + "=" * 70 + f"\n实验: camera={cm} ratio={ratio}\n$ {' '.join(cmd)}\n" + "=" * 70)
        if args.dry_run:
            continue  # 预演模式：只看不跑（重建一组可能要几小时，先核对命令很值）
        # 完整重建；check=True -> 任何一步失败立即抛出，中断整个实验批次
        subprocess.run(cmd, check=True)
        # 重建成功后立刻评估，报告写进该组自己的 workspace，便于逐组查阅
        ev = os.path.join(ws, "evaluate.md")
        subprocess.run([PY, os.path.join(HERE, "3evaluate_model.py"),
                        "--workspace", ws, "--out", ev], check=True)
        report_rows.append((cm, ratio, ev))

    if args.dry_run:
        print("\n[dry_run] 共", len(combos), "组实验，未执行。")
        return

    # 汇总索引表：只列关键参数与各自报告的路径，具体指标看各组的 evaluate.md
    out = os.path.join(args.base, "experiments_report.md")
    os.makedirs(args.base, exist_ok=True)
    lines = ["# 对照实验汇总", "", "| 相机模型 | 简化比例 | 评估报告 |", "|---|---|---|"]
    lines += [f"| {cm} | {r} | {p} |" for cm, r, p in report_rows]
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n汇总报告:", out)


if __name__ == "__main__":
    main()
