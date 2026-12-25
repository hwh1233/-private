#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""数据预处理脚本：检查照片质量并整理成标准数据集目录。

检查项：格式 / 分辨率 / EXIF焦距 / 清晰度(拉普拉斯方差) / 重复文件
用法:
    python scripts/prepare_dataset.py --src <照片目录> --dst data/<数据集名>/images \
        [--max_size 2000] [--min_blur 25] [--report 报告路径]

整体流程：
    1. 遍历源目录中的图片文件（按文件名排序，保证处理顺序稳定）；
    2. 对每张图片计算 MD5，跳过内容完全相同的重复照片；
    3. 读取分辨率、EXIF 焦距，并用拉普拉斯方差估计清晰度，模糊照片会被标记；
    4. 合格的图片统一转成 RGB JPEG、按需缩小长边，并按 img_001.jpg 这样的
       顺序编号写入目标目录（COLMAP 等重建工具对文件名不敏感，统一编号
       便于后续管理与引用）；
    5. 输出一份 Markdown 质量报告（终端打印 + 可选写文件）。
"""
import argparse  # 解析命令行参数
import hashlib   # 计算文件 MD5，用于检测重复照片
import os
import shutil    # 预留：文件复制/移动（当前版本通过重编码保存，未直接用到）
import sys

import numpy as np
from PIL import Image  # Pillow：读取图片尺寸、EXIF、格式转换与缩放

# 把标准输出强制切换为 UTF-8（Windows 控制台默认 GBK，直接打印中文/特殊字符
# 会抛 UnicodeEncodeError；errors="replace" 让无法编码的字符降级为 '?' 而不是崩溃）
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# 认可的图片扩展名（大小写不敏感，见下方 lower() 比较）
EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def laplacian_variance(gray: np.ndarray) -> float:
    """用 3x3 拉普拉斯算子估计清晰度：值越大越清晰（经验阈值 >25）。

    原理：拉普拉斯算子是二阶导数算子，对图像边缘/细节敏感。
    清晰图片高频成分多，卷积结果的方差大；模糊（失焦/抖动）图片
    边缘被平滑，方差显著变小。因此方差的绝对值没有物理意义，
    只在同一处理方式下相互比较才有意义。

    参数:
        gray: 单通道灰度图，二维 uint8 数组，形状 (H, W)
    返回:
        拉普拉斯响应的方差（float，越大越清晰）
    """
    # 提升为 float64，避免 uint8 减法时发生回绕（例如 0-4 会变成 252）
    g = gray.astype(np.float64)
    # 3x3 拉普拉斯核 [0 1 0; 1 -4 1; 0 1 0] 的向量化实现：
    # 中心像素乘 -4，加上上、下、左、右四个邻居。
    # 切片各裁掉一圈，结果比原图小 2 像素（不处理边界，等价于 mode='valid' 卷积）。
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1]
           + g[1:-1, :-2] + g[1:-1, 2:])
    return float(lap.var())  # 返回方差作为清晰度得分


def md5_of(path: str) -> str:
    """分块计算整个文件的 MD5 十六进制摘要，用作重复检测的指纹。

    以 1MB（1<<20 字节）为单位流式读取，避免把整张大图一次性读进内存；
    iter(lambda: f.read(...), b"") 会持续读取直到返回空字节串（文件读完）为止。
    """
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    # ---------------- 命令行参数 ----------------
    ap = argparse.ArgumentParser(description="照片数据预处理与质量检查")
    ap.add_argument("--src", required=True, help="原始照片目录")
    ap.add_argument("--dst", required=True, help="输出数据集目录(如 data/xxx/images)")
    ap.add_argument("--max_size", type=int, default=0, help="最长边上限(0=不缩放)")
    ap.add_argument("--min_blur", type=float, default=25.0, help="清晰度下限, 低于则标记为可疑")
    # 消融实验(7ablation.py)用：默认只"标记"模糊片仍入库；置 1 则直接剔除不入库
    ap.add_argument("--drop_blur", action="store_true", help="直接剔除疑似模糊照片")
    ap.add_argument("--report", default="", help="质量报告保存路径(md)")
    args = ap.parse_args()

    # 输出目录不存在则逐级创建；已存在不报错
    os.makedirs(args.dst, exist_ok=True)

    # 收集源目录下的图片文件名：
    #   - sorted() 保证按文件名排序，编号结果可复现；
    #   - 只取一层目录（不递归），并把扩展名统一转小写后再匹配。
    files = sorted(f for f in os.listdir(args.src)
                   if f.lower().endswith(EXTS))
    if not files:
        # sys.exit(字符串) 会把该字符串打印到 stderr 并以非零状态码退出，
        # 便于在批处理/脚本链中感知失败。
        sys.exit(f"目录中没有图片: {args.src}")

    # ---------------- 逐张检查并入库 ----------------
    # rows: 每张图片的检查结果行，最终渲染成 Markdown 表格
    #       元组字段 = (原文件名, 分辨率, EXIF焦距, 清晰度, 结论)
    # seen: {MD5指纹: 首个见到该内容的文件名}，用于指出重复文件与谁重复
    # idx:  已成功入库的图片计数，同时作为输出文件的顺序编号
    rows, seen, idx = [], {}, 0
    n_dup = n_blur = 0  # 统计：重复张数、疑似模糊张数
    for f in files:
        src = os.path.join(args.src, f)

        # --- 第 1 步：重复检测（内容级，文件名不同但字节相同也算重复） ---
        digest = md5_of(src)
        if digest in seen:
            # 已有内容完全相同的图片入库/登记过，跳过，不再计入 idx
            rows.append((f, "-", "-", "-", f"重复(同 {seen[digest]})"))
            n_dup += 1
            continue
        seen[digest] = f  # 登记指纹 -> 文件名

        # --- 第 2 步：读取基本信息 ---
        im = Image.open(src)  # 惰性打开，此处只解析头部与尺寸
        w, h = im.size        # 原始宽高（像素）
        exif = im.getexif()
        # 焦距：优先取 EXIF 的 FocalLength (0x920A，单位 mm)；
        # 若无则退回 FocalLengthIn35mmFilm (0xA405，等效 35mm 焦距)。
        # 焦距是相机先验，可帮助 COLMAP 估计初始内参；手机/无人机可能没有。
        focal = exif.get(0x920A) or exif.get(0xA405)

        # --- 第 3 步：清晰度评估 ---
        # 先转灰度并缩小到最长边不超过 800 像素再算拉普拉斯方差：
        #   - 缩小可大幅加速计算（几千兆像素的原图全量卷积很慢）；
        #   - 注意：缩放会滤掉部分高频，使得分与"原图直接计算"不可比，
        #     但同一脚本内所有图片用同一流程，横向比较依然有效。
        gray = np.asarray(im.convert("L").resize((min(w, 800), min(h, 800))))
        sharp = laplacian_variance(gray)
        flag = ""
        if sharp < args.min_blur:
            # 低于阈值默认只是"标记可疑"，仍然入库——由人工看报告决定是否弃用，
            # 因为阈值受拍摄内容（纯色墙本身就低方差）影响，不宜自动删除。
            n_blur += 1
            if args.drop_blur:
                # 消融实验模式：直接剔除，不占用入库编号
                rows.append((f, f"{w}x{h}", focal if focal else "无",
                             f"{sharp:.0f}", "剔除(疑似模糊)"))
                continue
            flag = "!! 疑似模糊"

        # --- 第 4 步：规范化后写入数据集目录 ---
        idx += 1
        out = os.path.join(args.dst, f"img_{idx:03d}.jpg")  # 三位数补零编号
        pim = im.convert("RGB")  # 统一去 alpha/调色板，转为三通道 RGB
        if args.max_size and max(w, h) > args.max_size:
            # 按最长边等比缩放到 max_size（0 表示不缩放）。
            # 缩小能显著加快后续 SfM 特征提取，一般 2000~3000px 仍足够重建。
            s = args.max_size / max(w, h)  # 缩放比例
            pim = pim.resize((int(w * s), int(h * s)), Image.LANCZOS)  # Lanczos：高质量重采样
        pim.save(out, quality=95)  # 统一转存为 JPEG，质量 95（兼顾体积与细节）

        # 记录本张的检查结果；焦距为 None 时显示"无"
        rows.append((f, f"{w}x{h}", focal if focal else "无", f"{sharp:.0f}", flag or "OK"))

    # ---------------- 生成并输出质量报告 ----------------
    # 拼接 Markdown 表格：表头 + 分隔行 + 每张图片一行
    lines = ["| 原文件 | 分辨率 | EXIF焦距 | 清晰度 | 结论 |", "|---|---|---|---|---|"]
    lines += [f"| {a} | {b} | {c} | {d} | {e} |" for a, b, c, d, e in rows]
    # 汇总统计行 + 面向航摄/拍摄环节的建议（这些因素影响重建成功率远超后期补救）
    lines += ["", f"共 {len(files)} 张，入库 {idx} 张，重复 {n_dup} 张，疑似模糊 {n_blur} 张。",
              "", "拍摄建议：相邻照片重叠 ≥70%、固定焦距、避免反光与纯色面。"]
    report = "\n".join(lines)
    print(report)  # 终端直接查看
    if args.report:
        # 指定了 --report 时另存为 .md 文件，方便插入论文附录或发给合作方
        with open(args.report, "w", encoding="utf-8") as fp:
            fp.write(report + "\n")
        print("报告已保存:", args.report)


if __name__ == "__main__":
    # 仅当作为脚本直接运行时执行；被 import 时不会自动跑
    main()
