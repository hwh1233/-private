#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""模型定量评估脚本：汇总一次重建的全部关键指标（论文实验数据从这里来）。

输出：稀疏模型注册率/点数/重投影误差、稠密点数、网格面数、纹理产物尺寸。
用法:
    python scripts/evaluate_model.py --workspace workspace/xxx [--out 报告.md]

指标含义速查：
  - 注册图像数：SfM 成功估计出位姿的照片数，反映数据可用性；
  - 平均重投影误差：模型反投影回图像的像素偏差，越小越好，常用 <1px 作合格线；
  - 稠密点数 / 网格面数：模型细节量级；
  - 纹理图集分辨率：决定实景三维贴图清晰度。
"""
import argparse
import os
import re
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
# 与 2reconstruct.py 相同的方式定位 COLMAP 可执行文件
HERE = os.path.dirname(os.path.abspath(__file__))
COLMAP = os.path.normpath(os.path.join(HERE, "..", "tools", "colmap", "bin", "colmap.exe"))


def sparse_stats(ws):
    """调用 colmap model_analyzer 读取稀疏模型统计。

    优先 dense/sparse（去畸变后），其次 sparse/0。
    原因：image_undistorter 会把参与稠密重建的那个子模型复制到 dense/sparse，
    它才代表最终用于建密/网格化的模型；若没跑到第 4 步则退回原始 sparse/0。
    """
    cand = [os.path.join(ws, "dense", "sparse"), os.path.join(ws, "sparse", "0")]
    path = next((p for p in cand if os.path.isdir(p)), None)
    if not path:
        return None  # 还没做过稀疏重建
    # model_analyzer 把统计信息打到 stdout/stderr（不同版本流不同，故两个都收）
    out = subprocess.run([COLMAP, "model_analyzer", "--path", path],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    txt = out.stdout + out.stderr
    # 小工具函数：用正则从 "Key: 123.4" 这样的输出行里抽数值；找不到返回 None
    get = lambda key: float(re.search(key + r":\s*([\d.]+)", txt).group(1)) if re.search(key + r":\s*([\d.]+)", txt) else None
    return {"注册图像": get("Registered images"), "稀疏点数": get("Points"),
            "重投影误差px": get("Mean reprojection error"), "路径": path}


def ply_info(path):
    """只读 PLY 文件头（前 2000 字节）解析顶点数/面数/文件大小。

    PLY 是文本头 + 二进制体的格式，element vertex/face 行直接给出数量，
    无需加载整个模型即可统计——对几 GB 的网格也几乎是瞬间完成。
    """
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        head = f.read(2000).decode("utf-8", errors="replace")
    nv = re.search(r"element vertex (\d+)", head)
    nf = re.search(r"element face (\d+)", head)
    return {"顶点": int(nv.group(1)) if nv else None,
            "面": int(nf.group(1)) if nf else None,
            "大小MB": round(os.path.getsize(path) / 1024 / 1024, 1)}


def main():
    ap = argparse.ArgumentParser(description="重建结果定量评估")
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--out", default="", help="把结果写成 markdown 报告")
    args = ap.parse_args()
    ws = os.path.abspath(args.workspace)
    dense = os.path.join(ws, "dense")

    # rows: (指标名, 数值) 列表，缺哪个环节就自动跳过哪个指标
    rows = []
    s = sparse_stats(ws)
    if s:
        rows.append(("SfM 注册图像数", s["注册图像"]))
        rows.append(("SfM 稀疏点数", s["稀疏点数"]))
        rows.append(("SfM 平均重投影误差(px)", s["重投影误差px"]))
    p = ply_info(os.path.join(dense, "fused.ply"))
    if p:
        rows.append(("稠密点云点数", p["顶点"]))
        rows.append(("稠密点云大小(MB)", p["大小MB"]))
    # 两个网格版本（高精度泊松网格 / 简化LOD）用同一函数分别统计
    for name, fn in [("泊松网格", "meshed-poisson.ply"), ("简化网格LOD", "meshed-simplified.ply")]:
        p = ply_info(os.path.join(dense, fn))
        if p:
            rows.append((f"{name} 顶点/面", f'{p["顶点"]} / {p["面"]}'))
    # 纹理产物：mesh_texturer 输出固定命名为 textured/mesh.ply + textured/texture.png
    tex_mesh = os.path.join(dense, "textured", "mesh.ply")
    tex_png = os.path.join(dense, "textured", "texture.png")
    if os.path.isfile(tex_mesh):
        rows.append(("纹理模型大小(MB)", round(os.path.getsize(tex_mesh) / 1024 / 1024, 1)))
    if os.path.isfile(tex_png):
        from PIL import Image  # 只有真存在纹理图时才需要 Pillow，惰性导入
        w, h = Image.open(tex_png).size
        rows.append(("纹理图集分辨率", f"{w}x{h}"))

    # 渲染成 Markdown 表格报告：终端打印 + 可选写文件（供论文直接复制）
    txt = [f"# 重建评估报告：{os.path.basename(ws)}", "", "| 指标 | 数值 |", "|---|---|"]
    txt += [f"| {k} | {v} |" for k, v in rows]
    report = "\n".join(txt)
    print(report)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(report + "\n")
        print("\n报告已保存:", args.out)


if __name__ == "__main__":
    main()
