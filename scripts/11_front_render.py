#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""正面效果图渲染器:把重建点云按"正对主立面"的相机姿态光栅化为 PNG。

用途:论文里展示"照片→Depth Anything→三维"的成果图。只追求正面观感,
不做全局质量约束——因此流程是:
  1) 从 MVS 稠密点云估计主立面法线 n(法向投票取众数,法向先统一朝向相机群);
  2) 在已注册视图中选"光轴与 n 反向且覆盖点数最多"的一张作为正面机位;
  3) 画家算法光栅化:按深度从远到近散射泼点(近点覆盖远点,天然消隐),
     泼点半径取该视角中位深度的体素投影像素尺寸,输出带白底/深底两版。
同一机位分别渲染 COLMAP-MVS 与 DA 融合两份点云,直接拼成左右对比图。

用法:
    python scripts/11_front_render.py --workspace workspace/sceaux_castle \
        [--cloudA dense/fused.ply --cloudB dense/da_fused.ply] [--out outputs/figures]
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))


def load_sparse(ws):
    """读去畸变稀疏模型:返回每视图 (name, R, t, K, W, H) 与点云。"""
    import pycolmap
    rec = pycolmap.Reconstruction(os.path.join(ws, "dense", "sparse"))
    views = []
    for img_id in rec.reg_image_ids():
        img = rec.image(img_id)
        cfw = img.cam_from_world
        if callable(cfw):
            cfw = cfw()
        R = np.array(cfw.rotation.matrix(), np.float64)
        t = np.array(cfw.translation, np.float64)
        cam = rec.camera(img.camera_id)
        p = list(cam.params)
        K = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1]])
        views.append({"name": os.path.basename(img.name), "R": R, "t": t, "K": K,
                      "W": int(cam.width), "H": int(cam.height),
                      "C": -R.T @ t,
                      "axis": R.T @ np.array([0.0, 0.0, 1.0])})   # 光轴方向(世界系)
    return rec, views


def facade_normal(ws, views):
    """主立面法线:对 MVS 核心点估法向、统一朝向相机群后做方向直方图取众数。"""
    import open3d as o3d
    pcd = o3d.io.read_point_cloud(os.path.join(ws, "dense", "fused.ply"))
    Q = np.asarray(pcd.points)
    c0 = np.median(Q, 0)
    r = np.linalg.norm(Q - c0, axis=1)
    core = pcd.select_by_index(np.where(r <= np.percentile(r, 95))[0])
    core.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
        radius=float(np.percentile(r, 95)) * 0.05, max_nn=30))
    N = np.asarray(core.normals)
    look = np.mean([v["C"] for v in views], 0) - c0          # "相机群方向"参考
    look_u = look / np.linalg.norm(look)
    # open3d 法向全局朝向有歧义:统一翻到指向相机群一侧,立面法线才是"外法线"
    N = N * np.where((N @ look_u)[:, None] < 0, -1.0, 1.0)
    N = N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-9)
    # 方向众数:把单位向量量化到 64 个球面格,计数取最大格的均值方向
    key = np.round(N * 12).astype(np.int64)
    code = (key[:, 0] + 64) * 1000000 + (key[:, 1] + 64) * 1000 + (key[:, 2] + 64)
    _, inv, cnt = np.unique(code, return_inverse=True, return_counts=True)
    n_f = N[inv == cnt.argmax()].mean(0)
    return n_f / np.linalg.norm(n_f), core


def pick_front(views, cloud_pts, c_center):
    """正面机位:光轴尽量逆着立面法线,且该视锥内点数多(覆盖大)。"""
    import pycolmap  # noqa: F401  (占位,便于类型提示)
    best = None
    for v in views:
        to_scene = c_center - v["C"]
        to_scene /= np.linalg.norm(to_scene)
        face = float(v["axis"] @ to_scene)                  # ≈1 = 正对场景中心
        # 锥内点数(粗测):把点投到该相机,数 z>0 且在画面内的
        Xc = cloud_pts @ v["R"].T + v["t"]
        fr = Xc[:, 2] > 0.1
        u = v["K"][0, 0] * Xc[fr, 0] / Xc[fr, 2] + v["K"][0, 2]
        w = v["K"][1, 1] * Xc[fr, 1] / Xc[fr, 2] + v["K"][1, 2]
        inb = ((u > 0) & (u < v["W"]) & (w > 0) & (w < v["H"])).sum()
        score = face * 0.6 + min(inb / 1e5, 1.0) * 0.4
        if best is None or score > best[0]:
            best = (score, v, inb)
    return best[1]


def render(pts, cols, v, vox_mm_diag, bg=(29, 35, 43)):
    """画家算法泼点光栅化:远→近顺序散射,近点覆盖远点实现深度消隐。"""
    Xc = pts @ v["R"].T + v["t"]
    z = Xc[:, 2]
    sel = z > 1e-4
    Xc, z, cols = Xc[sel], z[sel], cols[sel]
    uv = Xc @ v["K"].T
    u = np.floor(uv[:, 0] / z).astype(np.int64)
    vv = np.floor(uv[:, 1] / z).astype(np.int64)
    ok = (u >= 0) & (u < v["W"]) & (vv >= 0) & (vv < v["H"])
    u, vv, z, cols = u[ok], vv[ok], z[ok], cols[ok]
    order = np.argsort(-z)                                   # 远的先画,近的覆盖
    u, vv, cols = u[order], vv[order], cols[order]
    # 泼点半径:中位深度处一个体素对应的像素数(投影几何 r = f·vox / z),下限 2px 保证画面连片
    fz = 0.5 * (v["K"][0, 0] + v["K"][1, 1])
    rpx = int(np.clip(round(fz * vox_mm_diag / np.median(z)), 2, 9))
    # 画布四周外扩 rpx+1 的垫边,scatter 永不越界,最后裁回原尺寸并涂背景
    pad = rpx + 1
    img = np.zeros((v["H"] + 2 * pad, v["W"] + 2 * pad, 3), np.uint8) + np.array(bg, np.uint8)
    k = np.arange(-rpx, rpx + 1)
    dy, dx = np.meshgrid(k, k, indexing="ij")
    off = np.stack([dy[(dy ** 2 + dx ** 2) <= rpx ** 2],
                    dx[(dy ** 2 + dx ** 2) <= rpx ** 2]], 1)  # 圆形核 (K,2)
    uc, vc = u + pad, vv + pad
    for ddy, ddx in off:                                     # 逐核偏移整体 scatter(向量化)
        img[vc + ddy, uc + ddx] = cols
    return img[pad:pad + v["H"], pad:pad + v["W"]]


def main():
    ap = argparse.ArgumentParser(description="正面效果图渲染")
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--cloudA", default="dense/fused.ply", help="对照点云(默认 MVS)")
    ap.add_argument("--cloudB", default="dense/da_fused.ply", help="实验点云(默认 DA)")
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "figures"))
    ap.add_argument("--labelA", default="COLMAP MVS")
    ap.add_argument("--labelB", default="DepthAnything 混合")
    ap.add_argument("--crop", action="store_true",
                    help="按对照云(A)的稳健包围盒裁剪两云:去掉前景草地/悬浮点,出图更聚焦主体")
    ap.add_argument("--sor", action="store_true", help="渲染前做统计离群点剔除(去孤立泼点)")
    ap.add_argument("--bg", choices=["dark", "white"], default="dark", help="背景色")
    args = ap.parse_args()
    ws = os.path.abspath(args.workspace)
    os.makedirs(args.out, exist_ok=True)
    name = os.path.basename(ws)

    import open3d as o3d
    _, views = load_sparse(ws)
    pa = os.path.join(ws, args.cloudA)
    A = o3d.io.read_point_cloud(pa) if os.path.isfile(pa) else None
    if A is None:
        sys.exit(f"缺 {args.cloudA}")
    QA, CA = np.asarray(A.points), (np.asarray(A.colors) * 255).astype(np.uint8)
    n_f, core = facade_normal(ws, views)
    print("主立面法线 n =", n_f.round(2))
    v = pick_front(views, QA, np.median(QA, 0))
    print("选定正面机位:", v["name"])

    # 体素尺寸基准:场景尺度(近邻距离在带重复点的 MVS 云里会退化,不采用)
    ext = float(np.linalg.norm(np.percentile(QA, 98, 0) - np.percentile(QA, 2, 0)))

    bg = (29, 35, 43) if args.bg == "dark" else (255, 255, 255)
    # 裁剪框:以对照云 A 的稳健包围盒为准(主体建筑),两云同框裁剪保证对比公平
    crop_box = None
    if args.crop:
        lo, hi = np.percentile(QA, [2, 98], 0)
        padv = 0.04 * (hi - lo)
        crop_box = (lo - padv, hi + padv)
        print("裁剪框:", crop_box[0].round(1), "→", crop_box[1].round(1))
    imgs = []
    for tag, rel in [(args.labelA, args.cloudA), (args.labelB, args.cloudB)]:
        pth = os.path.join(ws, rel)
        if not os.path.isfile(pth):
            print("跳过", tag, pth)
            continue
        pc = o3d.io.read_point_cloud(pth)
        if args.sor:
            pc, _ = pc.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        P = np.asarray(pc.points)
        C = np.asarray(pc.colors)
        C = (C * 255).astype(np.uint8) if len(C) else np.full((len(P), 3), 160, np.uint8)
        if crop_box is not None:
            m = np.all((P >= crop_box[0]) & (P <= crop_box[1]), axis=1)
            P, C = P[m], C[m]
        # 泼点尺度 = 该点云自身平均点距:体素 = 场景尺度/该云密度^(1/3) 的几何估计
        vox = max(ext / (len(P) ** (1 / 3.0) / 2.0), ext / 900)
        img = render(P, C, v, vox, bg=bg)
        print(f"{tag}: {len(P):,} 点, 泼点半径≈{vox*1000:.0f}mm当量")
        out = os.path.join(args.out, f"{name}_front_{tag.split()[0].lower()}.png")
        Image.fromarray(img).save(out)
        print("已输出:", out)
        imgs.append((tag, img))
    # 左右拼接对比图(带标签栏)
    if len(imgs) == 2:
        h = min(imgs[0][1].shape[0], imgs[1][1].shape[0])
        a = Image.fromarray(imgs[0][1][:h]); b = Image.fromarray(imgs[1][1][:h])
        canvas = Image.new("RGB", (a.width + b.width + 12, a.height + 44), (245, 247, 250))
        canvas.paste(a, (0, 44)); canvas.paste(b, (a.width + 12, 44))
        d = ImageDraw.Draw(canvas)
        d.text((a.width // 2 - 60, 14), imgs[0][0], fill=(30, 40, 60))
        d.text((a.width + 12 + b.width // 2 - 90, 14), imgs[1][0], fill=(30, 40, 60))
        out = os.path.join(args.out, f"{name}_front_compare.png")
        canvas.save(out)
        print("对比图:", out)


if __name__ == "__main__":
    main()
