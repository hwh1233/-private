#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Depth Anything V2 混合稠密重建:照片 →(COLMAP位姿 + DA2深度)→ 点云 → 泊松网格。

为什么做这个实验:
    COLMAP 的 MVS(PatchMatch)在光滑/弱纹理表面会失效(杯子项目实测),而单目深度
    基础模型 Depth Anything V2 靠先验知识能给出全像素连续深度,但输出是"相对深度"
    (差一个逐图像仿射未知数),无法直接用于米制场景。本脚本把两者结合:
        1) 位姿与内参 ← COLMAP 稀疏重建(dense/sparse,去畸变后)
        2) 稠密相对深度 ← DA2-small(ONNX Runtime CPU 推理,无需 PyTorch)
        3) 米制尺度恢复 ← 用稀疏点投影反算每个像素的真实深度,最小二乘拟合
           1/z = a·d + b  (d=DA2 disparity) ——这正是 DA 论文评测所用的对齐协议
        4) 反投影+体素融合 → 与 stereo_fusion 同坐标系的点云,可直接对比空洞
用法:
    python scripts/10_depth_anything.py --workspace workspace/ablation_mug/A_gate \
        [--model tools/da2/da2-small.onnx] [--stride 2] [--mesh]

产物:workspace/<ws>/dense/da_fused.ply(点云) / da_mesh.ply(可选网格)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def make_ort_session(model_path):
    """加载 ONNX 会话;打印输入规格(动态/固定分辨率)供预处理分支。"""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = os.cpu_count() or 4
    sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    print("ONNX 输入:", inp.name, inp.shape)
    return sess, inp.name, inp.shape


def preprocess(img_pil, shape):
    """按 DPTImageProcessor 规格:保长宽缩放到 518 基线、取整到 14 的倍数、标准化。

    返回 NCHW float32 张量。若模型输入是静态 518×518 则直接拉伸(投影时再放大回原
    分辨率,几何不受影响,仅边缘有轻微非各向同性)。
    """
    w, h = img_pil.size
    fixed = all(isinstance(s, int) for s in shape[2:]) and shape[2] > 0
    if fixed:
        nh, nw = int(shape[2]), int(shape[3])
    else:
        s = 518.0 / max(h, w)
        nh = max(14, int(round(h * s / 14.0)) * 14)
        nw = max(14, int(round(w * s / 14.0)) * 14)
    a = np.asarray(img_pil.resize((nw, nh), Image.BILINEAR), np.float32) / 255.0
    a = (a - MEAN) / STD
    return np.transpose(a, (2, 0, 1))[None].astype(np.float32), (nh, nw)


def infer_disparity(sess, in_name, img_pil, shape, out_hw):
    """推理并放大回原图分辨率: disparity 场(值大=近)。兼容多种输出张量名/维数。"""
    x, (nh, nw) = preprocess(img_pil, shape)
    out = sess.run(None, {in_name: x})[0]
    d = np.asarray(out).squeeze()
    if d.ndim == 3:                       # (1,H,W)/(H,W,C) 兜底取均值通道
        d = d.mean(axis=-1 if d.shape[-1] == out_hw[1] else 0)
    d = d.astype(np.float32)
    if d.shape != out_hw:
        # PIL 的 "F" 模式支持 float32 双线性放大,保真度远好于 uint8 往返;
        # DA 输出的绝对数值无所谓——后续仿射拟合(1/z=a·d+b)会吸收任意线性偏差
        d = np.asarray(Image.fromarray(d, mode="F").resize(
            (out_hw[1], out_hw[0]), Image.BILINEAR), np.float32)
    return d


def fit_scale_shift(d_at, inv_z):
    """最小二乘拟合 1/z = a·d + b,两轮残差截断剔离群点。返回 (a,b,rms)。"""
    A = np.stack([d_at, np.ones_like(d_at)], 1)
    coef, *_ = np.linalg.lstsq(A, inv_z, rcond=None)
    for _ in range(2):
        r = np.abs(A @ coef - inv_z)
        keep = r < max(np.percentile(r, 85), 1e-9)
        if keep.sum() < 8:
            break
        coef, *_ = np.linalg.lstsq(A[keep], inv_z[keep], rcond=None)
    r = np.abs(A @ coef - inv_z)
    return float(coef[0]), float(coef[1]), float(np.sqrt((r ** 2).mean()))


def main():
    ap = argparse.ArgumentParser(description="DA2 混合稠密重建")
    ap.add_argument("--workspace", required=True, help="含 dense/images 与 dense/sparse 的实验目录")
    ap.add_argument("--model", default=os.path.join(ROOT, "tools", "da2", "da2-small.onnx"))
    ap.add_argument("--stride", type=int, default=2, help="反投影像素步长(2=隔行采)")
    ap.add_argument("--voxel", type=float, default=0.0, help="体素大小(0=自动:场景对角线/300)")
    ap.add_argument("--mesh", action="store_true", help="点云融合后再跑泊松网格")
    args = ap.parse_args()

    ws = os.path.abspath(args.workspace)
    img_dir = os.path.join(ws, "dense", "images")
    sparse_dir = os.path.join(ws, "dense", "sparse")
    if not (os.path.isdir(img_dir) and os.path.isdir(sparse_dir)):
        sys.exit("需要 dense/images 与 dense/sparse(先跑 2reconstruct.py 到第4步)")

    import pycolmap
    rec = pycolmap.Reconstruction(sparse_dir)
    print(f"稀疏模型: {len(rec.reg_image_ids())} 注册像片, {rec.num_points3D()} 稀疏点")

    sess, in_name, shape = make_ort_session(args.model)

    # ---------- 稠密锚点:用 stereo_fusion 的 MVS 点云做逐视图尺度对齐 ----------
    # 为什么:稀疏点(2千)投影样本少且含远端外点,拟合的 (a,b) 视图间漂移大,
    # 各视图杯面深度互相错位、融合时无法叠加。改为把 MVS 稠密点(43万)投影采样
    # disparity 拟合——凡 MVS 有可信深度的地方 DA2 被校准到同一尺度;其价值体现在
    # MVS 空洞区(光滑杯身)的先验外推,这正是"混合补洞"的方法设计。
    anchor = None
    fused_path = os.path.join(ws, "dense", "fused.ply")
    if os.path.isfile(fused_path):
        import open3d as o3d
        Q = np.asarray(o3d.io.read_point_cloud(fused_path).points, np.float64)
        if len(Q) > 3000:
            c0 = np.median(Q, 0)
            r = np.linalg.norm(Q - c0, axis=1)
            core = Q[r <= np.percentile(r, 97.5)]          # 剔除远端离群团块
            anchor = core[np.random.default_rng(42).permutation(len(core))[:60000]]
            print(f"稠密锚点: {len(anchor):,} 个 MVS 点(已剔外点)")

    # ---------- 逐图推理 + 尺度对齐 + 反投影 ----------
    all_pts, all_cols, obs = [], [], []
    st = time.time()
    for k, img_id in enumerate(sorted(rec.reg_image_ids())):
        img = rec.image(img_id)
        name = img.name
        path = os.path.join(img_dir, os.path.basename(name))
        if not os.path.isfile(path):
            print(f"  跳过缺图 {name}"); continue
        pil = Image.open(path).convert("RGB")
        W, H = pil.size
        cfw = img.cam_from_world
        if callable(cfw):
            cfw = cfw()
        R = np.array(cfw.rotation.matrix(), np.float64)   # world→camera
        t = np.array(cfw.translation, np.float64)
        cam = rec.camera(img.camera_id)
        p = list(cam.params)
        if cam.model.name in ("PINHOLE", "SIMPLE_PINHOLE", "RADIAL", "OPENCV"):
            fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        else:
            print(f"  相机模型 {cam.model.name} 暂不支持,跳过"); continue
        Kinv = np.array([[1 / fx, 0, -cx / fx], [0, 1 / fy, -cy / fy], [0, 0, 1]])

        disp = infer_disparity(sess, in_name, pil, shape, (H, W))

        # --- 主路径:MVS 稠密锚点投影采样(向量化) ---
        n_sup = 0
        if anchor is not None:
            Xf = (R @ anchor.T).T + t
            Xf = Xf[Xf[:, 2] > 1e-6]
            uu = np.floor(fx * Xf[:, 0] / Xf[:, 2] + cx).astype(np.int64)
            vv = np.floor(fy * Xf[:, 1] / Xf[:, 2] + cy).astype(np.int64)
            ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            d_at = disp[vv[ok], uu[ok]].astype(np.float64)
            inv_z = 1.0 / Xf[ok][:, 2]
            n_sup = int(ok.sum())
        # --- 兜底:锚点不足时退回稀疏轨迹点(逐点循环) ---
        if n_sup < 500:
            d_at, inv_z = [], []
            for pid in rec.point3D_ids():
                xyz = np.asarray(rec.points3D[pid].xyz, np.float64)
                trk = rec.points3D[pid].track
                # pycolmap 各版本 Track 取元素方式不同:可调用/列表属性/可迭代,逐一兼容
                els = trk.elements() if callable(getattr(trk, "elements", None)) \
                    else (trk.elements if hasattr(trk, "elements") else list(trk))
                for el in els:
                    if el.image_id != img_id:
                        continue
                    Xc = R @ xyz + t
                    if Xc[2] <= 1e-6:
                        continue
                    u = int(round(fx * Xc[0] / Xc[2] + cx))
                    v = int(round(fy * Xc[1] / Xc[2] + cy))
                    if 0 <= u < W and 0 <= v < H:
                        d_at.append(disp[v, u]); inv_z.append(1.0 / Xc[2])
            d_at = np.asarray(d_at); inv_z = np.asarray(inv_z)
            n_sup = len(d_at)
        if n_sup < 12:
            print(f"  [{k+1}] {name}: 监督点仅 {n_sup},跳过"); continue
        a, b, rms = fit_scale_shift(d_at, inv_z)
        if a <= 0:                                          # disparity→depth 方向兜底
            print(f"  [{k+1}] 对齐斜率异常(a={a:.4g}),跳过"); continue

        # --- 全图反投影 ---
        invd = a * disp + b                                 # = 1/z
        z = np.where(invd > 1e-6, 1.0 / np.maximum(invd, 1e-6), 0.0)
        # 深度截断:仿射外推在 disparity→0 的背景区会给出发散到几十米的假远点,
        # 把本图稀疏点的真实深度范围放大 1.5 倍作为合法窗口,窗外全部置无效
        zmin = 1.0 / np.max(inv_z)                          # 稀疏点最近/最远真实深度
        zmax = 1.0 / np.min(inv_z)
        z = np.where((z > zmin * 0.667) & (z < zmax * 1.5), z, 0.0)
        vs, us = np.mgrid[0:H:args.stride, 0:W:args.stride]
        zz = z[vs, us]
        sel = zz > 0
        us, vs, zz = us[sel], vs[sel], zz[sel]
        rays = Kinv @ np.stack([us, vs, np.ones_like(us)], 0).astype(np.float64)
        Xcam = rays * zz                                    # 3×N
        Xw = (R.T @ (Xcam - t[:, None])).T                  # camera→world
        rgb = np.asarray(pil)[vs, us].astype(np.uint8)
        all_pts.append(Xw.astype(np.float32)); all_cols.append(rgb)
        obs.append(np.ones(len(zz), np.int32))
        print(f"  [{k+1}/50] {name}: 监督{n_sup}点 rms={rms:.4f} 像素{len(zz)} 共{time.time()-st:.0f}s")

    if not all_pts:
        sys.exit("没有任何图成功对齐——检查 dense/sparse 与 images 是否配套")
    P = np.concatenate(all_pts); C = np.concatenate(all_cols); O = np.concatenate(obs)
    print(f"原始反投影: {len(P):,} 点")

    # ---------- 体素融合(去重 + 多视角计数) ----------
    # 稳健尺度:用 1~99 百分位包围盒(极端外点不参与),保证体素粒度贴合主体
    qr = np.percentile(P, [1, 99], axis=0)
    diag = float(np.linalg.norm(qr[1] - qr[0]))
    vox = args.voxel if args.voxel > 0 else diag / 250.0
    key = np.floor(P / vox).astype(np.int64)
    code = key[:, 0] * 1000003 + key[:, 1] * 1009 + key[:, 2]
    uniq, inv, cnt = np.unique(code, return_inverse=True, return_counts=True)
    n = len(uniq)
    pts = np.zeros((n, 3), np.float64); cols = np.zeros((n, 3), np.float64)
    np.add.at(pts, inv, P); np.add.at(cols, inv, C)
    pts /= cnt[:, None]; cols /= cnt[:, None]
    keep = cnt >= 2                                        # 至少 2 个视角一致
    pts, cols = pts[keep].astype(np.float32), (cols[keep] / 1.0).clip(0, 255).astype(np.uint8)
    print(f"体素 {vox*1000:.1f}mm 融合: 保留 {len(pts):,} 点(≥2视角)")

    # ---------- 写 PLY(与 4color_and_clean 相同的紧凑二进制) ----------
    out_ply = os.path.join(ws, "dense", "da_fused.ply")
    with open(out_ply, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(pts)}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                 "end_header\n").encode())
        for (x, y, z), (r, g, bb) in zip(pts, cols):
            f.write(struct_pack(x, y, z, r, g, bb))
    print("点云已写:", out_ply, round(os.path.getsize(out_ply) / 1048576, 1), "MB")

    # ---------- 可选:泊松网格 ----------
    if args.mesh:
        import open3d as o3d
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
        pcd.colors = o3d.utility.Vector3dVector(cols.astype(np.float64) / 255.0)
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=vox * 4, max_nn=40))
        pcd.orient_normals_consistent_tangent_plane(30)
        # 0.20 的泊松 API 有两代:优先新接口,失败退回经典 create_from_point_cloud_poisson
        try:
            mesh, dens = o3d.poisson.reconstruct_surface(pcd, depth=9), None
        except AttributeError:
            mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=9)
        if isinstance(mesh, tuple):
            mesh, dens = mesh
        if dens is not None:                              # 经典接口带密度,低置信面片裁掉
            dens = np.asarray(dens)
            F = np.asarray(mesh.triangles)
            V = np.asarray(mesh.vertices)
            C = np.asarray(mesh.vertex_colors)
            face_ok = dens[F].mean(1) > 0.03              # 面片三角顶点密度均值阈
            vids = np.unique(F[face_ok])
            vmap = np.full(len(V), -1)
            vmap[vids] = np.arange(len(vids))             # 顶点表同步压缩(同 4color 手法)
            mesh.triangles = o3d.utility.Vector3iVector(vmap[F[face_ok]])
            mesh.vertices = o3d.utility.Vector3dVector(V[vids])
            if len(C):
                mesh.vertex_colors = o3d.utility.Vector3dVector(C[vids])
        mesh = mesh.simplify_quadric_decimation(max(50000, int(len(np.asarray(mesh.triangles)) * 0.1)))
        om = os.path.join(ws, "dense", "da_mesh.ply")
        o3d.io.write_triangle_mesh(om, mesh)
        print("网格已写:", om, round(os.path.getsize(om) / 1048576, 1), "MB")


def struct_pack(x, y, z, r, g, b):
    import struct
    return struct.pack("<fffBBB", float(x), float(y), float(z), int(r), int(g), int(b))


if __name__ == "__main__":
    main()
