#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Depth Anything V2 混合稠密重建:照片 →(COLMAP位姿 + DA2深度 + 跨视图一致性)→ 点云 → 网格。

动机与方法
----------
COLMAP 的 MVS(PatchMatch)在光滑/弱纹理表面失效(杯子项目实测),单目深度基础模型
Depth Anything V2 能给出全像素连续深度,但输出是"相对视差"(差一个逐图像仿射未知数),
无米制尺度。本脚本把两者结合,并解决朴素做法的致命缺陷:

  朴素做法(已验证失败):逐视图把 DA 视差用 MVS 锚点仿射对齐后直接反投影融合。
    问题:弱纹理区锚点稀少→拟合斜率在窄区间上定标→外推到整幅图时深度被放大 2~4 倍,
    点云整体"发胀",ICP 贴合度仅 0.4。statistical outlier removal 救不了系统性错位。

  本脚本做法(两阶段 + 跨视图一致性):
    阶段1:逐视图算 DA 视差 → 用 MVS 稠密锚点鲁棒拟合 1/z=a·d+b → 得米制深度图 D_j;
    阶段2:对参考视图 i 的每个反投影点,投到最近的 K 个其它视图,比较"投影深度"与
           "该视图 DA 对齐深度",相对误差 < tol 记一票;票数 ≥ min_consistent 才保留。
           ——这正是 MVS stereo_fusion 的几何一致性思想,能剔除"发胀"的系统性错位点。

  消融:--no_consistency 关闭阶段2投票,退回朴素融合,用于论文对比一致性过滤的作用。

  实测发现(纹理依赖,论文可引):最优 --local_grid 取决于场景纹理丰度——
    城堡(富纹理,锚点 everywhere):local_grid=1(全局)+一致性最佳,ICP 0.84、膨胀1.23x;
      此时分块局部拟合反因少锚点块不稳定+插值接缝而变差(ICP 0.73)。
    杯子(弱纹理,锚点稀少):local_grid=4(局部场)最佳,把中位误差 1077→336mm、ICP 0.47→0.58;
      全局仿射被远处锚点主导,外推到光滑杯身会发胀。
  经验法则:纹理丰富用全局(local_grid 1),弱纹理/大深度跨度用局部(local_grid 3~4)。

用法:
    python scripts/10_depth_anything.py --workspace workspace/ablation_mug/A_gate --mesh
    python scripts/10_depth_anything.py --workspace ... --no_consistency   # 消融对照
产物:
    <ws>/dense/da_fused.ply  融合点云
    <ws>/dense/da_mesh.ply   泊松网格(--mesh 时)
    <ws>/dense/da_report.txt 一致性统计(保留率等)
"""
import argparse
import os
import struct
import sys
import time

import numpy as np
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


# ------------------------------------------------------------------ 推理 --
def make_ort_session(model_path):
    """加载 ONNX 会话;打印输入规格(动态/固定分辨率)供预处理分支。"""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = os.cpu_count() or 4
    sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    print("ONNX 输入:", inp.name, inp.shape)
    return sess, inp.name, inp.shape


def preprocess(img_pil, shape, da_size=518):
    """按 DPTImageProcessor 规格:保长宽缩放到 da_size 基线、取整到 14 的倍数、标准化。

    da_size 可上调(756/1036):本 ONNX 输入宽高为动态轴,分辨率越高视差边缘越锐,
    代价是 CPU 推理时间近似平方增长;富纹理建筑出正面效果图时值得开大。
    """
    w, h = img_pil.size
    fixed = all(isinstance(s, int) for s in shape[2:]) and shape[2] > 0
    if fixed:
        nh, nw = int(shape[2]), int(shape[3])
    else:
        s = float(da_size) / max(h, w)
        nh = max(14, int(round(h * s / 14.0)) * 14)
        nw = max(14, int(round(w * s / 14.0)) * 14)
    a = np.asarray(img_pil.resize((nw, nh), Image.BILINEAR), np.float32) / 255.0
    a = (a - MEAN) / STD
    return np.transpose(a, (2, 0, 1))[None].astype(np.float32), (nh, nw)


def infer_disparity(sess, in_name, img_pil, shape, out_hw, da_size=518):
    """推理并放大回原图分辨率:disparity 场(值大=近)。"""
    x, _ = preprocess(img_pil, shape, da_size)
    d = np.asarray(sess.run(None, {in_name: x})[0]).squeeze().astype(np.float32)
    if d.ndim == 3:
        d = d.mean(axis=-1 if d.shape[-1] == out_hw[1] else 0)
    if d.shape != out_hw:
        # PIL "F" 模式 float32 双线性放大;绝对数值无所谓,仿射拟合会吸收线性偏差
        d = np.asarray(Image.fromarray(d, mode="F").resize(
            (out_hw[1], out_hw[0]), Image.BILINEAR), np.float32)
    return d


def fit_scale_shift(d_at, inv_z):
    """鲁棒拟合 1/z = a·d + b:最小二乘 + 多轮百分位截断剔离群,返回 (a,b,rms,inlier比例)。"""
    A = np.stack([d_at, np.ones_like(d_at)], 1)
    keep = np.ones(len(d_at), bool)
    coef, *_ = np.linalg.lstsq(A, inv_z, rcond=None)
    for _ in range(4):
        r = np.abs(A @ coef - inv_z)
        thr = max(np.percentile(r[keep], 70), 1e-9)   # 每轮收紧到 70 分位内点
        keep = r < thr
        if keep.sum() < 16:
            break
        coef, *_ = np.linalg.lstsq(A[keep], inv_z[keep], rcond=None)
    r = np.abs(A @ coef - inv_z)
    return float(coef[0]), float(coef[1]), float(np.sqrt((r[keep] ** 2).mean())), float(keep.mean())


def local_affine_field(uu, vv, d, invz, W, H, grid, min_anchor=40):
    """局部自适应仿射场:把单目深度的尺度定标从"全局一个 (a,b)"升级为"随空间平滑变化"。

    为什么需要:全局仿射被锚点密集区(桌面/杯口)主导,外推到无锚点的近处光滑杯身时
    尺度爆掉→点云发胀。这里把图像分成 grid×grid 块,每块用落在本块的锚点单独拟合 (a,b);
    锚点不足的块留空,最后用全局值填充,再双线性上采样成逐像素的 (a,b) 场——
    无锚点区从邻近有锚点区"继承"尺度,避免全局外推的灾难。
    返回 (a_map, b_map, 全局rms, 有效局部块数)。
    """
    ag, bg, rms_g, _ = fit_scale_shift(d, invz)            # 全局兜底
    if grid <= 1:
        H_, W_ = H, W
        return np.full((H, W), ag, np.float32), np.full((H, W), bg, np.float32), rms_g, 0
    a_grid = np.full((grid, grid), np.nan); b_grid = np.full((grid, grid), np.nan)
    cu = np.clip(uu * grid // W, 0, grid - 1)
    cv = np.clip(vv * grid // H, 0, grid - 1)
    n_local = 0
    for gi in range(grid):
        for gj in range(grid):
            m = (cu == gi) & (cv == gj)
            if m.sum() >= min_anchor:
                a, b, _, _ = fit_scale_shift(d[m], invz[m])
                if a > 0:
                    a_grid[gi, gj], b_grid[gi, gj] = a, b; n_local += 1
    a_grid[np.isnan(a_grid)] = ag                          # 空块用全局填
    b_grid[np.isnan(b_grid)] = bg
    # 双线性上采样:PIL "F" 模式把 grid×grid 当小图放大到 H×W(平滑、无块效应)
    a_map = np.asarray(Image.fromarray(a_grid.astype(np.float32), mode="F")
                       .resize((W, H), Image.BILINEAR), np.float32)
    b_map = np.asarray(Image.fromarray(b_grid.astype(np.float32), mode="F")
                       .resize((W, H), Image.BILINEAR), np.float32)
    return a_map, b_map, rms_g, n_local


# ------------------------------------------------------------------ 主流程 --
def main():
    ap = argparse.ArgumentParser(description="DA2 混合稠密重建(跨视图一致性版)")
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--model", default=os.path.join(ROOT, "tools", "da2", "da2-small.onnx"))
    ap.add_argument("--stride", type=int, default=3, help="反投影像素步长")
    ap.add_argument("--consist_k", type=int, default=6, help="每个参考视图检查的最近邻视图数")
    ap.add_argument("--consist_tol", type=float, default=0.06, help="跨视图深度相对误差容忍")
    ap.add_argument("--min_consistent", type=int, default=2, help="保留所需的最少一致视图数")
    ap.add_argument("--no_consistency", action="store_true", help="关闭一致性投票(消融对照)")
    ap.add_argument("--local_grid", type=int, default=4, help="局部仿射场分块数(1=退回全局仿射)")
    ap.add_argument("--da_size", type=int, default=518, help="DA 输入基线分辨率(756/1036 更锐但更慢)")
    ap.add_argument("--views", default="", help="只用指定视图(逗号分隔的图名),做正面视图定向融合")
    ap.add_argument("--voxel", type=float, default=0.0, help="体素大小(0=自动)")
    ap.add_argument("--mesh", action="store_true")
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
    anchor = None
    fused_path = os.path.join(ws, "dense", "fused.ply")
    if os.path.isfile(fused_path):
        import open3d as o3d
        Q = np.asarray(o3d.io.read_point_cloud(fused_path).points, np.float64)
        if len(Q) > 3000:
            c0 = np.median(Q, 0)
            r = np.linalg.norm(Q - c0, axis=1)
            core = Q[r <= np.percentile(r, 95)]            # 收紧到 95 分位,减小 zmax 虚高
            anchor = core[np.random.default_rng(42).permutation(len(core))[:60000]]
            print(f"稠密锚点: {len(anchor):,} 个 MVS 点(95分位内)")

    # ============ 阶段 1:逐视图米制深度图 ============
    views = []   # 每项: dict(name,D,R,t,fx,fy,cx,cy,W,H,C)
    t0 = time.time()
    for k, img_id in enumerate(sorted(rec.reg_image_ids())):
        img = rec.image(img_id)
        name = img.name
        # --views 过滤:做"正面定向融合"时只喂正对主立面的几张图
        if args.views and not any(v.strip() in name for v in args.views.split(",")):
            continue
        path = os.path.join(img_dir, os.path.basename(name))
        if not os.path.isfile(path):
            continue
        pil = Image.open(path).convert("RGB")
        W, H = pil.size
        cfw = img.cam_from_world
        if callable(cfw):
            cfw = cfw()
        R = np.array(cfw.rotation.matrix(), np.float64)
        t = np.array(cfw.translation, np.float64)
        cam = rec.camera(img.camera_id)
        p = list(cam.params)
        if cam.model.name not in ("PINHOLE", "SIMPLE_PINHOLE", "RADIAL", "OPENCV"):
            continue
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        disp = infer_disparity(sess, in_name, pil, shape, (H, W), args.da_size)

        # 锚点投影采样(向量化)→ 鲁棒仿射拟合
        if anchor is not None:
            Xf = (R @ anchor.T).T + t
            Xf = Xf[Xf[:, 2] > 1e-6]
            uu = np.floor(fx * Xf[:, 0] / Xf[:, 2] + cx).astype(np.int64)
            vv = np.floor(fy * Xf[:, 1] / Xf[:, 2] + cy).astype(np.int64)
            ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            uok, vok = uu[ok], vv[ok]                      # 掩码后坐标,与 d_at 等长
            d_at = disp[vok, uok].astype(np.float64)
            inv_z = 1.0 / Xf[ok][:, 2]
        else:
            d_at = inv_z = uok = vok = np.array([])
        if len(d_at) < 50:
            print(f"  [{k+1}] {name}: 锚点不足,跳过"); continue
        a_map, b_map, rms, n_local = local_affine_field(
            uok, vok, d_at, inv_z, W, H, args.local_grid)
        if not np.all(np.isfinite(a_map)) or a_map.mean() <= 0:
            print(f"  [{k+1}] {name}: 仿射场异常,跳过"); continue
        invd = a_map * disp + b_map                        # 逐像素局部定标
        z = np.where(invd > 1e-6, 1.0 / np.maximum(invd, 1e-6), 0.0)
        zmin, zmax = 1.0 / inv_z.max(), 1.0 / inv_z.min()
        z = np.where((z > zmin * 0.6) & (z < zmax * 1.6), z, 0.0).astype(np.float32)
        C = -R.T @ t                                       # 相机中心(世界系)
        views.append(dict(name=name, D=z, R=R, t=t, fx=fx, fy=fy, cx=cx, cy=cy,
                          W=W, H=H, C=C, pil=path, rms=rms, n_local=n_local))
        print(f"  [{k+1}] {name}: 锚{len(d_at)} 局部块{n_local} rms={rms:.4f} "
              f"z∈[{zmin:.2f},{zmax:.2f}] {time.time()-t0:.0f}s")

    if len(views) < 2:
        sys.exit("可用视图不足 2,无法做跨视图一致性")
    N = len(views)
    Cs = np.stack([v["C"] for v in views])                 # (N,3) 相机中心
    print(f"\n阶段1完成: {N} 视图有米制深度。一致性投票: "
          f"{'关(消融)' if args.no_consistency else f'开(K={args.consist_k}, tol={args.consist_tol})'}")

    # ============ 阶段 2:跨视图一致性 + 反投影 ============
    kept_pts, kept_cols = [], []
    n_raw = n_keep = 0
    t1 = time.time()
    for i, vi in enumerate(views):
        H, W = vi["H"], vi["W"]
        vs, us = np.mgrid[0:H:args.stride, 0:W:args.stride]
        zi = vi["D"][vs, us]
        sel = zi > 0
        vs, us, zi = vs[sel], us[sel], zi[sel]
        if len(zi) == 0:
            continue
        Kinv = np.array([[1 / vi["fx"], 0, -vi["cx"] / vi["fx"]],
                         [0, 1 / vi["fy"], -vi["cy"] / vi["fy"]], [0, 0, 1]])
        rays = Kinv @ np.stack([us, vs, np.ones_like(us)], 0).astype(np.float64)
        Xw = (vi["R"].T @ (rays * zi - vi["t"][:, None])).T   # (N,3) 世界点
        n_raw += len(Xw)

        if args.no_consistency:
            keep = np.ones(len(Xw), bool)
        else:
            votes = np.zeros(len(Xw), np.int16)
            order = np.argsort(np.linalg.norm(Cs - vi["C"], axis=1))
            others = [j for j in order if j != i][:args.consist_k]
            for j in others:
                vj = views[j]
                Xc = (vj["R"] @ Xw.T).T + vj["t"]
                zp = Xc[:, 2]
                okz = zp > 1e-6
                uj = np.floor(vj["fx"] * Xc[:, 0] / np.where(okz, zp, 1) + vj["cx"]).astype(np.int64)
                vjj = np.floor(vj["fy"] * Xc[:, 1] / np.where(okz, zp, 1) + vj["cy"]).astype(np.int64)
                inb = okz & (uj >= 0) & (uj < vj["W"]) & (vjj >= 0) & (vjj < vj["H"])
                idx = np.where(inb)[0]
                if len(idx) == 0:
                    continue
                zobs = vj["D"][vjj[idx], uj[idx]]
                match = np.abs(zp[idx] - zobs) / np.maximum(zp[idx], 1e-6) < args.consist_tol
                votes[idx[match]] += 1
            keep = votes >= args.min_consistent
        n_keep += int(keep.sum())
        P = Xw[keep]
        col = np.asarray(Image.open(vi["pil"]).convert("RGB"))[vs[keep], us[keep]]
        kept_pts.append(P.astype(np.float32)); kept_cols.append(col.astype(np.uint8))
        print(f"  [{i+1}/{N}] {vi['name']}: 候选{len(Xw):,} 保留{int(keep.sum()):,} "
              f"({100*keep.mean():.0f}%) {time.time()-t1:.0f}s")

    P = np.concatenate(kept_pts); C = np.concatenate(kept_cols)
    rate = 100.0 * n_keep / max(n_raw, 1)
    print(f"\n一致性过滤: {n_raw:,} → {n_keep:,} 点 (保留 {rate:.1f}%)")

    # ---------- 体素融合 ----------
    qr = np.percentile(P, [1, 99], axis=0)
    diag = float(np.linalg.norm(qr[1] - qr[0]))
    vox = args.voxel if args.voxel > 0 else diag / 250.0
    key = np.floor(P / vox).astype(np.int64)
    code = key[:, 0] * 1000003 + key[:, 1] * 1009 + key[:, 2]
    uniq, inv, cnt = np.unique(code, return_inverse=True, return_counts=True)
    n = len(uniq)
    pts = np.zeros((n, 3)); cols = np.zeros((n, 3))
    np.add.at(pts, inv, P); np.add.at(cols, inv, C)
    pts /= cnt[:, None]; cols /= cnt[:, None]
    keep2 = cnt >= 2
    pts = pts[keep2].astype(np.float32); cols = cols[keep2].clip(0, 255).astype(np.uint8)
    print(f"体素 {vox*1000:.1f}mm 融合: {len(pts):,} 点(≥2视角)")

    # ---------- 写 PLY ----------
    out_ply = os.path.join(ws, "dense", "da_fused.ply")
    with open(out_ply, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(pts)}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                 "end_header\n").encode())
        for (x, y, z), (r, g, bb) in zip(pts, cols):
            f.write(struct.pack("<fffBBB", float(x), float(y), float(z), int(r), int(g), int(bb)))
    print("点云已写:", out_ply, round(os.path.getsize(out_ply) / 1048576, 1), "MB")

    # ---------- 报告 ----------
    rep = os.path.join(ws, "dense", "da_report.txt")
    with open(rep, "w", encoding="utf-8") as f:
        f.write(f"DA2 混合重建报告\n视图数 {N}\n一致性 {'关' if args.no_consistency else '开'}\n"
                f"局部仿射场 local_grid={args.local_grid}\n"
                f"候选点 {n_raw}\n保留点 {n_keep} ({rate:.1f}%)\n融合点 {len(pts)}\n"
                f"体素 {vox*1000:.2f}mm\n主体对角 {diag:.2f}\n")
    print("报告:", rep)

    # ---------- 可选泊松网格 ----------
    if args.mesh:
        import open3d as o3d
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
        pcd.colors = o3d.utility.Vector3dVector(cols.astype(np.float64) / 255.0)
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=vox * 4, max_nn=40))
        pcd.orient_normals_consistent_tangent_plane(30)
        # 泊松必然产出封闭面:必须用经典接口的逐顶点密度裁掉无数据支撑的外壳,
        # 否则查看/渲染时相机被包在壳内(新接口 reconstruct_surface 不返回密度,弃用)
        mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=9)
        if isinstance(mesh, tuple):
            mesh, dens = mesh
        F = np.asarray(mesh.triangles)
        V = np.asarray(mesh.vertices); Col = np.asarray(mesh.vertex_colors)
        # 外壳裁剪判据:面片重心到最近输入点距离 < 3 体素 = 有数据支撑。
        # 比泊松密度阈值跨场景自洽(密度量纲随场景尺度变化,物理距离不会)
        cent = V[F].mean(1)
        cpc = o3d.geometry.PointCloud()
        cpc.points = o3d.utility.Vector3dVector(cent)
        dist = np.asarray(cpc.compute_point_cloud_distance(pcd))
        face_ok = dist < 3 * vox
        vids = np.unique(F[face_ok]); vmap = np.full(len(V), -1); vmap[vids] = np.arange(len(vids))
        mesh.triangles = o3d.utility.Vector3iVector(vmap[F[face_ok]])
        mesh.vertices = o3d.utility.Vector3dVector(V[vids])
        if len(Col):
            mesh.vertex_colors = o3d.utility.Vector3dVector(Col[vids])
        print(f"外壳裁剪: {len(F):,} → {int(face_ok.sum()):,} 面")
        mesh = mesh.simplify_quadric_decimation(max(50000, int(len(np.asarray(mesh.triangles)) * 0.1)))
        om = os.path.join(ws, "dense", "da_mesh.ply")
        o3d.io.write_triangle_mesh(om, mesh)
        print("网格已写:", om, round(os.path.getsize(om) / 1048576, 1), "MB")


if __name__ == "__main__":
    main()
