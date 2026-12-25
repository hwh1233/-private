#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""网格后处理脚本：连通域清理 + 重力方向转正 + 点云颜色迁移。

解决三个实际痛点：
  1) 泊松重建的悬浮碎片噪声  -> 只保留大连通域
  2) COLMAP 世界坐标系朝向随机 -> 用相机位姿求重力方向并转正(Y朝上)
  3) 纹理图集有黑缝/覆盖率低 -> 直接把稠密点云的颜色迁移到网格顶点
用法:
    python scripts/color_and_clean.py --workspace workspace/xxx --out outputs/xxx_colored.ply

输入约定（由 2reconstruct.py 产出）：
    dense/meshed-simplified.ply —— 待清理的简化网格
    dense/fused.ply             —— 带颜色的稠密点云（颜色来源）
    dense/sparse 或 sparse/0    —— 稀疏模型（相机位姿，用于求重力方向）
"""
import argparse
import os
import struct
import sys

import numpy as np
import open3d as o3d  # 几何处理库：读网格/点云、连通域分析、KDTree 近邻查询

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def gravity_up(sparse_dir):
    """由全部注册相机的朝向求场景平均'上'方向(COLMAP 相机 Y 轴朝下)。

    原理：COLMAP 的重力约定是相机坐标系 Y 轴指向下方（照片"往下"）。
    对每张已注册图像，cam_from_world 的旋转 R 把世界向量变到相机系，
    其转置 R^T 把相机向量变回世界系。因此相机系中的"下" (0,-1,0)
    经 R^T 变到世界系就是该视图的"上"方向。对所有取平均（航拍时相机
    近似水平，多数视图的上方向接近一致，均值即场景重力反方向），
    用成百上千个位姿平均可显著压掉单张倾斜带来的误差。
    """
    import pycolmap  # COLMAP 模型的 Python 绑定
    rec = pycolmap.Reconstruction(sparse_dir)
    ups = []
    for img_id in rec.reg_image_ids():  # 只统计注册成功的图像
        cfw = rec.image(img_id).cam_from_world
        if callable(cfw):
            cfw = cfw()  # 兼容 pycolmap 新版本：属性可能是可调用对象
        R = np.array(cfw.rotation.matrix())  # 3x3 旋转矩阵 (world->camera)
        ups.append(R.T @ np.array([0.0, -1.0, 0.0]))  # camera 的 -Y -> world 的"上"
    up = np.mean(ups, axis=0)
    return up / np.linalg.norm(up)  # 归一化为单位向量


def rotation_align(up, target):
    """Rodrigues 公式：构造把单位向量 up 旋转到 target 的最短旋转矩阵。

    R = I + [v]_x + [v]_x^2 * (1-c)/(v·v)，
    其中 v = up × target（旋转轴×sinθ），c = up · target（=cosθ），
    [v]_x 是 v 的反对称矩阵（叉积算子）。该旋转绕 up×target 轴把 up
    转进 target，且不引入多余自旋，是"姿态对齐"的标准做法。
    """
    v = np.cross(up, target)
    c = float(up @ target)
    if np.linalg.norm(v) < 1e-8:
        # 两向量平行：同向无需旋转；反向时叉积退化，任选一条垂直轴转 180°
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])  # [v]_x
    return np.eye(3) + vx + vx @ vx * ((1 - c) / (v @ v))


def main():
    ap = argparse.ArgumentParser(description="网格清理/转正/着色")
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--out", required=True, help="输出带色 PLY 路径")
    # 面数少于此阈值的连通域视为噪声碎片删除；同时保留最大域 5% 以上的域
    ap.add_argument("--min_cluster_faces", type=int, default=20000, help="连通域保留下限(面数)")
    args = ap.parse_args()
    ws = os.path.abspath(args.workspace)
    dense = os.path.join(ws, "dense")

    mesh_path = os.path.join(dense, "meshed-simplified.ply")
    fused_path = os.path.join(dense, "fused.ply")
    # 稀疏模型目录：优先去畸变后的 dense/sparse，退回原始 sparse/0
    sparse_dir = next((p for p in (os.path.join(dense, "sparse"), os.path.join(ws, "sparse", "0"))
                       if os.path.isdir(p)), None)
    for p in (mesh_path, fused_path, sparse_dir):
        if not p:
            sys.exit(f"缺少文件: {p}")

    # ---------- 第 1 步：连通域清理（去悬浮碎片） ----------
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    # cluster_connected_triangles: 面片按"共享边"聚类，返回(每面的域标签, 每域面数)
    res = mesh.cluster_connected_triangles()
    labels, counts = np.asarray(res[0]), np.asarray(res[1])
    # 保留条件：域面数 >= max(固定阈值, 最大域的5%)。
    # 取两者最大值可同时适应大模型（阈值过小滤不干净）和小模型（阈值过大全被删光）。
    keep = np.isin(labels, np.where(counts >= max(args.min_cluster_faces, counts.max() * 0.05))[0])
    # 手动压缩网格：收集保留面的顶点索引 -> 重建连续顶点表并映射面索引，
    # 删除悬空顶点（比交给 open3d remove_unreferenced_vertices 更可控）
    F0 = np.asarray(mesh.triangles)   # 原始面表 (M,3)，值是顶点索引
    V0 = np.asarray(mesh.vertices)    # 原始顶点表 (N,3)
    vids = np.unique(F0[keep])                 # 保留面实际用到的顶点
    vmap = np.full(len(V0), -1)                # 旧索引 -> 新索引，-1 表示被删
    vmap[vids] = np.arange(len(vids))          # 按升序重编号
    V, F = V0[vids], vmap[F0[keep]]            # 用花式索引一次性完成压缩
    print(f"连通域 {len(counts)} 个 -> 清理后 {len(V)} 顶点 / {len(F)} 面 (删除 {len(F0) - len(F)} 碎片面)")

    # ---------- 第 2 步：按重力方向转正 ----------
    # 行向量约定：点乘旋转矩阵的转置等价于 R @ p（列向量约定）
    V = V @ rotation_align(gravity_up(sparse_dir), np.array([0.0, 1.0, 0.0])).T
    print("已按重力方向转正 (Y 朝上)")

    # ---------- 第 3 步：点云颜色迁移到网格顶点 ----------
    # 对每个网格顶点，在稠密点云里找最近的 1 个点取其颜色。
    # 相比纹理图集烘焙：无接缝、100% 覆盖，代价是颜色分辨率受限于网格密度。
    pcd = o3d.io.read_point_cloud(fused_path)
    cols = np.asarray(pcd.colors)        # 点云 RGB，范围 [0,1]
    tree = o3d.geometry.KDTreeFlann(pcd)  # KDTree：O(log n) 最近邻查询
    out = np.zeros((len(V), 3))
    for i in range(len(V)):
        # 返回 (命中数, 点索引数组, 距离数组)；取最近 1 个点的颜色
        k, idx, _ = tree.search_knn_vector_3d(V[i], 1)
        if k > 0:
            out[i] = cols[idx[0]]
    # 钳制到 [0,1] 再量化成 0~255 的 uint8（PLY uchar 颜色分量要求）
    vc = (np.clip(out, 0, 1) * 255).astype(np.uint8)

    # ---------- 第 4 步：手写二进制 PLY 输出 ----------
    # 不用 open3d 的 write 是为了精确控制格式（vertex float + uchar RGB,
    # binary_little_endian，各类查看器/引擎兼容性最好）。
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        # 文本头部：声明元素数量与每元素属性（必须与下面写入的二进制字节严格对应）
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\n").encode())
        f.write(b"property float x\nproperty float y\nproperty float z\n"
                b"property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write((f"element face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
        # 顶点区：每个顶点 3*float32 + 3*uint8 = 15 字节（struct 自动对齐关闭，
        # "<" 前缀表示小端且紧凑排布，与头部声明的 binary_little_endian 一致）
        for x, y, z, r, g, b in zip(V[:, 0], V[:, 1], V[:, 2], vc[:, 0], vc[:, 1], vc[:, 2]):
            f.write(struct.pack("<fffBBB", float(x), float(y), float(z), int(r), int(g), int(b)))
        # 面区：1 字节顶点数(恒为3) + 3 个 int32 顶点索引（<B3i = 13 字节/面）
        for tri in F:
            f.write(struct.pack("<B3i", 3, int(tri[0]), int(tri[1]), int(tri[2])))
    print("已输出:", args.out, round(os.path.getsize(args.out) / 1024 / 1024, 1), "MB")


if __name__ == "__main__":
    main()
