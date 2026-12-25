#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
COLMAP 实景三维重建流水线（倾斜摄影/多视角影像 -> 三维模型）
用法:
    python scripts/reconstruct.py --image_path <图片目录> --workspace <工作目录>

流程: 特征提取 -> 特征匹配 -> 稀疏重建(SfM) -> 图像去畸变 -> 稠密重建(MVS) -> 点云融合 -> 泊松网格化

本脚本只是"调度器"：所有计算都由 tools/colmap 下的 colmap.exe 子进程完成，
Python 负责拼命令行参数、按顺序执行、任一步失败立即中断（check=True）。
各步产物都落在 workspace 内，可反复从中间步骤续跑。
"""
import argparse
import os
import subprocess
import sys

# Windows 下输出重定向到文件时，避免中文/emoji 触发 GBK 编码错误
# （某些 Python 环境下 reconfigure 不可用，故用 try 包裹兜底）
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# 定位脚本所在目录 -> 推算项目根 -> COLMAP 可执行文件的固定位置
# 即要求目录结构为: <项目根>/scripts/此文件 与 <项目根>/tools/colmap/bin/colmap.exe
HERE = os.path.dirname(os.path.abspath(__file__))
COLMAP = os.path.normpath(os.path.join(HERE, "..", "tools", "colmap", "bin", "colmap.exe"))


def run(step, *args):
    """打印可读的分隔日志后执行一条 COLMAP 命令。

    step: 仅用于日志显示的步骤名
    args: 传给 colmap.exe 的命令行参数（第一个是子命令，如 feature_extractor）
    check=True: 子进程返回非零退出码时抛 CalledProcessError，整条流水线立即停止，
                避免带着错误结果继续跑后面的步骤。
    """
    cmd = [COLMAP, *args]
    print(f"\n{'=' * 64}\n[{step}]\n$ {' '.join(cmd)}\n{'=' * 64}", flush=True)
    subprocess.run(cmd, check=True)


def main():
    # ---------------- 命令行参数 ----------------
    p = argparse.ArgumentParser(description="COLMAP 实景三维重建流水线")
    p.add_argument("--image_path", required=True, help="输入影像目录")
    p.add_argument("--workspace", required=True, help="工作/输出目录")
    p.add_argument("--camera_model", default="SIMPLE_RADIAL", help="相机模型(默认 SIMPLE_RADIAL)")
    # 单相机假设：所有照片来自同一台相机（同一架无人机一次飞行），
    # 共用一组内参可显著增加约束、提高 SfM 稳定性；换相机拍摄时应设 0。
    p.add_argument("--single_camera", type=int, default=1, help="是否假设所有照片同一相机(默认1)")
    p.add_argument("--target_face_ratio", default="0.1", help="网格简化目标三角面比例(默认0.1)")
    # 焦距先验：COLMAP 无 EXIF 时默认按"最长边的 1.2 倍"猜测焦距（约等效
    # 广角相机），对竖拍/长焦手机照片偏差大，会导致初始内参错误、注册失败率升高。
    p.add_argument("--focal_factor", default=None,
                   help="无EXIF时的焦距初值系数(相对最长边)，手机竖拍一般 0.75；不指定则用COLMAP默认1.2")
    args = p.parse_args()

    # 统一转成绝对路径：COLMAP 子进程的工作目录与本脚本一致，用相对路径容易出错
    image_path = os.path.abspath(args.image_path)
    ws = os.path.abspath(args.workspace)
    os.makedirs(ws, exist_ok=True)

    if not os.path.isfile(COLMAP):
        sys.exit(f"找不到 COLMAP 可执行文件: {COLMAP}")

    # COLMAP 流水线的标准目录约定：
    #   database.db —— SQLite 特征库（特征点+匹配结果都存这里）
    #   sparse/     —— SfM 稀疏模型（mapper 会输出 sparse/0、sparse/1... 每个是一个子模型）
    #   dense/      —— 去畸变图像 + MVS 深度图 + 融合点云/网格
    db = os.path.join(ws, "database.db")
    sparse = os.path.join(ws, "sparse")
    dense = os.path.join(ws, "dense")

    # 1. 特征提取 (SIFT, GPU)
    #    对每张图检测 SIFT 关键点并计算描述子；同时按 camera_model 建立相机
    #    内参模型（SIMPLE_RADIAL = 焦距+主点+1个径向畸变，适合无人机/手机）。
    #    GPU 加速提特征对上千张照片来说能省大量时间。
    feat_args = ["feature_extractor",
        "--image_path", image_path,
        "--database_path", db,
        "--ImageReader.camera_model", args.camera_model,
        "--ImageReader.single_camera", str(args.single_camera),
        "--FeatureExtraction.use_gpu", "1",
        "--FeatureExtraction.gpu_index", "0"]
    if args.focal_factor:
        # 仅当用户显式给出系数时才覆盖 COLMAP 默认值
        feat_args += ["--ImageReader.default_focal_length_factor", args.focal_factor]
    run("1. 特征提取 SIFT (GPU)", *feat_args)

    # 2. 特征匹配 (GPU)
    #    exhaustive_matcher：两两匹配全部图片，O(n^2)。适合几十到几百张的
    #    小场景；上千张应改 sequential_matcher/vocabulary_tree_matcher。
    #    匹配结果经几何验证（本质矩阵内点计数）后写入数据库。
    run("2. 特征匹配 (GPU)", "exhaustive_matcher",
        "--database_path", db,
        "--FeatureMatching.use_gpu", "1",
        "--FeatureMatching.gpu_index", "0")

    # 3. 稀疏重建 (SfM)
    #    增量式运动恢复结构：先挑两张像对初始化，逐步注册相机、三角化稀疏点、
    #    捆绑调整。输出 sparse/0、sparse/1 ...（每张图归属的子模型；理想情况
    #    只得到 1 个完整模型，分裂说明重叠不足或匹配太弱）。
    os.makedirs(sparse, exist_ok=True)
    run("3. 稀疏重建 SfM", "mapper",
        "--database_path", db,
        "--image_path", image_path,
        "--output_path", sparse)

    # 4. 图像去畸变
    #    按第 3 步标定的相机畸变参数生成"针孔+无畸变"的新图像，
    #    并把稀疏模型/相机参数一并写入 dense/sparse，供 MVS 使用。
    #    固定用 sparse/0（第一个子模型 = 注册图像最多的主模型）。
    run("4. 图像去畸变", "image_undistorter",
        "--image_path", image_path,
        "--input_path", os.path.join(sparse, "0"),
        "--output_path", dense)

    # 5. 稠密重建 (MVS, GPU)
    #    PatchMatch 立体匹配：对每张参考图在其邻近视图上估计逐像素深度图。
    #    这是整个流程最耗时、显存需求最高的一步。
    run("5. 稠密重建 MVS (GPU)", "patch_match_stereo",
        "--workspace_path", dense,
        "--workspace_format", "COLMAP",
        "--PatchMatchStereo.gpu_index", "0")

    # 6. 点云融合
    #    把所有深度图反投影到世界系并按一致性合并成带颜色的稠密点云。
    #    input_type=geometric 只用几何深度图（若跑了照片级 MVS 则用 photometric）。
    run("6. 点云融合", "stereo_fusion",
        "--workspace_path", dense,
        "--workspace_format", "COLMAP",
        "--input_type", "geometric",
        "--output_path", os.path.join(dense, "fused.ply"))

    # 7. 泊松网格化
    #    Screened Poisson 曲面重建：由(带法向的)点云隐式拟合封闭表面再切网格。
    #    表面光滑、水密，但会把噪声点也"糊"成假面——所以后面要清理。
    run("7. 泊松网格化", "poisson_mesher",
        "--input_path", os.path.join(dense, "fused.ply"),
        "--output_path", os.path.join(dense, "meshed-poisson.ply"))

    # 8. 网格简化 (LOD)
    #    边折叠(qem)减面到原始面数的 target_face_ratio 倍（默认 10%）。
    #    泊松网格动辄几百万面，简化后才能实时浏览/网页加载；
    #    interpolate_colors=1 让顶点颜色在折叠时插值保留，避免颜色丢失。
    simplified = os.path.join(dense, "meshed-simplified.ply")
    run("8. 网格简化 LOD", "mesh_simplifier",
        "--input_path", os.path.join(dense, "meshed-poisson.ply"),
        "--output_path", simplified,
        "--MeshSimplification.target_face_ratio", args.target_face_ratio,
        "--MeshSimplification.interpolate_colors", "1")

    # 9. 纹理映射（贴图，产出彩色模型 + 纹理图集）
    #    mesh_texturer 把原始照片的颜色烘焙到一张纹理图集(texture.png)上，
    #    输出带 UV 坐标的 mesh.ply。与"顶点着色"(4color_and_clean.py)相比，
    #    纹理方案细节更丰富，但可能出现接缝与覆盖空洞。
    textured_dir = os.path.join(dense, "textured")
    os.makedirs(textured_dir, exist_ok=True)
    run("9. 纹理映射", "mesh_texturer",
        "--workspace_path", dense,
        "--input_path", simplified,
        "--output_path", textured_dir)

    # 汇总所有产物路径，方便直接拿去查看/评估
    print("\n" + "=" * 64)
    print("✅ 重建完成！产物：")
    print("  稀疏模型(SfM):      ", sparse)
    print("  稠密点云(MVS):      ", os.path.join(dense, "fused.ply"))
    print("  网格模型(高精度):   ", os.path.join(dense, "meshed-poisson.ply"))
    print("  网格模型(简化LOD):  ", simplified)
    print("  纹理模型(实景三维): ", textured_dir)
    print("=" * 64)


if __name__ == "__main__":
    main()
