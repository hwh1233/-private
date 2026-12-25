#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""消融对比实验脚本：定量回答"去掉本研究的创新方法，结果会怎样"。

实验A（创新点一·质量门控）：
    向合格影像注入重复/模糊片模拟真实原始数据（或用 --src_raw 指定真实原始目录），
    对比"直接重建"与"经 1prepare_dataset.py 门控（去重+剔除模糊）后重建"，
    考察输入张数、注册率、子模型分裂数、重投影误差与总耗时。
实验B（创新点一·焦距先验）：
    无 EXIF 影像分别以 --focal_factor 0.75 与 COLMAP 默认(1.2×最长边)重建，
    比较 SfM 注册数与重投影误差。注意：若数据集本身有 EXIF 焦距则此组无意义。
实验C（创新点三·着色方案）：
    同一重建模型下对比"COLMAP 纹理图集"与"稠密点云颜色迁移顶点着色"：
    纹理方案按面采样 UV 判定是否贴到有效颜色（黑区=未覆盖）；
    顶点着色方案按网格顶点到稠密点云的最近距离判定着色可用率。
    本实验可 --reuse_C 直接复用已跑完的 workspace，不需要重新重建。

用法示例：
    python scripts/7ablation.py --image_path data/sceaux_castle/clean \
        --base workspace/ablation --exp c --reuse_C workspace/sceaux_castle
    python scripts/7ablation.py --image_path data/mug/images \
        --base workspace/ablation --exp a,b            # 完整消融,单组数小时
    先加 --dry_run 查看全部命令再实跑。

产物：workspace/ablation/ablation_report.md（论文实验章节可直接引用）
"""
import argparse
import os
import random
import re
import shutil
import subprocess
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
try:
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))          # scripts 目录
ROOT = os.path.normpath(os.path.join(HERE, ".."))          # 项目根
COLMAP = os.path.join(ROOT, "tools", "colmap", "bin", "colmap.exe")
PY = sys.executable
DRY = False                                                 # --dry_run 时置 True
EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")  # 与 1prepare 保持一致


# ---------------------------------------------------------------- 基础工具 --
def sh(cmd, show=True):
    """执行一条命令；dry_run 模式只打印不执行。返回(是否真实执行, 耗时秒)。"""
    if show:
        print("$", " ".join(str(c) for c in cmd), flush=True)
    if DRY:
        return False, 0.0
    t0 = time.time()
    subprocess.run([str(c) for c in cmd], check=True)
    return True, time.time() - t0


def count_images(d):
    """统计目录内图片文件数（不递归）。"""
    if not os.path.isdir(d):
        return 0
    return sum(1 for f in os.listdir(d) if f.lower().endswith(EXTS))


def ply_head(path):
    """只读 PLY 文件头解析顶点数/面数/大小（几 GB 的网格也瞬间完成,不加载几何）。"""
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        head = f.read(2000).decode("utf-8", errors="replace")
    nv = re.search(r"element vertex (\d+)", head)
    nf = re.search(r"element face (\d+)", head)
    return {"顶点": int(nv.group(1)) if nv else None,
            "面": int(nf.group(1)) if nf else None,
            "大小MB": round(os.path.getsize(path) / 1048576, 1)}


def model_stats(ws):
    """从 workspace 提取 SfM 指标：注册数/重投影误差/子模型数。

    模型目录优先取 dense/sparse（image_undistorter 复制过来、真正用于建密的
    主模型），退回 sparse/ 下编号最小的子模型。子模型数= sparse/ 下含 .bin
    文件的子目录个数，>1 说明场景碎裂（重叠不足/匹配太弱/坏片干扰）。
    """
    sparse = os.path.join(ws, "sparse")
    subs = []
    if os.path.isdir(sparse):
        subs = sorted(n for n in os.listdir(sparse)
                      if os.path.isdir(os.path.join(sparse, n))
                      and any(f.endswith(".bin")
                              for f in os.listdir(os.path.join(sparse, n))))
    path = os.path.join(ws, "dense", "sparse")
    if not os.path.isdir(path):
        path = os.path.join(sparse, subs[0]) if subs else None
    reg = err = None
    if path:
        out = subprocess.run([COLMAP, "model_analyzer", "--path", path],
                             capture_output=True, text=True,
                             encoding="utf-8", errors="replace")
        txt = out.stdout + out.stderr
        m = re.search(r"Registered images:\s*([\d.]+)", txt)
        reg = float(m.group(1)) if m else None
        m = re.search(r"Mean reprojection error:\s*\[(-?[\d.]+)\] px", txt) or \
            re.search(r"Mean reprojection error:\s*([\d.]+)", txt)
        err = float(m.group(1)) if m else None
    return {"registered": reg, "error": err, "submodels": len(subs) if subs else (1 if reg else 0)}


def reconstruct(images, ws, extra=()):
    """调 2reconstruct.py 跑完整流水线，返回(耗时秒, 是否成功)。

    故意不用 check=True：消融实验里"对照组跑不完/跑崩了"本身就是结论,
    失败时记录并继续跑其余组,最后汇总在报告里。
    """
    cmd = [PY, os.path.join(HERE, "2reconstruct.py"),
           "--image_path", images, "--workspace", ws, *extra]
    print(f"\n----- 重建 -> {ws} {' '.join(extra)} -----", flush=True)
    if DRY:
        print("$", " ".join(str(c) for c in cmd))
        return 0.0, True
    t0 = time.time()
    rc = subprocess.run([str(c) for c in cmd]).returncode
    if rc != 0:
        print(f"⚠ 该组重建未完成(exit {rc})——对照组失败同样是消融结论")
    return time.time() - t0, rc == 0


# ---------------------------------------------------------------- 实验 A --
def build_degraded(src, dst, dup_ratio, blur_ratio, seed=42):
    """把干净影像集复制成"模拟原始照片目录"：注入重复片与模糊片。

    重复片：字节完全相同的副本（文件名不同）——考察 MD5 去重；
    模糊片：高斯模糊副本（半径随分辨率自适应）——考察拉普拉斯方差检测。
    固定随机种子保证实验可复现。
    """
    from PIL import Image, ImageFilter
    os.makedirs(dst, exist_ok=True)
    files = sorted(f for f in os.listdir(src) if f.lower().endswith(EXTS))
    if not files:
        sys.exit(f"源目录无图片: {src}")
    rng = random.Random(seed)
    if DRY:  # 预演模式不真正复制文件,只报计划
        return dst
    for f in files:                                   # 1) 原样入库
        shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
    dups = rng.sample(files, max(1, int(len(files) * dup_ratio)))
    for f in dups:                                    # 2) 内容级重复
        shutil.copy2(os.path.join(src, f), os.path.join(dst, "dup_" + f))
    rest = [f for f in files if f not in set(dups)]
    blrs = rng.sample(rest, max(1, int(len(rest) * blur_ratio))) if rest else []
    for f in blrs:                                    # 3) 注入模糊
        im = Image.open(os.path.join(src, f))
        r = max(4, min(im.size) // 150)               # 模糊半径与分辨率成比例
        im.filter(ImageFilter.GaussianBlur(r)).save(
            os.path.join(dst, "blur_" + os.path.splitext(f)[0] + ".jpg"), quality=95)
    print(f"劣化目录: {dst}（{len(files)} 原 + {len(dups)} 重复 + {len(blrs)} 模糊）")
    return dst


def exp_a(args, base, rep):
    """质量门控消融：劣化目录直接重建 vs 门控后重建。"""
    if args.src_raw:
        raw = os.path.abspath(args.src_raw)
        print("使用真实原始照片目录:", raw)
    else:
        raw = build_degraded(os.path.abspath(args.image_path),
                             os.path.join(base, "A_degraded"),
                             args.dup_ratio, args.blur_ratio)
    # --- 对照组：不经任何预处理,直接重建 ---
    ws1 = os.path.join(base, "A_nogate")
    t1, ok1 = reconstruct(raw, ws1)
    # --- 实验组：先门控（去重+剔除模糊,不缩放）再重建 ---
    filtered = os.path.join(base, "A_filtered", "images")
    sh([PY, os.path.join(HERE, "1prepare_dataset.py"), "--src", raw,
        "--dst", filtered, "--drop_blur", "--min_blur", args.min_blur,
        "--report", os.path.join(base, "A_filtered", "quality_report.md")])
    t2, ok2 = reconstruct(filtered, os.path.join(base, "A_gate"))
    # --- 汇总表 ---
    rows = []
    for name, imgdir, ws, secs, ok in (("直接重建(无门控)", raw, ws1, t1, ok1),
                                       ("门控后重建", filtered, os.path.join(base, "A_gate"), t2, ok2)):
        n_in, st = count_images(imgdir), model_stats(ws)
        reg = int(st["registered"]) if st["registered"] else ("失败" if not ok else "-")
        rate = f'{100 * st["registered"] / n_in:.1f}%' if st["registered"] and n_in else "-"
        rows.append((name, n_in, reg,
                     rate, st["submodels"],
                     f'{st["error"]:.3f}' if st["error"] else "-", f"{secs/60:.1f} min"))
    rep += ["", "## 实验A：影像质量门控（创新点一）", "",
            "| 方案 | 输入张数 | 注册数 | 注册率 | 子模型数 | 重投影误差px | 总耗时 |",
            "|---|---|---|---|---|---|---|"]
    rep += [f"| {a} | {b} | {c} | {d} | {e} | {f} | {g} |" for a, b, c, d, e, f, g in rows]
    rep += ["", "> 预期：注入的重复/模糊片会摊薄注册率、拉长匹配耗时（匹配量 O(n²)），"
          "门控组以少量剔除换取更稳的空三与更短耗时。"]


# ---------------------------------------------------------------- 实验 B --
def exp_b(args, base, rep):
    """焦距先验消融：focal_factor=0.75 vs COLMAP 默认 1.2。"""
    variants = [(f"--focal_factor {args.focal}", ["--focal_factor", args.focal]),
                ("默认(1.2×最长边)", [])]
    rows = []
    for tag, extra in variants:
        ws = os.path.join(base, "B_" + re.sub(r"\W+", "", tag))
        secs, ok = reconstruct(os.path.abspath(args.image_path), ws, extra)
        st = model_stats(ws)
        reg = int(st["registered"]) if st["registered"] else ("失败" if not ok else "-")
        rows.append((tag, reg,
                     st["submodels"],
                     f'{st["error"]:.3f}' if st["error"] else "-", f"{secs/60:.1f} min"))
    rep += ["", f"## 实验B：无EXIF焦距先验整定（创新点一, 系数={args.focal}）",
            "", "> 前提：本组仅在影像无 EXIF 焦距时有效（有 EXIF 时两种取法结果相同）。",
            "", "| 焦距先验 | 注册数 | 子模型数 | 重投影误差px | 总耗时 |",
            "|---|---|---|---|---|"]
    rep += [f"| {a} | {b} | {c} | {d} | {e} |" for a, b, c, d, e in rows]


# ---------------------------------------------------------------- 实验 C --
def read_colmap_textured_uv(mp):
    """手工解析 COLMAP mesh_texturer 输出 PLY 的每面 UV（返回 (F,3,2) 数组）。

    为什么不借 open3d/trimesh：mesh_texturer 把纹理坐标写成 PLY 自定义属性
        element face N
        property list uchar int   vertex_indices   (13 字节/面)
        property list uchar float texcoord         (25 字节/面, 6 个 float=3 组 UV)
    主流库对该命名的支持参差,直接按固定字节布局解析最可靠。顶点块假定为
    x/y/z 三个 float32（12 字节/顶点）,与 mesh_texturer 输出一致。
    """
    with open(mp, "rb") as f:
        raw = f.read()
    # 注意：Windows 版 COLMAP 在 end_header 后写的是 \r\n,不能按固定字符串找数据起点,
    # 改为定位 end_header 后再吞掉到行尾的所有空白字节
    head_end = raw.find(b"end_header")
    if head_end < 0:
        return None
    p = head_end + len(b"end_header")
    while p < len(raw) and raw[p] in (13, 10):
        p += 1
    head = raw[:head_end].decode("ascii", errors="replace")
    m = re.search(r"element vertex (\d+)", head)
    mf = re.search(r"element face (\d+)", head)
    if not (m and mf) or "texcoord" not in head:
        return None
    nv, nf = int(m.group(1)), int(mf.group(1))
    data0 = p                                          # 已跳过 end_header 行的换行符
    # 面块的结构化视图:手工指定偏移,避免 numpy 自动对齐插 padding
    dt = np.dtype({"names": ["c1", "idx", "c2", "tc"],
                   "formats": ["u1", "<i4", "u1", ("<f4", (6,))],   # tc=6 个 float:3 组 UV
                   "offsets": [0, 1, 13, 14], "itemsize": 38})
    need = data0 + nv * 12 + nf * 38
    if len(raw) < need:
        return None
    faces = np.frombuffer(raw, dtype=dt, count=nf, offset=data0 + nv * 12)
    if not (faces["c1"] == 3).all() or not (faces["c2"] == 6).all():
        return None                                   # 与假定布局不符
    return faces["tc"].reshape(nf, 6).reshape(nf, 3, 2)


def texture_face_coverage(ws):
    """纹理图集的面级覆盖率：mesh_texturer 产物按 UV 采样贴图,全黑即未覆盖。

    对每个三角形取 3 个角点 UV + 重心 UV 共 4 处,每处同时尝试 (u,v) 与 (u,1-v)
    两种纵轴约定（不同工具对 V 轴方向定义相反,取"任一命中"更稳健）；
    4 处采样亮度均 ≤8/255 判为未覆盖面（黑斑/空洞——相机从未拍到的表面）。
    返回 (覆盖率0~1, 说明) 或 (None, 原因)。
    """
    from PIL import Image
    mp = os.path.join(ws, "dense", "textured", "mesh.ply")
    tp = os.path.join(ws, "dense", "textured", "texture.png")
    if not (os.path.isfile(mp) and os.path.isfile(tp)):
        return None, "缺纹理产物(未跑第9步)"
    uv3 = read_colmap_textured_uv(mp)
    if uv3 is None:
        return None, "PLY 纹理坐标解析失败"
    nface = len(uv3)
    img = np.asarray(Image.open(tp).convert("L"), dtype=np.float64)
    H, W = img.shape

    def bright(x, y):
        """向量化采样:该 UV 位置在 (u,v)/(u,1-v) 任一约定下是否贴到了有效颜色。"""
        inb = (x >= 0) & (x < W) & (y >= 0) & (y < H)   # 越界采样按未覆盖计
        xi = np.clip(x, 0, W - 1).astype(np.int64)
        y1 = np.clip(y, 0, H - 1).astype(np.int64)
        y2 = np.clip(H - 1 - y, 0, H - 1).astype(np.int64)  # V 轴反向的备用约定
        return inb & ((img[y1, xi] > 8) | (img[y2, xi] > 8))

    uv = uv3.reshape(-1, 2)                             # 3F 行 (u,v)
    per_uv = bright(uv[:, 0] * (W - 1), uv[:, 1] * (H - 1))
    cen = uv3.mean(axis=1)                              # 重心采样(每面 1 次)
    per_cen = bright(cen[:, 0] * (W - 1), cen[:, 1] * (H - 1))
    cov = per_uv.reshape(-1, 3).any(axis=1) | per_cen
    return float(cov.mean()), f"{int(cov.sum())}/{nface} 面有有效纹理"


def vertex_color_coverage(ws):
    """顶点着色覆盖率：清理前简化网格顶点到 fused.ply 的最近邻距离统计。

    距离 < 场景对角线的 0.2% 视为"附近有稠密点可取色"。颜色迁移是全局 KDTree
    最近邻,理论上只要有稠密点覆盖即可着色,这里量化其实际覆盖比例,
    与纹理图集的面级覆盖率形成同口径对比。
    """
    import open3d as o3d
    mp = os.path.join(ws, "dense", "meshed-simplified.ply")
    fp = os.path.join(ws, "dense", "fused.ply")
    if not (os.path.isfile(mp) and os.path.isfile(fp)):
        return None, "缺 meshed-simplified.ply / fused.ply"
    mesh = o3d.io.read_triangle_mesh(mp)
    pcd = o3d.io.read_point_cloud(fp)
    V = o3d.geometry.PointCloud(); V.points = mesh.vertices
    d = np.asarray(V.compute_point_cloud_distance(pcd))   # C++ 层最近邻,快
    diag = float(np.linalg.norm(np.asarray(pcd.get_max_bound()) -
                                np.asarray(pcd.get_min_bound())))
    frac = float((d < 0.002 * diag).mean())
    return frac, f"顶点到稠密点云最近距中位数 {np.median(d):.4f}m (场景尺度 {diag:.1f}m)"


def exp_c(args, base, rep):
    """着色方案消融：纹理图集 vs 顶点着色。优先复用已完成的 workspace。"""
    ws = os.path.abspath(args.reuse_C) if args.reuse_C else os.path.join(base, "C")
    if not os.path.isdir(ws) or not os.path.isfile(
            os.path.join(ws, "dense", "meshed-simplified.ply")):
        print("无现成模型,重建中……")
        reconstruct(os.path.abspath(args.image_path), ws)
    # 顶点着色模型（若未生成则现跑 4color_and_clean）
    colored = os.path.join(ws, "ablation_colored.ply")
    if not os.path.isfile(colored):
        sh([PY, os.path.join(HERE, "4color_and_clean.py"), "--workspace", ws,
            "--out", colored])
    tcov, tnote = texture_face_coverage(ws)
    vcov, vnote = vertex_color_coverage(ws)
    size = lambda p: round(os.path.getsize(p) / 1048576, 1) if os.path.isfile(p) else "-"
    rep += ["", "## 实验C：着色方案对比（创新点三）", "",
            f"> 模型来源 workspace: `{ws}`",
            "", "| 方案 | 覆盖率 | 产物大小 | 指标口径 |", "|---|---|---|---|",
            f"| 纹理图集 mesh_texturer | "
            + (f"{tcov*100:.1f}%（{tnote}）" if tcov is not None else f"不可测（{tnote}）")
            + f" | {size(os.path.join(ws,'dense','textured','mesh.ply'))} MB | 按面采样UV,全黑判未覆盖 |",
            f"| 点云颜色迁移顶点着色 | "
            + (f"{vcov*100:.1f}%（{vnote}）" if vcov is not None else f"不可测（{vnote}）")
            + f" | {size(colored)} MB | 顶点到稠密点云最近邻距离阈值 |"]
    return rep


# ------------------------------------------------------------------ 主流程 --
def main():
    global DRY
    ap = argparse.ArgumentParser(description="消融对比实验")
    ap.add_argument("--image_path", required=True,
                    help="规范影像目录(如 data/xxx/clean),A/B/C 共用")
    ap.add_argument("--base", default="workspace/ablation", help="实验根目录")
    ap.add_argument("--exp", default="a,b,c", help="要跑的实验组,如 a 或 c")
    ap.add_argument("--src_raw", default="", help="实验A可用的真实原始照片目录")
    ap.add_argument("--dup_ratio", type=float, default=0.2, help="A组注入重复片比例")
    ap.add_argument("--blur_ratio", type=float, default=0.1, help="A组注入模糊片比例")
    ap.add_argument("--focal", default="0.75", help="B组焦距先验系数")
    # 门控清晰度阈值:光滑弱纹理主体(如杯子)真实片也可能低至~10,需调低
    # 使 --drop_blur 只剔除人工劣化片,不误删真实照片(城堡等富纹理场景用默认25)
    ap.add_argument("--min_blur", default="25", help="A组门控清晰度下限")
    ap.add_argument("--reuse_C", default="", help="C组复用的已完成 workspace")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    DRY = args.dry_run

    base = os.path.abspath(args.base)
    os.makedirs(base, exist_ok=True)
    exps = [e.strip().lower() for e in args.exp.split(",") if e.strip()]

    rep = [f"# 消融对比实验报告（{os.path.basename(os.path.abspath(args.image_path))}）",
           "", f"生成时间: {time.strftime('%Y-%m-%d %H:%M')}"
           f"　实验组: {'、'.join(exps)}　模式: {'dry_run(仅命令)' if DRY else '实跑'}"]
    if "a" in exps:
        exp_a(args, base, rep)
    if "b" in exps:
        exp_b(args, base, rep)
    if "c" in exps:
        rep = exp_c(args, base, rep)

    out = os.path.join(base, "ablation_report.md")
    if DRY:
        print("\n".join(rep))
        print("\n[dry_run] 以上命令未执行。")
    else:
        with open(out, "w", encoding="utf-8") as f:
            f.write("\n".join(rep) + "\n")
        print("\n".join(rep))
        print("\n报告已保存:", out)


if __name__ == "__main__":
    main()
