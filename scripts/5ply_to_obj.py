#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 COLMAP 纹理网格 PLY（带 TextureFile + 每面 texcoord）转成 OBJ + MTL，
方便用 MeshLab / Blender / 网页 three.js 查看。
用法: python scripts/ply_to_obj.py <mesh.ply> <输出目录> <输出名> [稀疏模型目录]

为什么手写解析而不走 open3d：COLMAP mesh_texturer 输出的 PLY 在每个"面"上
带 6 个 float 的 texcoord（每顶点一对 UV），这是 COLMAP 私有扩展；多数库
读不出这组逐面 UV，只能按二进制布局手工解包再重写成 OBJ。
OBJ/MTL 是最通用的带纹理网格交换格式：OBJ 存几何+UV，MTL 存材质并指向纹理图。
"""
import os
import struct
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_header(raw):
    """解析 PLY 文本头部，取出顶点数、面数和纹理文件名。

    raw: 整个文件的字节串（小场景网格直接全量读入，简化偏移量管理）
    返回 (info字典, 二进制数据体起始偏移)。
    头部是若干 "element xxx N" / "property ..." / "comment TextureFile xxx.png"
    行，以 "end_header" + 换行结束；数据体紧随其后。
    """
    pos = raw.find(b"end_header")
    nl = raw.find(b"\n", pos)  # end_header 行的行尾
    header = raw[:nl].decode("utf-8", errors="replace").splitlines()
    info = {"texture": None, "nvert": 0, "nface": 0}
    for line in header:
        p = line.split()
        if not p:
            continue
        if p[0] == "comment" and len(p) >= 3 and p[1] == "TextureFile":
            info["texture"] = p[2]        # 引用的纹理图文件名（如 texture.png）
        elif p[0] == "element" and p[1] == "vertex":
            info["nvert"] = int(p[2])     # 顶点数量
        elif p[0] == "element" and p[1] == "face":
            info["nface"] = int(p[2])     # 面数量
    return info, nl + 1  # +1 跳过换行符，即数据体第一个字节


def main():
    ply_path, out_dir, name = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out_dir, exist_ok=True)
    with open(ply_path, "rb") as f:
        raw = f.read()
    info, off = parse_header(raw)
    nvert, nface = info["nvert"], info["nface"]
    print(f"顶点 {nvert}，面 {nface}，纹理: {info['texture']}")

    # ---- 读顶点区：COLMAP 头部声明为 float[3]（x,y,z），顶点占 12 字节 ----
    # 一次性解包全部顶点为 (N,3) 数组，便于后面可选的旋转
    verts = np.array(struct.unpack_from("<%df" % (nvert * 3), raw, off)).reshape(-1, 3)
    off += nvert * 12  # 偏移跳过整个顶点区

    # ---- 可选：按相机位姿求出的重力方向把模型转正（up -> +Y） ----
    # 第 4 个参数给出稀疏模型目录时启用。COLMAP 世界系朝向随机，
    # 转正后才能让建筑物竖直站立。原理与 4color_and_clean.py 的
    # gravity_up/rotation_align 相同：
    # 相机系 Y 轴朝下 -> 每张图 R^T@(0,-1,0) 得到一个"上"方向 -> 取均值归一化，
    # 再用 Rodrigues 公式构造把 up 旋到 +Y 的旋转矩阵。
    if len(sys.argv) > 4:
        import pycolmap
        rec = pycolmap.Reconstruction(sys.argv[4])
        ups = []
        for img_id in rec.reg_image_ids():
            cfw = rec.image(img_id).cam_from_world
            if callable(cfw):
                cfw = cfw()  # 兼容 pycolmap 新版 API
            R = np.array(cfw.rotation.matrix())
            ups.append(R.T @ np.array([0.0, -1.0, 0.0]))
        up = np.mean(ups, axis=0)
        up /= np.linalg.norm(up)
        target = np.array([0.0, 1.0, 0.0])
        v = np.cross(up, target)   # 旋转轴 * sinθ
        c = float(up @ target)     # cosθ
        if np.linalg.norm(v) > 1e-8:
            # Rodrigues 旋转公式（(1-c)/(v·v) 即 (1-cosθ)/(sinθ)^2 化简后的系数）
            vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
            R_align = np.eye(3) + vx + vx @ vx * ((1 - c) / (v @ v))
        else:
            R_align = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])  # 平行/反平行的退化情形
        verts = verts @ R_align.T  # 行向量约定下等价于 R @ p
        print("已按重力方向转正，up =", np.round(up, 3))

    # ---- 写 OBJ 头部指令 ----
    # mtllib 引用材质文件；usemtl 选用其中的材质；o 是对象名
    obj_lines = [f"mtllib {name}.mtl", "usemtl material_0", "o model"]
    for x, y, z in verts:
        obj_lines.append("v %.5f %.5f %.5f" % (x, y, z))  # 几何顶点，5 位小数足够

    # ---- 逐面解析并转换 UV ----
    # COLMAP 面记录布局: [uchar n][n*int32 顶点索引][uchar m][m*float32 UV]
    # 三角形时 n=3(12字节)、m=6(24字节，每顶点一对 u v)。
    vt_cache = {}  # (u,v)->OBJ vt 编号，去重可缩小文件（共享UV的角点只写一次）
    vt_list = []   # 去重后的 UV 列表，按 OBJ 规范从 1 开始编号（此处存显示值）
    faces = []
    for _ in range(nface):
        n = raw[off]; off += 1                          # 本面顶点数（uchar）
        idx = struct.unpack_from("<%di" % n, raw, off); off += 4 * n  # 顶点索引（0基）
        m = raw[off]; off += 1                          # UV float 个数（有UV则为6，否则0）
        uvs = struct.unpack_from("<%df" % m, raw, off); off += 4 * m
        if m == 6:
            # 有逐顶点 UV：三角形的 3 个角各对应 (uvs[2k], uvs[2k+1])
            face_tokens = []
            for k in range(3):
                u, v = uvs[2 * k], uvs[2 * k + 1]
                key = (round(u, 5), round(v, 5))  # 量化到 5 位小数后判重
                if key not in vt_cache:
                    vt_cache[key] = len(vt_list) + 1  # OBJ 索引从 1 开始
                    # OBJ 的 v 轴向上，PLY 的 v 轴向下 → 翻转
                    vt_list.append((key[0], round(1.0 - key[1], 5)))
                # OBJ 面语法: v索引/vt索引（均为 1 基）
                face_tokens.append(f"{idx[k] + 1}/{vt_cache[key]}")
            faces.append("f " + " ".join(face_tokens))
        else:  # 没有 uv 的面：只写顶点引用
            faces.append("f " + " ".join(f"{idx[k] + 1}" for k in range(n)))

    # 顶点写完后再统一写 vt（因为 vt 是边解析边去重收集的），最后是全部面
    for u, v in vt_list:
        obj_lines.append("vt %.5f %.5f" % (u, v))
    obj_lines.extend(faces)

    obj_path = os.path.join(out_dir, name + ".obj")
    # newline="\n"：OBJ 规范要求 LF 换行，防止 Windows 下写成 CRLF
    with open(obj_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(obj_lines) + "\n")

    # ---- 写 MTL 材质文件 ----
    # illum 2 = 高光漫反射+纹理贴图；map_Kd 指定漫反射纹理；
    # 环境光/漫反射设为中性灰，避免叠加颜色干扰贴图本身的颜色
    mtl = (
        "newmtl material_0\n"
        "Ka 0.2 0.2 0.2\n"
        "Kd 0.8 0.8 0.8\n"
        "Ks 0.0 0.0 0.0\n"
        "d 1.0\n"
        "illum 2\n"
        "map_Kd " + (info["texture"] or "texture.png") + "\n"
    )
    with open(os.path.join(out_dir, name + ".mtl"), "w", encoding="utf-8", newline="\n") as f:
        f.write(mtl)

    # 复制纹理：OBJ/MTL 按"同目录相对文件名"找贴图，必须把 texture.png
    # 拷到输出目录，否则查看器里模型是白模
    tex_src = os.path.join(os.path.dirname(ply_path), info["texture"] or "texture.png")
    import shutil
    shutil.copyfile(tex_src, os.path.join(out_dir, info["texture"] or "texture.png"))

    print("已输出:", obj_path, round(os.path.getsize(obj_path) / 1024 / 1024, 1), "MB")
    print("vt 数量:", len(vt_list))


if __name__ == "__main__":
    main()
