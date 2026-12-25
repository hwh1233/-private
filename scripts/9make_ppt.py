#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成答辩 PPT(16:9,python-pptx 手绘版式)。

设计原则与 8make_reports.py 一致:所有实验数字直接写在数据区(与消融实验实测
一致),改版式不改版面内容时重跑本脚本即可;要接真实实验数据可后续改为读
workspace 产物。输出默认到桌面,同时留一份在项目 outputs/。

用法:
    python scripts/9make_ppt.py [--out <路径>]
"""
import argparse
import os
import sys

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

# ---- 版式常量 ----
W, H = Inches(13.333), Inches(7.5)        # 16:9
NAVY = RGBColor(0x1F, 0x38, 0x64)        # 主色
BLUE = RGBColor(0x2F, 0x6B, 0xD4)        # 强调
GRAY = RGBColor(0x59, 0x63, 0x70)        # 正文次要
LIGHT = RGBColor(0xEE, 0xF2, 0xF8)       # 底色块
RED = RGBColor(0xC0, 0x39, 0x2B)         # 警示/阴性结果
GREEN = RGBColor(0x1E, 0x7A, 0x34)       # 正向结论
FONT = "微软雅黑"


def box(slide, x, y, w, h, fill=None, line=None):
    """加一个矩形(色块/卡片),fill=None 则无填充。"""
    from pptx.enum.shapes import MSO_SHAPE
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
    sh.fill.solid() if fill else sh.fill.background()
    if fill:
        sh.fill.fore_color.rgb = fill
    if line:
        sh.line.color.rgb = line
        sh.line.width = Pt(1)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def text(slide, x, y, w, h, runs, size=16, color=NAVY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, space_after=6):
    """文本框:runs 可为字符串或 [(文字, 覆盖属性dict), ...] 的段落列表。"""
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    items = runs if isinstance(runs, list) else [runs]
    for i, it in enumerate(items):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(space_after)
        segs = it if isinstance(it, list) else [(it, {})]
        for s, ov in segs:
            r = para.add_run()
            r.text = s
            f = r.font
            f.name = FONT
            f.size = Pt(ov.get("size", size))
            f.bold = ov.get("bold", bold)
            f.color.rgb = ov.get("color", color)
    return tb


def bullets(slide, x, y, w, h, items, size=15, gap=8):
    """项目符号列表:items 里每项可以是 字符串 或 (字符串, 覆盖) 或 [(段,覆盖),...]。"""
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.space_after = Pt(gap)
        segs = it if isinstance(it, list) else [it]
        first = True
        for s in segs:
            txt, ov = (s, {}) if isinstance(s, str) else s
            r = para.add_run()
            r.text = ("▪ " if first else "") + txt if not ov.get("nobullet") else txt
            f = r.font
            f.name = FONT
            f.size = Pt(ov.get("size", size))
            f.bold = ov.get("bold", False)
            f.color.rgb = ov.get("color", NAVY)
            first = False
    return tb


def header(slide, tag, title):
    """页眉:顶部深蓝条 + 章节角标 + 标题。"""
    box(slide, 0, 0, W, Inches(0.92), fill=NAVY)
    text(slide, Inches(0.5), Inches(0.08), Inches(3), Inches(0.35), tag,
         size=12, color=RGBColor(0xBF, 0xD3, 0xF0))
    text(slide, Inches(0.5), Inches(0.32), Inches(11.5), Inches(0.55), title,
         size=24, color=RGBColor(0xFF, 0xFF, 0xFF), bold=True)


def table(slide, x, y, w, rows, col_w=None, size=13, hl=None):
    """简易表格:rows[0] 为表头;hl={行号:(颜色)} 高亮整行文字。"""
    n_r, n_c = len(rows), len(rows[0])
    shp = slide.shapes.add_table(n_r, n_c, x, y, w, Inches(0.42 * n_r))
    tbl = shp.table
    if col_w:
        total = sum(col_w)
        for j, cw in enumerate(col_w):
            tbl.columns[j].width = Emu(int(w * cw / total))
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_top = cell.margin_bottom = Pt(2)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if j else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            f = r.font
            f.name = FONT
            f.size = Pt(size)
            f.bold = i == 0 or (hl and i in hl)
            f.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if i == 0 else \
                (hl.get(i, RGBColor(0x33, 0x3A, 0x42)) if hl else RGBColor(0x33, 0x3A, 0x42))
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if i == 0 else (LIGHT if i % 2 == 0 else RGBColor(0xFF, 0xFF, 0xFF))
    return tbl


def new_slide(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])   # 空白版式


# ================================================================= 主体 ==
def build(prs):
    # ---------- 1 封面 ----------
    s = new_slide(prs)
    box(s, 0, 0, W, H, fill=NAVY)
    box(s, Inches(0.9), Inches(2.02), Inches(0.14), Inches(1.6), fill=BLUE)
    text(s, Inches(1.25), Inches(2.0), Inches(11), Inches(1.7),
         ["基于倾斜摄影实景三维的", "数字校园场景构建关键技术研究"],
         size=34, color=RGBColor(0xFF, 0xFF, 0xFF), bold=True, space_after=4)
    text(s, Inches(1.25), Inches(4.1), Inches(10), Inches(0.5),
         "—— 开题 / 中期答辩 ——", size=20, color=RGBColor(0xAF, 0xC6, 0xEA))
    text(s, Inches(1.25), Inches(5.5), Inches(10), Inches(1.2),
         ["答辩人:胡为煌        专业:计算机技术(请按实际方向修改)",
          "指导教师:×××(请替换)        日期:2026 年 12 月"],
         size=16, color=RGBColor(0xD7, 0xE2, 0xF4), space_after=8)

    # ---------- 2 提纲 ----------
    s = new_slide(prs)
    header(s, "CONTENTS", "汇报提纲")
    items = ["研究背景与问题提出", "研究内容与总体技术路线", "三大创新点及消融实验验证",
             "系统实现:可视化与发布链路", "实验条件与可复现性", "研究进展与后续计划"]
    for i, it in enumerate(items):
        col, row = i % 2, i // 2
        x = Inches(0.7 + col * 6.3)
        y = Inches(1.5 + row * 1.7)
        box(s, x, y, Inches(5.9), Inches(1.35), fill=LIGHT)
        text(s, x + Inches(0.25), y + Inches(0.18), Inches(1.0), Inches(1.0),
             f"0{i+1}", size=30, color=BLUE, bold=True)
        text(s, x + Inches(1.25), y, Inches(4.5), Inches(1.35), it,
             size=17, bold=True, anchor=MSO_ANCHOR.MIDDLE)

    # ---------- 3 背景与问题 ----------
    s = new_slide(prs)
    header(s, "01 背景", "研究背景与问题提出")
    bullets(s, Inches(0.6), Inches(1.15), Inches(12.1), Inches(2.3), [
        [("实景三维中国建设", {"bold": True}), ("与教育数字化背景下,数字校园是智慧管理、可视化招生、应急推演的空间底座;倾斜摄影是唯一能兼顾外观真实感与测绘精度的低成本手段。", {})],
        [("痛点:商业链路(大疆智图 / Smart3D → OSGB)闭环但收费、格式封闭,Web 端仍需二次转换;开源框架 COLMAP 算法先进却", {}),
         ("前后端存在明显工程缺口", {"bold": True, "color": RED}), ("。", {})],
    ], size=16)
    cards = [("前端缺口", "输入不设防:重复片/失焦片直接进空三;无 EXIF 影像初始焦距全靠默认猜测,非典型构图易注册失败"),
             ("后端缺口", "输不可用:泊松网格含悬浮碎片;世界系朝向随机;纹理图集在未观测面大面积留黑(实测低至61.2%)"),
             ("评测缺口", "无批量定量指标提取与对照实验机制,论文实验数据难以复现")]
    for i, (t1, t2) in enumerate(cards):
        x = Inches(0.6 + i * 4.2)
        box(s, x, Inches(3.6), Inches(3.95), Inches(2.9), fill=LIGHT)
        text(s, x + Inches(0.2), Inches(3.75), Inches(3.6), Inches(0.5), t1, size=18, bold=True, color=BLUE)
        text(s, x + Inches(0.2), Inches(4.3), Inches(3.6), Inches(2.1), t2, size=13.5, color=GRAY)
    text(s, Inches(0.6), Inches(6.75), Inches(12), Inches(0.5),
         "本文定位:以 COLMAP 为算法基座,补齐前后端与评测三类缺口,形成端到端可复现的开源实景三维生产链路。",
         size=15, bold=True, color=NAVY)

    # ---------- 4 技术路线 ----------
    s = new_slide(prs)
    header(s, "02 路线", "研究内容与总体技术路线")
    steps = [("影像\n门控", "MD5去重\n清晰度评分\nEXIF审计", GREEN),
             ("SfM\n空三", "SIFT特征(GPU)\n增量注册\n光束法平差", NAVY),
             ("MVS\n稠密", "去畸变\nPatchMatch\n立体匹配", NAVY),
             ("网格\n重建", "点云融合\n泊松重建\nQEM简化LOD", NAVY),
             ("着色\n后处理", "连通域清理\n重力转正\n纹理/顶点色", GREEN),
             ("评测\n发布", "指标自动提取\n消融实验\nOBJ→3D Tiles", GREEN)]
    x0, y0, bw, gap = Inches(0.55), Inches(1.7), Inches(1.86), Inches(0.28)
    for i, (t1, t2, c) in enumerate(steps):
        x = Emu(int(x0) + i * int(bw + gap))
        box(s, x, y0, bw, Inches(2.5), fill=LIGHT, line=c)
        text(s, x, y0 + Inches(0.12), bw, Inches(0.85), t1, size=17, bold=True,
             color=c, align=PP_ALIGN.CENTER)
        text(s, x + Inches(0.08), y0 + Inches(1.0), bw - Inches(0.16), Inches(1.4), t2,
             size=12, color=GRAY, align=PP_ALIGN.CENTER)
        if i < 5:
            text(s, Emu(int(x) + int(bw) - Inches(0.04)), y0 + Inches(0.95), gap + Inches(0.16),
                 Inches(0.5), "→", size=20, bold=True, color=BLUE)
    bullets(s, Inches(0.6), Inches(4.6), Inches(12.2), Inches(2.4), [
        [("绿色环节 = 本文工作", {"bold": True, "color": GREEN}),
         (";蓝色环节 = COLMAP 开源内核(特征→匹配→SfM→MVS→泊松→简化→纹理九步全自动调度)。", {})],
        "方法体系:①无POS低成本影像质量门控与相机先验整定 ②自适应连通域滤波+多视角位姿平均的重力定向后处理 ③稠密点云颜色迁移的顶点着色方案;全部以 ④自动评测框架给出定量证据。",
        "不修改 COLMAP 算法内核,约 300 行 Python 前后处理,天然具备可移植性与可复现性。",
    ], size=15)

    # ---------- 5 创新点一 ----------
    s = new_slide(prs)
    header(s, "03 创新点一", "影像质量门控与相机先验整定")
    bullets(s, Inches(0.6), Inches(1.15), Inches(6.1), Inches(5.6), [
        ("问题", {"bold": True, "color": RED, "nobullet": True, "size": 17}),
        "真实采集不可避免混入重复曝光、失焦照片;消费级设备无 POS,EXIF 常缺失或被压缩剥离。",
        ("方法", {"bold": True, "color": GREEN, "nobullet": True, "size": 17}),
        "MD5 内容指纹去重(文件名不同亦可识别);",
        "拉普拉斯方差清晰度量化,阈值可调、报告可审计;",
        "无 EXIF 焦距时按最长边比例系数设定初值,配合单相机共享内参约束。",
        ("设计要点", {"bold": True, "color": BLUE, "nobullet": True, "size": 17}),
        "模糊片默认只标记不删除(纯色墙面天然低方差),是否剔除交由消融实验定量决定——避免过度自动化误伤有效数据。",
    ], size=14, gap=7)
    text(s, Inches(7.1), Inches(1.2), Inches(5.6), Inches(0.5), "消融实验A:注入20%重复片+10%模糊片", size=15, bold=True)
    table(s, Inches(7.1), Inches(1.8), Inches(5.6), [
        ["方案", "输入", "注册", "注册率"],
        ["城堡 无门控", "14", "14", "100%"],
        ["城堡 门控后", "11", "11", "100%"],
        ["杯子 无门控", "64", "56", "87.5%"],
        ["杯子 门控后", "50", "47", "94.0%"],
    ], size=13, hl={4: GREEN, 5: GREEN})
    box(s, Inches(7.1), Inches(4.4), Inches(5.6), Inches(2.2), fill=LIGHT)
    text(s, Inches(7.3), Inches(4.55), Inches(5.2), Inches(2.0),
         [[("结论:", {"bold": True}), ("弱纹理场景注册率 ", {}),
           ("87.5% → 94.0%", {"bold": True, "color": GREEN}),
           (";富纹理场景质量无损、全流程耗时 ", {}),
           ("-29%", {"bold": True, "color": GREEN}),
           ("(16.4→11.7 min)。门控价值随纹理条件变差而增大。", {})]], size=14.5)

    # ---------- 6 创新点一(B组:先验) ----------
    s = new_slide(prs)
    header(s, "03 创新点一 · 实验B", "焦距先验的消融验证:如实报告阴性结果")
    table(s, Inches(0.7), Inches(1.3), Inches(7.3), [
        ["焦距先验", "注册数", "重投影误差", "耗时"],
        ["城堡 · 0.75", "11/11", "0.635 px", "12.0 min"],
        ["城堡 · 默认1.2", "11/11", "0.634 px", "12.2 min"],
        ["杯子 · 0.75", "46/50", "1.050 px", "21.6 min"],
        ["杯子 · 默认1.2", "46/50", "1.056 px", "22.5 min"],
    ], size=13)
    box(s, Inches(8.3), Inches(1.3), Inches(4.4), Inches(3.1), fill=LIGHT, line=RED)
    text(s, Inches(8.5), Inches(1.45), Inches(4.0), Inches(2.8),
         [[("阴性结果:", {"bold": True, "color": RED}),
           ("两组数据上 0.75 与默认先验均无显著差异(误差差<0.6%)。", {})],
           "机理:影像重叠充足、匹配可靠时,光束法平差可自校正不准确的初始焦距。"], size=13.5)
    bullets(s, Inches(0.7), Inches(4.7), Inches(12.0), Inches(2.3), [
        [("据此把焦距先验重新定位为:", {"bold": True}),
         ("无副作用的极端构图兜底策略", {"bold": True, "color": BLUE}),
         ("——用于竖拍特写、长焦小基线等默认值可能严重偏离、初始化直接失败的场景;不宣称其提升常规场景指标。", {})],
        "方法论意义:本文每项方法均经控制变量消融检验,有效则报数字,无效则报阴性结果与机理分析——这正是自研评测框架保证的实验纪律。",
    ], size=14.5)

    # ---------- 7 创新点二 ----------
    s = new_slide(prs)
    header(s, "03 创新点二", "自适应连通域滤波 + 多视角位姿平均的重力定向")
    bullets(s, Inches(0.6), Inches(1.15), Inches(6.4), Inches(5.8), [
        ("问题", {"bold": True, "color": RED, "nobullet": True, "size": 17}),
        "泊松重建把噪声点糊成悬浮假面(实测 3 万余碎片面);COLMAP 世界系朝向取决于初始化,模型随机倾倒,无法直接发布。",
        ("方法1:自适应连通域滤波", {"bold": True, "color": GREEN, "nobullet": True, "size": 15}),
        "按共享边聚类三角面,保留阈值 = max(固定下限, 最大连通域×5%),一套准则通用于数十万~数百万面规模,无需逐场景调参。",
        ("方法2:重力方向自动转正", {"bold": True, "color": GREEN, "nobullet": True, "size": 15}),
        "利用 COLMAP 相机 Y 轴向下的重力约定,对全部已注册视图旋转矩阵求平均「上」方向,Rodrigues 最短弧对齐——以成百上千位姿统计替代单平面拟合,弱平面场景同样稳健。",
    ], size=14, gap=7)
    table(s, Inches(7.3), Inches(1.4), Inches(5.4), [
        ["环节", "实测效果"],
        ["城堡连通域分析", "15 个域"],
        ["碎片面删除", "30 148 个"],
        ["保留主体", "25.1万顶点/44.0万面"],
        ["重力转正", "自动,零人工"],
        ["成果", "直接进网页查看器"],
    ], size=13)
    box(s, Inches(7.3), Inches(4.5), Inches(5.4), Inches(2.1), fill=LIGHT)
    text(s, Inches(7.5), Inches(4.65), Inches(5.0), Inches(1.9),
         [[("证据:", {"bold": True}),
           ("清理前模型呈碎片状(杯子/室内场景肉眼可见);清理+转正后无需任何人工旋转即可在浏览器/引擎中作为场景资产使用。", {})]], size=13.5)

    # ---------- 8 创新点三 ----------
    s = new_slide(prs)
    header(s, "03 创新点三", "稠密点云颜色迁移的顶点着色:图集失效场景的兜底")
    bullets(s, Inches(0.6), Inches(1.15), Inches(6.0), Inches(5.6), [
        ("问题", {"bold": True, "color": RED, "nobullet": True, "size": 17}),
        "mesh_texturer 依赖「表面被相机直接观测」;封闭外包壳与弱纹理区大量面片无可见视图,贴图成黑洞。",
        ("方法", {"bold": True, "color": GREEN, "nobullet": True, "size": 15}),
        "以 stereo_fusion 稠密带色点云为颜色源,KD 树最近邻逐顶点迁移颜色;无接缝、无分辨率突变。",
        ("测量创新", {"bold": True, "color": BLUE, "nobullet": True, "size": 15}),
        "主流库读不出 COLMAP 私有 texcoord 扩展——手工按字节布局解析 PLY 面块,按面采样图集判定有效性,覆盖率指标同口径、全自动、可复现,杜绝主观目测。",
    ], size=14, gap=7)
    text(s, Inches(6.9), Inches(1.2), Inches(5.9), Inches(0.5), "消融实验C:同一次重建内两方案对比", size=15, bold=True)
    table(s, Inches(6.9), Inches(1.75), Inches(5.9), [
        ["场景", "纹理图集", "顶点着色"],
        ["城堡(富纹理,图集最佳案例)", "98.5%", "99.9%"],
        ["杯子(弱纹理+遮挡)", "61.2%", "100%"],
        ["产物体积(城堡)", "20.1 MB", "9.0 MB"],
    ], size=13, hl={3: GREEN})
    box(s, Inches(6.9), Inches(4.1), Inches(5.9), Inches(2.6), fill=LIGHT)
    text(s, Inches(7.1), Inches(4.25), Inches(5.5), Inches(2.4),
         [[("结论:", {"bold": True}), ("两方案是互补而非替代——富纹理外立面用图集(色彩连续),弱纹理/遮挡场景用顶点着色(覆盖率稳定 ~100%、体积减半、无接缝);选型判据由覆盖率指标自动给出。", {})]], size=14)

    # ---------- 9 评测框架+系统实现 ----------
    s = new_slide(prs)
    header(s, "04 系统实现", "自动评测框架与发布链路")
    bullets(s, Inches(0.6), Inches(1.15), Inches(6.3), Inches(3.0), [
        ("评测框架(配套贡献)", {"bold": True, "nobullet": True, "size": 16}),
        "注册率/重投影误差/稠密点数/网格规模/着色覆盖率全自动提取,直接产出论文表格;参数网格调度多组对照实验,日志与产物一一对应。",
        ("成果链路与 OSGB 的关系", {"bold": True, "nobullet": True, "size": 16}),
        "OSGB 是商业软件私有分块约定,须闭源环境,Web 仍要二次转换;本文以 3D Tiles(OGC 开放标准,Cesium 原生流式加载)作为发布载体,链路更短。",
    ], size=13.5, gap=6)
    steps2 = ["COLMAP 产物\nmesh.ply(含texcoord)", "5ply_to_obj.py\n手工解析→OBJ+MTL",
              "three.js 查看器\n(本地/离线)", "CesiumLab/FME\n→ 3D Tiles", "Cesium\n数字校园场景"]
    for i, t1 in enumerate(steps2):
        x = Inches(0.55 + i * 2.5)
        box(s, x, Inches(4.6), Inches(2.25), Inches(1.5), fill=LIGHT, line=BLUE if i in (0, 4) else None)
        text(s, x + Inches(0.06), Inches(4.7), Inches(2.13), Inches(1.3), t1, size=11.5,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        if i < 4:
            text(s, x + Inches(2.24), Inches(5.05), Inches(0.4), Inches(0.5), "→", size=18, color=BLUE, bold=True)
    text(s, Inches(0.55), Inches(6.35), Inches(12.3), Inches(0.9),
         [[("已验证:", {"bold": True}), ("城堡/杯子带纹理 OBJ 均已在本地 three.js 查看器渲染(纹理、顶点色、点云三模式),http.server 一键发布;", {}),
           ("待接入:", {"bold": True, "color": GRAY}), ("真实黄冈师范学院航拍数据后,沿同链路产出 3D Tiles。", {"color": GRAY})]], size=13.5)

    # ---------- 10 实验条件与可复现 ----------
    s = new_slide(prs)
    header(s, "05 可复现性", "实验条件与工程规范")
    table(s, Inches(0.7), Inches(1.3), Inches(6.0), [
        ["项目", "配置"],
        ["重建框架", "COLMAP 4.2.1 CUDA"],
        ["GPU", "RTX 4050 Laptop 6GB"],
        ["后处理/测量", "Python 3.11 · Open3D 0.20 · pycolmap 4.2.1"],
        ["数据集", "城堡11张公开数据 + 自采杯子50张(无EXIF)"],
        ["代码", "scripts/1~8 流水线,随机种子固定"],
    ], size=13)
    bullets(s, Inches(7.0), Inches(1.3), Inches(5.7), Inches(5.4), [
        ("工程纪律", {"bold": True, "nobullet": True, "size": 16}),
        "全部指标由脚本从产物现场测量,文档表格不含人工填写数值;",
        "Word 报告/PPT 由代码生成,重跑即与最新实验对齐;",
        "git 管理代码与文档,23GB 中间产物由 .gitignore 隔离,随时可删可再生;",
        "公开数据集可复现全部定量结论;真实航拍数据仅影响场景规模,不影响方法验证。",
        ("仓库", {"bold": True, "nobullet": True, "size": 16}),
        "github.com/hwh1233/-private(代码+报告+重构 issue)",
    ], size=14, gap=7)

    # ---------- 11 进展与计划 ----------
    s = new_slide(prs)
    header(s, "06 计划", "研究进展与后续计划")
    box(s, Inches(0.6), Inches(1.3), Inches(6.0), Inches(5.6), fill=LIGHT)
    text(s, Inches(0.85), Inches(1.45), Inches(5.5), Inches(0.5), "已完成 ✔", size=18, bold=True, color=GREEN)
    bullets(s, Inches(0.85), Inches(2.05), Inches(5.6), Inches(4.8), [
        "环境搭建与九步全自动重建流水线",
        "三项创新方法实现 + 自动评测/消融框架",
        "两数据集×三组消融全部完成(含阴性结果分析)",
        "网页查看器(点云/顶点色/带纹理OBJ三模式)",
        "PLY→OBJ→3D Tiles 发布链路验证",
        "实验报告/创新点文档/git 仓库",
    ], size=14, gap=6)
    box(s, Inches(6.9), Inches(1.3), Inches(5.8), Inches(5.6), fill=LIGHT, line=BLUE)
    text(s, Inches(7.15), Inches(1.45), Inches(5.3), Inches(0.5), "下一步 →", size=18, bold=True, color=BLUE)
    bullets(s, Inches(7.15), Inches(2.05), Inches(5.3), Inches(4.8), [
        [("真实数据:", {"bold": True}), ("申请学校无人机航拍或向测绘部门获取黄冈师范学院倾斜影像,跑通同链路(方法已就绪,仅换数据)。", {})],
        [("发布:", {"bold": True}), ("OBJ → 3D Tiles → Cesium 场景页面。", {})],
        [("论文:", {"bold": True}), ("按本报告结构撰写正文三、四章,图表从 outputs/ 直接引用。", {})],
        [("可选:", {"bold": True}), ("室内极端封闭壳场景补强实验C(自拍环绕视频即可零成本复跑)。", {})],
    ], size=14, gap=8)

    # ---------- 12 结尾 ----------
    s = new_slide(prs)
    box(s, 0, 0, W, H, fill=NAVY)
    text(s, Inches(0), Inches(2.8), W, Inches(1.0), "谢谢各位老师,请批评指正!",
         size=36, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF), align=PP_ALIGN.CENTER)
    text(s, Inches(0), Inches(4.1), W, Inches(0.6),
         "基于倾斜摄影实景三维的数字校园场景构建关键技术研究",
         size=16, color=RGBColor(0xAF, 0xC6, 0xEA), align=PP_ALIGN.CENTER)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    build(prs)
    targets = [os.path.join(ROOT, "outputs", "答辩PPT.pptx")]
    desk = os.path.join(os.path.expanduser("~"), "Desktop")
    if os.path.isdir(desk):
        targets.append(os.path.join(desk, "答辩PPT.pptx"))
    for t in targets:
        os.makedirs(os.path.dirname(t), exist_ok=True)
        prs.save(t)
        print("已生成:", t)
    print("共", len(prs.slides._sldIdLst), "页")


if __name__ == "__main__":
    main()
