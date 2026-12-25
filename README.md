# 基于倾斜摄影实景三维的数字校园场景构建关键技术研究

论文实验代码仓库。技术路线:无人机/手机多视角影像 → 质量门控 → COLMAP(SfM+MVS+网格+纹理)
→ 网格后处理(连通域清理/重力转正/顶点着色)→ 定量评测与消融实验 → OBJ/3D Tiles 网页发布。

## 快速开始

```bash
# ① 影像质量门控(去重/清晰度/EXIF 审计)
python scripts/1prepare_dataset.py --src <原始照片目录> --dst data/<数据集>/images --report data/<数据集>/report.md
# ② 完整九步重建(特征→匹配→SfM→去畸变→MVS→融合→泊松→简化→纹理)
python scripts/2reconstruct.py --image_path data/<数据集>/images --workspace workspace/<数据集>
# ③ 消融实验 + Word 报告(详见 scripts/7ablation.py 头部注释)
python scripts/7ablation.py --image_path ... --base workspace/exp --exp a,b,c
python scripts/8make_reports.py
```

查看结果:`python -m http.server 8123` → <http://localhost:8123/viewer.html>(支持 PLY 点云/顶点色网格与带纹理 OBJ)。

## 目录约定(详见 docs/issue-项目结构重构.md)

| 目录 | 内容 | 入 git |
|---|---|---|
| `scripts/` | 1~8 编号流水线代码 | ✅ |
| `docs/` `outputs/*.docx,md` | 开题/创新点/报告文档 | ✅ |
| `data/` | 数据集图片(默认忽略,可 LFS) | ⬜ |
| `workspace/` | 全部中间产物,可再生 | ❌(23GB) |
| `tools/` `.venv/` | COLMAP 二进制与虚拟环境 | ❌ |

## 环境

- Windows 11 / Python 3.11.9 / COLMAP 4.2.1 CUDA / RTX 4050 6GB
- `pip install -r requirements.txt`;COLMAP 从官方 CUDA 发行版解压到 `tools/colmap/`

## 关键结论(2026-12 消融实验)

质量门控使弱纹理数据集 SfM 注册率 87.5%→94.0%;顶点着色在弱纹理场景保持 100% 覆盖
(对比纹理图集 61.2%);焦距先经验证为无副作用的兜底策略。完整数据见
`outputs/` 下两份 Word 报告。
