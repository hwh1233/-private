> 📌 用法:GitHub → Issues → New issue,把本文件全文粘进去,标题用下面第一行。

# 🧹 项目结构重构:目录规范、标准流程与实验结果归档

## 一、为什么要重构(现状诊断)

当前仓库逻辑上是清晰的(数据→重建→评估→实验→产物),但物理布局已经失控:

```text
a:\thesis\                          ← 现状(2026-12-25)
├── logs_reconstruct.txt            ← ❌ 244KB 旧日志躺在根目录
├── viewer.html                     ← ❌ 查看器孤悬根目录,依赖 outputs 里的库
├── .github\modernize\              ← ❌ 空目录,无 CI、无模板
├── data\
│   ├── sceaux_castle\
│   │   ├── images\                 ← 原始 11 张 .JPG
│   │   └── clean\                  ← ❌ 预处理输出叫 clean,语义模糊
│   └── mug\images\
├── scripts\                        ← 1~8 编号流水线 ✅(唯一的好事)
│   ├── 1prepare_dataset.py
│   ├── 2reconstruct.py
│   ├── 3evaluate_model.py
│   ├── 4color_and_clean.py
│   ├── 5ply_to_obj.py
│   ├── 6run_experiments.py         ← ❌ 功能已被 7ablation.py 覆盖,重复
│   ├── 7ablation.py
│   └── 8make_reports.py
├── workspace\                      ← ❌ 23GB,占全项目 99% 体积
│   ├── sceaux_castle\
│   ├── ablation\                   ← 城堡消融(A/B/C)
│   ├── ablation_mug\               ← 杯子消融
│   ├── ablation_run.log            ← ❌ 日志混进 workspace 数据目录
│   ├── ablation_mug_run.log
│   └── ablation_mug_B.log
├── outputs\
│   ├── castle_viewer\              ← 网页资源(含 three.js 库)和成果混放
│   ├── mug_viewer\
│   ├── resume\                     ← ❌ 空目录
│   ├── 评估报告.md
│   ├── 消融对比实验报告.docx        ← ❌ 被占用时又生成 -165503 副本
│   └── 消融对比实验报告-165503.docx
├── tools\colmap\                   ← 二进制依赖 ✅
└── docs\
```

**核心问题归纳:**

| # | 问题 | 后果 |
|---|---|---|
| 1 | 中间产物(`dense/stereo` 深度图、database.db)与结果模型不分层 | workspace 23GB,想留结果必须整目录备份 |
| 2 | 日志散落三处(根目录/workspace 内/各实验目录) | 无法回答"哪个日志对应哪次实验" |
| 3 | 无 git、无 .gitignore | 23GB 根本无法入库,历史不可追溯 |
| 4 | `data/*/clean`、`outputs/resume` 等命名语义不明 | 新会话/合作者看不懂 |
| 5 | 查看器、库文件、模型产物混在 outputs | viewer.html 路径依赖脆弱 |
| 6 | 6run_experiments.py 与 7ablation.py 职责重叠 | 同一件事两个入口 |

## 二、目标结构(优化后)

```text
thesis\
├── README.md                       # 项目门户:一张流程图 + 快速开始三条命令
├── .gitignore                      # 关键:/workspace /tools /outputs/**/*.ply
│                                   #   /outputs/**/*.png(大文件不入库,只入库代码+文档)
├── .github\workflows\ci.yml        # 可选:脚本语法检查/最小样例冒烟测试
├── data\                           # 【输入层】只放图片,小,可入库
│   ├── castle\                     #   数据集一律 <名称>/images 两级
│   │   └── images\
│   ├── mug\images\
│   └── README.md                   #   每个数据集一张表:来源/张数/分辨率/有无EXIF
├── workspace\                      # 【中间层】全部可再生,永不入库,定期清
│   ├── castle\                     #   与数据集同名,一个数据集一个根
│   │   ├── sfm\                    #     database.db + sparse\   (GB 级以下)
│   │   ├── dense\                  #     stereo\ 深度图          (体积大头!)
│   │   └── models\                 #     fused.ply / poisson / simplified ← 想保留的
│   └── exp\                        # 实验区(原 ablation/ablation_mug 合并)
│       ├── castle_A_nogate\ …      #   命名 <数据集>_<组>_<变体>
│       └── mug_B_focal075\ …
├── logs\                           # 【日志层】统一一处,命名同实验
│   └── exp\20251225_mug_B.log
├── scripts\                        # 【代码层】按流水线阶段编号
│   ├── 1_prepare.py                #   影像门控(去重/清晰度/EXIF)
│   ├── 2_reconstruct.py            #   COLMAP 九步流水线调度
│   ├── 3_evaluate.py               #   指标自动提取 → markdown
│   ├── 4_postprocess.py            #   连通域清理+重力转正+颜色迁移
│   ├── 5_export.py                 #   PLY→OBJ/3D Tiles 发布转换
│   ├── 6_ablation.py               #   消融实验调度(吸收原 6/7 两个脚本)
│   └── 7_report.py                 #   Word 报告生成
├── viewer\                         # 【展示层】前端资源独立成目录
│   ├── index.html                  #   原根目录 viewer.html
│   ├── vendor\three\…              #   three.js r160 + loaders(库与成果分离)
│   └── assets\ -> 允许直接引用 workspace 内模型(同源 http 服务)
├── outputs\                        # 【成果层】只放"论文要引用的最终文件"
│   ├── figures\                    #   截图/曲线图
│   ├── reports\                    #   两份 docx + 评估 md(单一版本,旧的归档)
│   │   └── archive\
│   └── publish\                    #   3D Tiles / OSGB 对比等发布物
├── docs\                           # 【文档层】开题/创新点/操作手册/本 issue
└── tools\colmap\                   # 外部二进制,永不入库
```

**命名与生命周期约定(写进 README):**

| 目录 | 体积 | 可再生? | 入 git? | 清理策略 |
|---|---|---|---|---|
| `data/` | 小 | ❌ 原始输入 | ✅(图片可 LFS) | 永久保留 |
| `workspace/` | **23GB** | ✅ 全部可再生 | ❌ | 随时可删;实验出结果后先拷 models/ 再删 |
| `logs/` | 小 | 部分 | ✅ | 论文定稿前保留 |
| `outputs/` | 中 | models 可再生,docx 可再生 | 文档✅/模型❌ | 只留最终版,过程版进 archive/ |
| `tools/` | 大 | 可下载 | ❌ | README 记录版本号(COLMAP 4.2.1 CUDA) |

## 三、标准流程 vs 优化后流程

**正常(现状)这样跑——能通,但乱:**

```bash
python scripts/1prepare_dataset.py --src 桌面某目录 --dst data/xxx/clean
python scripts/2reconstruct.py --image_path ... --workspace workspace/xxx   # 23G 从此不可分割
python scripts/7ablation.py ... > workspace/xxx.log                         # 日志进数据区
# 看结果:根目录 viewer.html 与 outputs/castle_viewer 两套入口
```

**优化后(目标)一条链:**

```bash
# ① 入库:原始照片 → 门控 → 标准化数据集(报告自动落 logs/)
python scripts/1_prepare.py --src <raw> --dst data/mug/images --report logs/mug_quality.md
# ② 重建:中间物自动分区(sfm/dense/models),dense 用完可删
python scripts/2_reconstruct.py --image_path data/mug/images --workspace workspace/mug
# ③ 消融/评估/报告:日志统一 logs/exp/,结果表直接进 Word
python scripts/6_ablation.py --image_path data/mug/images --base workspace/exp/mug --exp a,b,c
python scripts/7_report.py                      # → outputs/reports/*.docx
# ④ 查看/发布:唯一入口
python -m http.server 8123   →  http://localhost:8123/viewer/index.html
python scripts/5_export.py textured/mesh.ply outputs/publish/mug   # OBJ→(CesiumLab)3D Tiles
```

## 四、实验结果快照(可直接复制进论文/报告)

数据集:城堡 SceauxCastle 11 张(富纹理)+ 杯子自采 50 张(弱纹理竖拍,无EXIF);
方法:7ablation.py 自动测量,随机种子 42,全部可复现。

| 消融组 | 指标 | 城堡 | 杯子 |
|---|---|---|---|
| A 质量门控 | 注册率(无门控→门控) | 100%→100% | **87.5%→94.0%** |
| A 质量门控 | 全流程耗时 | 16.4→11.7 min(**-29%**) | 首轮中断未存档;输入量 -22%,参照 B 组单跑约 22 min |
| B 焦距先验 | 注册数(0.75 vs 默认1.2) | 11 vs 11 | 46 vs 46(误差差<0.6%) |
| B 结论 | — | 阴性:平差自校正初值,先验仅作极端构图兜底 | |
| C 着色方案 | 纹理图集覆盖率 | 98.5% | **61.2%** |
| C 着色方案 | 顶点着色覆盖率 | 99.9% | **100%**(产物 20.1→9.0MB,无接缝) |

## 五、重构任务清单

- [ ] `git init` + `.gitignore`(排除 workspace/tools/大产物),首次提交代码与文档
- [ ] 目录搬迁:`clean→images`、根 `viewer.html→viewer/index.html`、日志归 `logs/`
- [ ] 合并 `6run_experiments.py` 进 `7ablation.py`(前者参数网格功能作 --exp g 保留)
- [ ] `2_reconstruct.py` 输出改为 sfm/dense/models 三层,README 注明"删 dense/ 不伤结果"
- [ ] `8make_reports.py` 改名单一版本:覆盖前自动把旧版挪到 reports/archive/
- [ ] workspace 清理演练:仅删 ablation 两组 dense/stereo,验证从 models/ 恢复展示链路
- [ ] (可选).github/workflows:python -m py_compile scripts/*.py + 11 张城堡冒烟测试
- [ ] (发布链路)城堡/杯子 OBJ → CesiumLab → 3D Tiles,截图入 outputs/figures/

## 六、注释规范(随重构一并执行)

1. 脚本头 docstring 三段式:**做什么 / 用法 / 输入输出约定**(现有 8 个脚本已做到,保持);
2. 新增"为什么"级注释:如 `7ablation.py` 里手工解析 PLY texcoord 的原因(主流库不支持 COLMAP 私有扩展 + end_header 后 \r\n);
3. 实验目录内自动生成 `params.json`(命令、参数、COLMAP 版本、日期),日志名与其一一对应;
4. 每个数据集 `data/<name>/README.md`:来源、许可、张数、分辨率、EXIF 有无、对应的论文实验编号。
