# torchvision 预训练图像分类作业

## 作业要求
从torchvision 获取预训练好的图像分类模型，例如 AlexNet,VGG，打印出网络结构。读入几张示例图像，利用预训练好的模型进行图像分类。

## 项目简介

本项目基于 `torchvision` 的 ImageNet 预训练模型，比较 `AlexNet`、`VGG16`、`ResNet18`、`MobileNetV2` 在 `STL10` 与 `Caltech101` 上的直接迁移表现。仓库已经保留一份可直接查看的正式结果，包括统计表、主图、案例图、结构图、Markdown 报告和 PDF 论文。

## 仓库结构

```text
HW/
├─ src/                # 主流程、数据加载、评测、可视化、报告生成
├─ docs/               # 交接文档、Markdown 报告、论文源码与 PDF
├─ results/            # 正式实验结果（表格、主图、案例图、结构图）
├─ data/               # 本地数据目录，不纳入 Git
├─ results_smoke_*/    # 本地 smoke/debug 输出，不纳入 Git
└─ README.md
```

## 环境基线

推荐使用当前项目验证过的环境：

- Python `3.9.20`
- torch `2.6.0+cu126`
- torchvision `0.21.0+cu126`
- pandas `2.3.3`
- numpy `1.26.4`
- matplotlib `3.8.4`
- seaborn `0.13.2`

进入环境：

```powershell
conda activate DL
```

## 数据说明

- 本仓库**不上传** `data/`，避免把数据集和大文件推到 GitHub。
- 默认运行时会自动下载所需公开数据集：
  - `STL10` 通过 `torchvision` 下载。
  - `Caltech101` 默认先尝试 `torchvision`，失败后会自动回退到项目内置的官方备用下载逻辑。
- 首次运行下载时间可能较长，尤其是 `STL10`。

## 主流程

```powershell
python -m src.main --dataset all --data-root data --out-dir results --seed 42
```

主流程会自动完成：

- 加载 4 个 ImageNet 预训练模型
- 保存模型结构到 `results/structures/`
- 在 `STL10 / Caltech101` 上抽样推理
- 导出逐样本预测表、模型汇总表、类别汇总表、模型一致率表、置信度统计表和案例库
- 生成主图、案例图、模型结构图和总对照图
- 自动生成 `docs/report.md`

常用变体：

```powershell
python -m src.main --dataset caltech101 --case-per-type 2 --figure-dpi 220
python -m src.main --dataset all --data-root data --out-dir results --seed 42 --architecture-figure-backend skill
```

说明：

- `local` 为默认结构图后端，本地即可运行。
- `skill` 后端需要本机可用的 `OPENROUTER_API_KEY`；若缺失会自动回退到 `local`。

## Demo

```powershell
python -m src.demo --dataset stl10 --data-root data --out-dir results
```

如果只验证 Demo 快照导出：

```powershell
python -m src.demo --dataset stl10 --data-root data --out-dir results --no-show
```

## 正式结果与调试输出

- `results/`：当前仓库保留的正式结果，用于展示和复现实验结论。
- `results_smoke_local/`
- `results_smoke_local2/`
- `results_smoke_skill/`

以上 `results_smoke_*` 都属于本地调试/对比输出，不纳入 Git。

## 关键产物

- `docs/report.md`：最终 Markdown 实验报告
- `docs/paper.pdf`：论文 PDF
- `docs/paper.tex`：论文 LaTeX 源文件
- `results/tables/`：CSV 结果表
- `results/figures/`：主图与案例图
- `results/figures/infographics/`：正式结构图

## 备注

- 当前仓库保留的是可直接查看的正式成果，不包含原始数据集。
- 如果你希望重新生成全部结果，直接运行主流程即可，输出仍默认写入 `results/`。
