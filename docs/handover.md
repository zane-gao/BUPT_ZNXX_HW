# 项目交接文档

## 1. 现状概览

- 当前项目已经达到**可交课程作业**的水平，核心功能与主要交付物均已完成。
- 以当前仓库状态判断，项目完成度约为**90%+**：实验流程、结果表、学术海报风主图、模型结构图、实验报告和 Demo 入口都已具备，剩余工作主要集中在最终验图与答辩表达上。
- 当前主流程可直接运行：

```powershell
conda activate DL
python -m src.main --dataset all --data-root data --out-dir results --seed 42
```

- 当前 Demo 入口可直接运行：

```powershell
conda activate DL
python -m src.demo --dataset stl10 --data-root data --out-dir results
```

## 2. 已完成内容

### 2.1 主流程与功能交付

- 已实现四个 torchvision ImageNet 预训练分类模型的统一加载与推理：
  - `AlexNet`
  - `VGG16`
  - `ResNet18`
  - `MobileNetV2`
- 已实现双数据集评测：
  - `STL10`
  - `Caltech101`
- 已实现模型结构打印并保存到 `results/structures/`。
- 已实现逐样本推理记录，输出真实标签、Top-1、Top-5、置信度、语义命中等字段。
- 已实现分析表自动聚合与学术海报风主图自动导出。
- 已实现本地 Matplotlib Demo 展示入口。
- 已实现实验报告自动生成：`docs/report.md`。

### 2.2 结果产物

- 结果表目录：`results/tables/`
  - `predictions_all.csv`
  - `predictions_stl10.csv`
  - `predictions_caltech101.csv`
  - `summary_by_model.csv`
  - `summary_by_model_dataset.csv`
  - `summary_by_class.csv`
  - `pairwise_agreement.csv`
  - `confidence_by_outcome.csv`
  - `casebook.csv`
  - `model_profile.csv`
- 图表目录：`results/figures/`
  - 分组命中率图
  - 类别热力图
  - 模型一致率热力图
  - 置信度箱线图
  - margin 分布图
  - 排名图
  - 数据集对照图
  - 案例页
- 信息图目录：`results/figures/infographics/`
  - 四张单模型结构图
  - 一张结构总对照图
  - 若使用 `--architecture-figure-backend skill`，会优先走 Codex 视觉 skill 生成
- 报告文件：`docs/report.md`

### 2.3 当前结果概况

- 双数据集已完整跑通，当前默认规模为：
  - `STL10 = 200`
  - `Caltech101 = 120`
- 当前总体结果表明：
  - `MobileNetV2` 的近似语义 Top-1 命中率最高（约 `53.75%`），参数量最小（约 `3.50M`）。
  - `ResNet18` 整体更均衡，Top-1 / Top-5 与参数量、延迟之间的平衡较好。
  - `AlexNet` 当前测速最快，但语义命中能力相对最弱。
  - `VGG16` 参数量最大，结构规整，作为 plain CNN 对照价值较高。

## 3. 当前主要问题

以下问题均基于当前仓库真实结果、`docs/report.md` 内容和 `results/tables/*.csv` 汇总而来。

### 3.1 推理耗时波动较大，测速稳定性一般

- **问题现象**：
  - 当前 `summary_by_model.csv` 中，部分模型的 `latency_std_ms` 相对均值偏高。
  - 例如 `AlexNet` 与 `MobileNetV2` 的测速波动明显高于理想状态。
- **影响范围**：
  - 会影响“谁最快、谁更适合实时性展示”的结论说服力。
  - 多次重跑后，延迟排序可能出现轻微变化。
- **严重级别**：中
- **建议处理方式**：
  - 后续提交前固定同一设备、同一负载环境再测一次。
  - 若使用 GPU，可补充说明当前结果受设备、实现和系统负载影响。
  - 可考虑增加测速轮次，或单独输出一张更稳定的 benchmark 表。
- **建议验证方式**：
  - 重复执行一次主流程，对比 `results/tables/summary_by_model.csv` 中 `latency_ms` 和 `latency_std_ms` 是否稳定。

### 3.2 `MobileNetV2` 参数最小但当前结果最慢，容易被质疑

- **问题现象**：
  - 当前结果显示 `MobileNetV2` 参数量最小，但在当前硬件和实现条件下平均推理耗时最高。
- **影响范围**：
  - 老师或答辩评审很可能会追问“为什么轻量模型反而更慢”。
  - 如果没有解释，容易被误认为实现或测速有问题。
- **严重级别**：高
- **建议处理方式**：
  - 在 `docs/report.md` 的实验结果分析或结论部分补充解释：
    - 轻量模型的参数少，不等于在当前设备上一定延迟最低。
    - depthwise / inverted residual 结构在不同后端上的算子效率可能不占优。
  - 如时间允许，可补测 CPU / GPU 两种设备，说明差异来源。
- **建议验证方式**：
  - 核对 `results/tables/summary_by_model.csv` 中 `params_m` 与 `latency_ms`。
  - 报告中必须明确出现“轻量 ≠ 必然更快”的说明文字。

### 3.3 案例页偏向 `Caltech101`，`STL10` 正负案例覆盖不足

- **问题现象**：
  - 当前案例库中，正确案例和错误案例主要来自 `Caltech101`。
  - `STL10` 当前仅明显出现在分歧案例中。
- **影响范围**：
  - 跨数据集展示不够均衡。
  - 作业展示时会显得 `STL10` 的案例分析不够完整。
- **严重级别**：中
- **建议处理方式**：
  - 后续优先补 1 个 `STL10` 正确案例和 1 个 `STL10` 错误案例。
  - 若自动筛选不足，可适度人工指定展示样本，但需与结果表一致。
- **建议验证方式**：
  - 检查 `results/tables/casebook.csv` 和 `results/figures/cases/` 是否已包含更多 `STL10` 案例。

### 3.4 视觉资产已重构，但仍需提交前人工验图

- **问题现象**：
  - 目前主统计图已经切换为学术海报风版式，结构图也支持 `local / skill` 双后端。
  - 由于结构图可能来自外部 AI skill，最终提交前仍需要人工确认文字、数值与排版没有漂移。
- **影响范围**：
  - 不影响主流程运行。
  - 但会直接影响最终报告观感和答辩展示质量。
- **严重级别**：中
- **建议处理方式**：
  - 提交前固定检查 5 张结构图与 3 张关键主图，确认无文字拥挤、无数值错误、无 Markdown 显示裁切。
  - 若 `skill` 后端生成结果不稳定，可直接切回 `local` 后端重新导出。
- **建议验证方式**：
  - 逐张人工检查 `results/figures/infographics/*.png`。
  - 重点核对 Params / Latency / Top-1 / Top-5 是否与 `results/tables/summary_by_model.csv` 一致。
  - 在 Markdown 预览里确认 `docs/report.md` 中图片尺寸与上下文是否协调。

### 3.5 `README.md` 目前更像运行说明，不是完整交接/提交说明

- **问题现象**：
  - 当前 `README.md` 已能指导运行，但仍偏简略。
  - 缺少“提交前检查清单”“关键产物说明”“结果截图示例”“常见问题说明”等内容。
- **影响范围**：
  - 不影响代码运行。
  - 但会影响仓库的可读性和后续接手效率。
- **严重级别**：低
- **建议处理方式**：
  - 后续补一个简短的“提交前检查”小节。
  - 补充关键目录说明和推荐运行命令。
- **建议验证方式**：
  - 让未参与本项目的人只读 `README.md`，判断能否快速理解项目如何运行、产物在哪里、当前完成到什么程度。

### 3.6 语义映射具有人工主观性，答辩时可能被追问

- **问题现象**：
  - 当前评测采用的是“关键词匹配式近似语义命中率”，不是严格类别对齐。
  - `Caltech101` 也只对语义重叠较明显的部分类别做量化。
- **影响范围**：
  - 这是本实验的核心限制，不是 bug。
  - 但如果解释不清，会影响实验严谨性的观感。
- **严重级别**：中
- **建议处理方式**：
  - 在报告口头说明和答辩表述中，持续强调：
    - 这是“迁移能力近似评测”；
    - 不是标准监督准确率；
    - 这样做是为了在不微调的前提下比较四种预训练模型的语义迁移表现。
- **建议验证方式**：
  - 检查 `docs/report.md` 中是否始终使用“近似语义命中率”而不是“准确率”。
  - 检查 `Caltech101` 的量化类别说明是否明确。

## 4. 待完成项（按优先级）

### 4.1 P0：提交前必须补齐

- 在 `docs/report.md` 中补充对“`MobileNetV2` 参数最小但延迟不占优”的解释。
- 保留并完善本交接文档，作为仓库当前状态说明。
- 若计划使用 skill 结构图，确认本机存在 `OPENROUTER_API_KEY`，否则改用 `local` 后端。
- 人工检查以下关键图片是否适合最终提交：
  - `results/figures/semantic_hit_rate_grouped.png`
  - `results/figures/dataset_comparison_panel.png`
  - `results/figures/infographics/model_architecture_comparison.png`
  - 案例页图片

### 4.2 P1：建议补齐

- 补充 `STL10` 的正确案例与错误案例，使案例分析更平衡。
- 优化 `README.md`，增加：
  - 项目概况
  - 关键产物说明
  - 提交前检查清单
  - 常用命令

### 4.3 P2：可选增强

- 继续微调结构图提示词或本地 fallback 版式，进一步压缩局部拥挤。
- 追加更稳定的 benchmark 说明或附录结果。

## 5. 风险与答辩提醒

以下是最可能被老师或评审追问的问题，建议提前准备回答。

### 5.1 为什么这里不是严格准确率？

- 建议回答方向：
  - 因为模型权重来自 ImageNet，而目标数据集标签空间并不完全一致。
  - 因此本实验评估的是“语义迁移能力”，而不是监督条件下的标准分类准确率。

### 5.2 为什么轻量模型不一定更快？

- 建议回答方向：
  - 参数量小代表存储成本低，但不代表在当前硬件后端上一定延迟最低。
  - `MobileNetV2` 依赖 depthwise 等轻量算子，不同设备对这些算子的优化程度不同。

### 5.3 为什么只选部分 `Caltech101` 类别做量化？

- 建议回答方向：
  - 因为并非所有 `Caltech101` 类别都与 ImageNet 预训练标签自然对应。
  - 只保留重叠类别做量化，可以避免把不合理的标签映射误写成模型性能问题。

### 5.4 为什么会出现高置信误判？

- 建议回答方向：
  - 预训练模型会受到 ImageNet 类别先验影响。
  - 当背景、局部纹理或细粒度外观更接近某个 ImageNet 类别时，可能出现高置信但语义不匹配的预测。

### 5.5 当前项目能不能交？

- 建议回答方向：
  - 可以交，核心实验、结果表、图表、案例和报告均已完成。
  - 当前剩余问题主要集中在论证解释和展示打磨层面，而不是主流程缺失。

## 6. 继续接手建议

建议按以下顺序继续推进：

1. 先检查 `docs/report.md` 中关于测速与语义映射的解释是否足够清楚。
2. 再补 `STL10` 的正/负案例展示。
3. 最后做一轮最终验图，并视情况选择 `local` 或 `skill` 结构图后端。

### 6.1 推荐命令

主流程重跑：

```powershell
conda activate DL
python -m src.main --dataset all --data-root data --out-dir results --seed 42 --no-print-structures
```

若要启用 skill 结构图后端：

```powershell
conda activate DL
python -m src.main --dataset all --data-root data --out-dir results --seed 42 --no-print-structures --architecture-figure-backend skill
```

Demo 检查：

```powershell
conda activate DL
python -m src.demo --dataset stl10 --data-root data --out-dir results
```

仅导出 Demo 快照：

```powershell
conda activate DL
python -m src.demo --dataset stl10 --data-root data --out-dir results --no-show
```

### 6.2 关键核对位置

- 报告：`docs/report.md`
- 主汇总表：`results/tables/summary_by_model.csv`
- 分数据集汇总：`results/tables/summary_by_model_dataset.csv`
- 案例库：`results/tables/casebook.csv`
- 结构信息图：`results/figures/infographics/`
- 学术海报风主图：`results/figures/`

## 7. 交接结论

- 当前仓库已经具备完整、可运行、可展示、可提交的作业结果包。
- 现阶段最重要的不是“补功能”，而是继续提升**结果解释的说服力**和**展示材料的完成度**。
