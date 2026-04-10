# 实验报告

## 1 任务/问题描述

### 1.1 待解决问题的解释

- 本实验希望回答一个典型迁移学习问题：当图像分类模型仅在 ImageNet 上预训练、而未在目标数据集上重新微调时，它们在 STL10 与 Caltech101 上还能否保持稳定的语义识别能力。
- 对比对象包括 AlexNet、VGG16、ResNet18 与 MobileNetV2。实验重点不仅是给出分类结果，还要从速度、参数量、置信度、一致性、类别难度和错误模式等多个维度解释这些模型的差异。
- 由于目标数据集标签空间与 ImageNet 不完全一致，本文采用“近似语义命中率”作为主要评测指标，而不是严格监督意义上的分类指标。

### 1.2 问题的形式化描述

- 给定输入图像 $x$，预训练模型 $f_m(x)$ 输出 1000 维 ImageNet 类别概率分布；实验从中提取 Top-5 预测集合，并判断其是否与目标数据集真实标签 $y$ 所对应的语义关键词集合存在匹配。
- 记 $r_m(x)$ 为真实语义在 Top-k 中首次匹配的排名，则近似语义 Top-1 / Top-5 命中定义为 $\mathbb{1}[r_m(x)=1]$ 与 $\mathbb{1}[r_m(x)\le 5]$。

## 2 模型/系统

### 2.1 模型/系统架构

- 系统整体流程为：数据集加载 → torchvision 官方权重预处理 → 四模型并行推理 → Top-5 结果解析 → 语义关键词匹配 → 聚合统计 → 自动生成图表、案例页与实验报告。
- 主流程入口保持为 `python -m src.main --dataset all --data-root data --out-dir results --seed 42`，交互展示入口为 `python -m src.demo --dataset ...`。

#### 2.1.1 模型画像总览

| model_display_name | family | params_m | latency_ms | input_resolution | keywords |
| --- | --- | --- | --- | --- | --- |
| AlexNet | Classic CNN | 61.10 | 47.90 | 3×224×224 | 经典卷积 / 大卷积核 / 全连接头 / 教学基线 |
| VGG16 | Deep Plain CNN | 138.36 | 244.40 | 3×224×224 | 深层卷积 / 3×3 堆叠 / 参数量大 / 纯卷积骨干 |
| ResNet18 | Residual Network | 11.69 | 61.42 | 3×224×224 | 残差连接 / 平衡基线 / 中等规模 / 稳定泛化 |
| MobileNetV2 | Mobile CNN | 3.50 | 65.42 | 3×224×224 | 轻量化 / 倒残差 / 深度可分离卷积 / 移动端友好 |

#### 2.1.2 模型网络学术海报风结构图

- 下列结构图采用学术海报风卡片设计，统一突出主干 stage 流、尺度变化、关键结构原语以及 Params / Latency / Approx. Semantic Top-1 / Top-5 等核心指标。
- 单模型图强调各架构的设计哲学与部署定位，总对照图则作为结构与 trade-off 的主视觉概览，用于支撑后续“速度-性能权衡”“结构差异”和“轻量化 vs 重型模型”分析。

![alexnet infographic](../results/figures/infographics/alexnet_infographic.png)

![vgg16 infographic](../results/figures/infographics/vgg16_infographic.png)

![resnet18 infographic](../results/figures/infographics/resnet18_infographic.png)

![mobilenet_v2 infographic](../results/figures/infographics/mobilenet_v2_infographic.png)

![architecture comparison](../results/figures/infographics/model_architecture_comparison.png)

### 2.2 各个部分介绍

- **数据模块**：负责 STL10 / Caltech101 的下载、索引抽样和量化类别筛选；Caltech101 额外处理了 torchvision 默认下载链接失效的兼容问题。
- **模型模块**：负责加载预训练权重、打印网络结构、统计参数量并执行单图测速。
- **评测模块**：负责输出 Top-1 / Top-5、置信度间隔、语义匹配排名以及逐样本结果表。
- **分析模块**：负责生成模型汇总表、类别热力图、模型一致率表、置信度统计表、案例库和模型画像表。
- **可视化模块**：负责生成学术海报风主图、定量统计图、案例页与模型结构图。

### 2.3 算法的伪代码

```text
输入：数据集 D，预训练模型集合 M，语义关键词映射 K
输出：逐样本结果表 R，聚合统计表 S，图表 G，实验报告 Report

1. 加载数据集 D，并根据预设策略抽取待评测样本
2. 对每个模型 m∈M：
   2.1 加载 torchvision 官方预训练权重
   2.2 读取对应权重自带的预处理 transforms
   2.3 打印并保存网络结构
   2.4 预热并测量单图平均推理耗时
3. 对每个样本 x∈D：
   3.1 对每个模型 m 计算 Top-5 预测类别与概率
   3.2 根据关键词映射 K 计算语义 Top-1/Top-5 命中及语义匹配排名
   3.3 记录 Top-2 分数、confidence gap、模型延迟排名等派生字段
4. 对逐样本结果表进行聚合，得到模型汇总、类别汇总、一致率、置信度统计与案例库
5. 根据统计表自动生成学术海报风主图、网络结构图和案例页
6. 将所有表格、图像与关键结论写入最终 Markdown 实验报告
```

## 3 实验

### 3.1 实验设置

- Python: `3.12.3`
- PyTorch: `2.8.0+cpu`
- torchvision: `0.23.0+cpu`
- 运行设备: `cpu`
- 环境激活命令: `conda activate DL`
- 预处理流程统一采用各模型权重自带的 resize / crop / normalize 设置，以保证与预训练阶段一致。
- 推理耗时采用单张图像预热 20 次后再测量 50 次的方式统计；在 GPU 上计时前后执行同步。

### 3.2 数据

- STL10 使用测试集图像，按默认规模抽取 200 张样本；10 个类别均参与近似语义评测。
- Caltech101 默认选择与 ImageNet 语义重叠较明显的类别做量化统计，其余类别不纳入主指标，以避免指标解释失真。
- 由于语义关键词映射是人为构造的近似方案，文中所有“命中率”均指近似语义命中率，而不是严格监督分类指标。

- `stl10`：采样策略为 `random_sample`，数据集总量 `8000`，本次评测样本数 `200`，量化类别为 `airplane, bird, car, cat, deer, dog, horse, monkey, ship, truck`。
- `caltech101`：采样策略为 `stratified_overlap_subset`，数据集总量 `8677`，本次评测样本数 `120`，量化类别为 `airplanes, butterfly, cellphone, dalmatian, dolphin, electric_guitar, elephant, flamingo, grand_piano, helicopter, laptop, pizza`。

### 3.3 实验结果

#### 3.3.1 总览对比表

| model_display_name | semantic_top1_hit_rate | semantic_top5_hit_rate | mean_top1_score | mean_confidence_gap | latency_ms | params_m | latency_rank | params_rank | semantic_rank |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AlexNet | 46.25% | 70.31% | 0.464 | 0.336 | 47.900 | 61.101 | 1 | 3 | 4 |
| ResNet18 | 52.81% | 80.00% | 0.582 | 0.453 | 61.422 | 11.690 | 2 | 2 | 2 |
| MobileNetV2 | 53.75% | 80.31% | 0.222 | 0.157 | 65.417 | 3.505 | 3 | 1 | 1 |
| VGG16 | 51.88% | 77.81% | 0.553 | 0.413 | 244.396 | 138.358 | 4 | 4 | 3 |

#### 3.3.2 分数据集结果表

| dataset | model_display_name | num_samples | semantic_top1_hit_rate | semantic_top5_hit_rate | mean_top1_score | mean_confidence_gap | latency_ms | params_m |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| caltech101 | AlexNet | 120 | 43.33% | 59.17% | 0.533 | 0.430 | 47.900 | 61.101 |
| caltech101 | ResNet18 | 120 | 49.17% | 70.00% | 0.618 | 0.505 | 61.422 | 11.690 |
| caltech101 | MobileNetV2 | 120 | 45.83% | 69.17% | 0.250 | 0.198 | 65.417 | 3.505 |
| caltech101 | VGG16 | 120 | 49.17% | 63.33% | 0.588 | 0.464 | 244.396 | 138.358 |
| stl10 | AlexNet | 200 | 48.00% | 77.00% | 0.422 | 0.280 | 47.900 | 61.101 |
| stl10 | ResNet18 | 200 | 55.00% | 86.00% | 0.561 | 0.422 | 61.422 | 11.690 |
| stl10 | MobileNetV2 | 200 | 58.50% | 87.00% | 0.205 | 0.132 | 65.417 | 3.505 |
| stl10 | VGG16 | 200 | 53.50% | 86.50% | 0.533 | 0.383 | 244.396 | 138.358 |

#### 3.3.3 学术海报风主图展示

![semantic_hit_rate_grouped](../results/figures/semantic_hit_rate_grouped.png)

![latency_params_tradeoff](../results/figures/latency_params_tradeoff.png)

![dataset_comparison_panel](../results/figures/dataset_comparison_panel.png)

![dataset_sample_montage](../results/figures/dataset_sample_montage_v2.png)

![agreement_heatmap](../results/figures/agreement_heatmap.png)

![confidence_boxplot](../results/figures/confidence_boxplot.png)

![margin_distribution](../results/figures/margin_distribution.png)

![model_ranking_lollipop](../results/figures/model_ranking_lollipop.png)

![class_heatmap_stl10](../results/figures/class_heatmap_stl10.png)

![class_heatmap_caltech101](../results/figures/class_heatmap_caltech101.png)

## 4 实验结果分析

- **速度-性能权衡**：`AlexNet` 在当前设备上的平均推理耗时最低，`MobileNetV2` 的参数量最小；而从近似语义 Top-1 命中率看，`MobileNetV2` 的整体表现最强。综合速度、规模与命中率后，`MobileNetV2` 更接近“均衡基线”。
- **类别难度差异**：当前统计中相对更容易的类别包括 `caltech101:airplanes、stl10:truck`，而更困难的类别集中在 `caltech101:helicopter、stl10:deer`。这说明粗粒度目标或与 ImageNet 高度重合的类别更容易被直接迁移识别。
- **置信度可靠性**：ResNet18 在 caltech101 上对命中/未命中样本的平均置信度区分最明显，二者差值约为 0.397。 这表明置信度与是否命中之间存在一定相关性，但在样本复杂或语义偏置明显时仍可能出现高置信误判。
- **模型一致性与分歧**：整体上一致率最高的模型对是 ResNet18 与 VGG16，一致率为 59.06%；差异最大的模型对是 AlexNet 与 ResNet18，一致率仅为 45.00%。 这说明不同结构对局部纹理、全局轮廓和背景上下文的偏好并不相同。
- **跨数据集泛化**：从整体命中率看，`stl10` 相对更容易，而 `caltech101` 更具挑战性。通常粗粒度自然目标更易迁移，细粒度或语义边界复杂的类别更易出现偏差。

## 5 错误案例分析

- 下列案例由系统自动从结果表中筛选。错误标签是规则生成的分析提示，用于辅助解释，不代表严格视觉诊断结论。

### 5.1 正确案例

![correct_caltech101_2297](../results/figures/cases/correct_caltech101_2297.png)

![correct_caltech101_5303](../results/figures/cases/correct_caltech101_5303.png)

### 5.2 错误案例

![error_caltech101_3404](../results/figures/cases/errors_caltech101_3404.png)

![error_caltech101_4513](../results/figures/cases/errors_caltech101_4513.png)

### 5.3 分歧案例

![disagreement_caltech101_3377](../results/figures/cases/disagreements_caltech101_3377.png)

![disagreement_stl10_1238](../results/figures/cases/disagreements_stl10_1238.png)

#### 5.4 案例库摘要表

| case_type | dataset | sample_id | gt_label | num_top1_hits | unique_top1 | error_tags | analysis_note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| correct | caltech101 | 2297 | airplanes | 4 | 1 |  | 共有 4/4 个模型实现 Top-1 语义命中。 |
| correct | caltech101 | 5303 | grand_piano | 4 | 1 |  | 共有 4/4 个模型实现 Top-1 语义命中。 |
| disagreements | caltech101 | 3377 | butterfly | 0 | 4 |  | 四模型给出 4 种不同 Top-1 预测，体现结构偏好差异。 |
| disagreements | stl10 | 1238 | dog | 2 | 4 |  | 四模型给出 4 种不同 Top-1 预测，体现结构偏好差异。 |
| errors | caltech101 | 3404 | butterfly | 0 | 1 | ImageNet 偏置、语义映射偏差 | 四模型均未实现稳定命中，主要误差线索为：ImageNet 偏置、语义映射偏差。 |
| errors | caltech101 | 4513 | dolphin | 0 | 1 | ImageNet 偏置、语义映射偏差 | 四模型均未实现稳定命中，主要误差线索为：ImageNet 偏置、语义映射偏差。 |

## 6 改进思路

- **更严格的标签映射**：可进一步构建更精细的类别对齐字典，甚至用同义词词表或 WordNet 层级关系替代当前的手工关键词匹配。
- **更多样本评测**：扩大 STL10 与 Caltech101 的样本覆盖范围，减少少量样本带来的统计波动，使类别难度和模型分歧分析更稳定。
- **迁移学习微调**：在保持相同模型结构的前提下，对目标数据集进行轻量微调，再与“直接预训练推理”做公平对比，可更系统地评估迁移收益。
- **解释性可视化**：后续可加入 Grad-CAM、注意力热图或错误类型树状图，从空间显著区域层面解释模型为何成功或失败。

## 7 总结与展望

- 本实验完成了四个 torchvision 预训练分类模型在两个公开图像数据集上的统一推理、对比与可视化展示，并从速度、参数量、置信度、类别难度和一致性等角度进行了多维分析。
- 当前结果表明：`AlexNet` 更突出实时性，`MobileNetV2` 更突出轻量化部署，而 `MobileNetV2 ` 代表了更值得关注的性能或平衡基线。
- 由于本实验没有做目标数据集微调，因此结论更接近“预训练特征的直接迁移能力”评估。后续若加入更严格标签对齐和迁移学习训练，结果还会进一步提升。

## 附录：关键结果文件

- `summary_by_model`：`results/tables/summary_by_model.csv`
- `summary_by_model_dataset`：`results/tables/summary_by_model_dataset.csv`
- `summary_by_class`：`results/tables/summary_by_class.csv`
- `pairwise_agreement`：`results/tables/pairwise_agreement.csv`
- `confidence_by_outcome`：`results/tables/confidence_by_outcome.csv`
- `casebook`：`results/tables/casebook.csv`
- `model_profile`：`results/tables/model_profile.csv`
- `predictions_all`：`results/tables/predictions_all.csv`