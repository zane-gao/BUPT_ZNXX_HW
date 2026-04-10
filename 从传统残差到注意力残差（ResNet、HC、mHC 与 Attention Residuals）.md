---
title: 从传统残差到注意力残差
tags:
  - survey
  - deep-learning
  - residual
  - transformer
  - llm
status: draft
---

# 从传统残差到注意力残差

这篇笔记想回答一个看起来简单、但实际上贯穿了深度学习十年演化的问题：**“残差连接”到底从一个帮助深层网络训练的技巧，如何逐步演化成了 Transformer / LLM 中负责组织信息流的核心机制？**

如果只看 ResNet，我们会觉得残差就是一句 $y=x+F(x)$；但如果把视角放到大模型时代，残差已经不再只是“旁路”，而更像一条不断被重构的 **residual stream（残差流）**。从传统残差，到超连接（Hyper-Connections, HC）、流形约束超连接（Manifold-Constrained Hyper-Connections, mHC），再到最新的注意力残差（Attention Residuals），社区真正想解决的问题，其实一直在升级：

- 一开始是在解决“网络太深，为什么不好训”。
- 后来是在解决“同一条残差流里，所有层的信息为什么都只能固定相加”。
- 再后来是在解决“跨层信息流能不能被动态路由、几何约束，甚至直接注意力化”。

如果你已经读过 [[Attention-Is-All-You-Need]]，这篇笔记可以看成是对其中 `Add & Norm` 背后那条更长历史线的补课与升级版理解。

## 0. 这篇笔记里的“残差”指什么

先把范围卡死，否则“残差”这个词会越讲越散。

### 0.1 本文讨论的不是所有 skip connection

在广义上，任何把浅层信号绕过若干层再送到后面的连接，都可以叫 skip connection。但这篇笔记不打算泛谈所有跳连结构，而是聚焦下面这条主线：

`传统深层网络优化问题 -> ResNet identity shortcut -> Transformer residual stream -> 可学习跨层聚合 -> 多流动态残差 -> 注意力化残差`

也就是说，这里最核心的对象不是 CNN 中某一条局部捷径，而是 **模型如何在深度方向上组织表示传递与更新**。

### 0.2 这里的 HC 和 mHC 分别指什么

本笔记中：

- `HC` 默认指超连接（Hyper-Connections, HC）
- `mHC` 默认指流形约束超连接（Manifold-Constrained Hyper-Connections, mHC）

这是最自然、也最符合当前语境的解释。原因很简单：一旦用户把 `HC -> mHC` 连着说，几乎就是在指向近两年围绕 Transformer / LLM residual stream 的这条研究线，而不是更老的 Highway Connections 或其他缩写歧义。

### 0.3 一句话先给结论

> [!summary]
> 传统残差解决深层优化；Transformer 把残差变成 residual stream；HC / mHC 在多流与稳定性上扩展 residual stream；Attention Residuals 则把跨层残差进一步注意力化。

## 1. 传统残差的起点：从 Highway 到 ResNet

### 1.1 Highway Networks：残差思想的前史

在 ResNet 之前，一个关键问题已经摆在研究者面前：**网络加深以后，理论表达能力提高了，但训练却可能更差。**

Highway Networks 的思路是给每一层增加门控，让信息既可以走“变换路径”，也可以走“直接传递路径”。其典型形式可写成：

$$
y = H(x) \odot T(x) + x \odot C(x),
$$

其中：

- $H(x)$ 是非线性变换后的输出；
- $T(x)$ 是 transform gate；
- $C(x)$ 是 carry gate，常见设定是 $C(x)=1-T(x)$。

Highway 的重要意义不在于它是今天最常用的结构，而在于它已经明确表达了一个关键思想：**深层网络不应该被迫在每一层都“完全重写表示”，它应该允许旧信息被低阻力地保留下来。**

### 1.2 ResNet：把“保留旧信息”简化成 identity shortcut

真正把这件事做成时代拐点的是 ResNet。它把复杂的门控简化为一个极其强势的结构性偏置：

$$
y = x + F(x)
$$

其中：

- $x$ 是输入；
- $F(x)$ 是当前残差块学习到的修正项；
- 输出是“原表示 + 增量修正”。

这看似只是把一层写成了“原值加更新量”，但它带来了三个非常深的后果。

#### 1.2.1 优化角度：学习增量通常比重写整体更容易

如果理想映射本来就接近恒等变换，那么让网络学习 $F(x) \approx 0$ 往往比让网络从头逼近 $H(x) \approx x$ 更简单。也就是说，残差参数化不是只改了公式，而是改了学习问题的难度形态。

#### 1.2.2 梯度角度：identity path 提供了低阻抗通路

反向传播时，梯度不必完全穿过复杂非线性链条才能回到前面层，它还可以沿 identity shortcut 直接流动。于是，深层网络中常见的梯度衰减、优化不稳定会明显缓解。

#### 1.2.3 表示角度：每层更像“迭代修正器”而不是“彻底重编码器”

ResNet 之后，我们开始更自然地把深度网络理解成一个迭代 refinement 过程：每一层不是重新发明一个新表示，而是在已有表示上做局部修正。

### 1.3 传统残差解决了什么，没解决什么

传统残差真正解决的是：

- 深层网络难训练
- 梯度传播困难
- 更深不一定更好的退化问题

但它还没有系统回答这些问题：

- 多个深层模块的输出应如何跨层组织？
- 旧信息和新信息是否只能“硬加”？
- 如果每层都把结果压回同一条流，信息是否会混叠？

这些问题在 CNN 时代不算最突出，但到了 Transformer 时代会被放大很多倍。

## 2. Transformer 把残差变成 residual stream

### 2.1 在 Transformer 里，残差不再只是捷径

在 [[Attention-Is-All-You-Need]] 中，每个子层外面都包着 `Add & Norm`。原始 Transformer 使用的是更接近 Post-LN 的写法：

$$
x_{l+1} = \mathrm{LN}(x_l + \mathrm{Sublayer}(x_l))
$$

后来在大模型训练里，更常见的是 Pre-LN 形式：

$$
x_{l+1} = x_l + \mathrm{Sublayer}(\mathrm{LN}(x_l))
$$

这两种写法的训练性质不同，但它们都共享一个更重要的结构事实：

**同一条向量流 $x_0, x_1, \dots, x_L$ 会贯穿整个模型深度，并被每个注意力层和前馈层反复读取、更新、传递。**

这就是 residual stream（残差流）的核心直觉。

### 2.2 为什么说 residual stream 是“表示主干”

在 ResNet 里，shortcut 常被理解为帮助优化的旁路。但在 Transformer 里，更准确的说法是：

- 注意力层从当前 residual stream 读入上下文；
- 前馈层在当前 residual stream 上做通道维度的非线性变换；
- 每一层都把自己的更新再次写回 residual stream；
- 下一层继续在这条 stream 上计算。

所以 residual stream 不只是“跳过去的老信息”，而是 **模型整段计算链条共享的工作内存（working memory）**。

这会带来一个重要认知升级：

> [!note]
> 从 Transformer 开始，残差连接的意义已经从“帮助深层训练”升级为“承载全模型的表示流”。

### 2.3 Pre-LN 与 Post-LN 为什么值得提

这一点很重要，因为它体现了社区对 residual stream 稳定性的持续调优。

- `Post-LN` 更接近原始 Transformer 写法，但深层训练更容易不稳。
- `Pre-LN` 把归一化提前，通常更利于深层 Transformer 和大模型训练。

换句话说，在 Transformer 时代，研究者已经不仅关心“有没有残差”，而是在关心：

- 残差流怎么被读写；
- 归一化在残差流哪一侧；
- 不同子层如何共享这条流；
- 这条流会不会成为训练不稳定的根源。

这正是后面 HC、mHC、注意力残差会接手的问题。

## 3. 固定相加的局限：为什么单一 residual stream 不够了

### 3.1 经典更新规则其实非常刚性

如果把很多 Transformer 块抽象掉细节，它们的深度更新通常都长这样：

$$
x_{l+1} = x_l + \Delta_l
$$

其中 $\Delta_l$ 可能来自注意力层，也可能来自前馈层，但不管来源如何，最终都会被 **直接加回同一条 residual stream**。

这套设计足够简单、足够稳定，也足够成功；但它有一个被长期掩盖的隐含假设：

**所有层产生的信息，都适合被无差别压回同一条向量流里。**

模型一旦从几十层走向上百层、从中小模型走向超大模型，这个假设就越来越可疑。

### 3.2 固定相加带来的四个局限

#### 3.2.1 信息混叠

每层输出都被直接加回同一条流，会导致不同层语义、不同尺度、不同功能的更新在同一表示空间中持续叠加。随着深度增加，stream 很容易变成“所有东西都在里面，但很难区分谁贡献了什么”的混合体。

#### 3.2.2 深层路径利用不灵活

固定加法意味着网络只能使用一种默认融合方式：**把新信息直接叠到旧信息上**。但有些层可能更适合保守更新，有些层更适合强重写，还有些层可能更想引用更早层而不是仅仅依赖上一层。

#### 3.2.3 所有层共享同一种聚合规则

不管是浅层、深层、注意力层还是前馈层，默认的聚合操作几乎都是加法。这相当于把所有深度交互都压缩成一种固定通信协议。

#### 3.2.4 难以细粒度控制跨层信息路由

如果我们希望模型能够显式决定“哪些信息应该继续沿主流保留，哪些应该送入另一个子流，哪些应该在更晚层再被取回”，那么单一 residual stream + 固定加法就显得过于粗糙。

### 3.3 从“有没有残差”转向“怎么组织残差”

这就是近两年很多工作共同的出发点。研究问题已经从：

- “残差连接能不能让网络更深”

逐渐变成：

- “残差流里到底应该存什么”
- “层与层之间如何沿深度交换信息”
- “旧信息和新信息是否该走不同通道”
- “跨层聚合到底应该是加法、加权平均、门控还是注意力”

后面的 DenseFormer、LAuReL、HC、mHC、Attention Residuals，本质上都在回答这组问题。

## 4. 过渡阶段：从固定加法走向可学习跨层聚合

在直接进入 HC 之前，先看两类很有代表性的过渡工作。它们的重要性不在于“已经给出了最终答案”，而在于它们非常明确地暴露了一个趋势：

**社区开始不满足于“只和上一层相加”这件事。**

### 4.1 DenseFormer：从上一层读取，变成从多层聚合

DenseFormer 的核心直觉可以概括为一句话：

> [!tip]
> 如果深层表示的价值来自不同深度的累积，那么每一层也许不该只看上一层，而应该显式聚合多个历史层。

它的代表性做法是引入沿深度方向的加权聚合。概念上可以抽象成：

$$
\tilde{x}_l = \sum_{i=0}^{l} \alpha_{l,i} x_i, \quad \sum_{i=0}^{l} \alpha_{l,i}=1
$$

这里不强调论文中的具体工程细节，而强调思想变化：

- 传统残差默认只继承 $x_l$
- DenseFormer 允许当前层从多个历史层中读信息
- 跨层交互从“局部一跳”开始转向“深度方向的汇聚”

它像是在告诉我们：**residual stream 也许不该是一根单线，而应该更像一个沿深度展开的信息池。**

### 4.2 LAuReL：让残差层本身变成可学习聚合器

学习增强残差层（Learned Augmented Residual Layer, LAuReL）的价值在于，它比传统 $x + F(x)$ 更进一步：**残差层本身不再只是固定形式，而是允许模型学习更合适的残差增强方式。**

如果说 DenseFormer 更像“显式地把多层状态拿来做加权平均”，那么 LAuReL 则更像是在强调：

- 残差项不是只能被简单相加；
- 不同层的信息可以通过学习到的方式进行组合；
- 残差层本身可以被设计成一个更灵活的信息整合模块。

这类工作特别适合作为桥梁理解，因为它们把社区的注意力从“层内算子”慢慢推向了“层间信息流设计”。

### 4.3 这一阶段的共同意义

DenseFormer 与 LAuReL 的共同点不在于公式完全一致，而在于它们都表达了同一个方向：

- 残差不必只是一条单流；
- 跨层聚合不必只靠固定加法；
- 深度方向本身可以成为可建模的维度。

这正是 HC 出现的思想土壤。

## 5. 超连接（Hyper-Connections, HC）：把单流残差变成多流动态连接

### 5.1 HC 想改的不是一个小细节，而是整套残差通信协议

Hyper-Connections 的关键洞见是：**如果 residual stream 是整个 Transformer 的共享工作内存，那么把所有信息都塞进同一条流里，也许本来就是不必要的限制。**

于是它做了一件非常关键的事：

- 不再只有一条 residual stream；
- 而是引入多条并行 residual streams；
- 并让层与层之间学会如何把信息分配、混合、回收、再注入这些 streams。

这时，模型的深度交互不再是“上一层输出直接加回当前流”，而更像一个 **多通道深度路由系统**。

### 5.2 从单流到多流，变化到底在哪里

传统残差可抽象为：

$$
x_{l+1} = x_l + f_l(x_l)
$$

HC 的思想则更接近：

$$
\mathbf{s}_{l+1} = \mathcal{G}_l(\mathbf{s}_l, f_l(\mathbf{s}_l))
$$

其中：

- $\mathbf{s}_l$ 不再是单一向量流，而是多条 residual streams 的集合；
- $\mathcal{G}_l$ 表示某种可学习的分配、混合与聚合机制；
- 当前层产生的信息不必全部回写到同一条主流里，而可以按功能或时机写入不同子流。

这里我刻意用了抽象写法，因为理解 HC 的重点不是死记论文记号，而是把握它引入的新自由度：

- **信息可以分流**
- **信息可以跨流组合**
- **不同深度的层可以通过更灵活的路径交换状态**

### 5.3 为什么这件事重要

如果 residual stream 是“深度方向上的工作内存”，那么 HC 实际上是在给这个工作内存做结构升级：

- 从单寄存器，变成多寄存器；
- 从固定写回规则，变成可学习路由；
- 从“所有层都共用一种加法协议”，变成“不同信息可走不同路径”。

这带来的直觉收益包括：

- 更少的信息拥挤与混叠；
- 更强的跨层信息复用能力；
- 更灵活的深度通信机制；
- 在大模型中可能更好的表示组织能力。

### 5.4 该怎么理解 HC 的本质

我觉得最好的理解方式不是“它又发明了一种新的残差公式”，而是：

> [!important]
> HC 把残差连接从“一个恒等旁路”升级成了“深度方向上的信息交换网络”。

这一步非常关键，因为它意味着研究对象已经不是单层 block 的局部结构，而是整个深度栈中的全局信息流。

## 6. 流形约束超连接（Manifold-Constrained Hyper-Connections, mHC）：为什么 HC 还需要几何约束

### 6.1 HC 变强了，也变更难控了

HC 给了模型更多自由度，但自由度从来都不是免费午餐。多流、混合、路由一旦增强，研究者立刻会面对几个问题：

- 路由是否稳定？
- 多条 residual streams 的几何结构是否会发散？
- 表示混合是否会引入新的训练不稳定？
- 更强的表达能力会不会伴随更难的优化行为？

这正是 mHC 要解决的问题。

### 6.2 mHC 的核心直觉：给多流残差加上几何纪律

mHC 并不是要推翻 HC，而是承认 HC 的方向是对的，同时认为：

**多流残差不能只靠“让模型自由学习”，还需要某种几何约束来让这种自由度可训练、可控制、可泛化。**

从概念上看，mHC 做的是把 HC 中更自由的跨流混合限制在一个更规整的结构里。你可以把它理解成：

- 不是任意方向都能混；
- 不是任意路径都值得走；
- 模型的残差流交互最好落在某个更稳定的几何子空间或流形约束下。

### 6.3 为什么“流形约束”在这里有意义

“流形”这个词容易让人觉得太数学化，但从工程直觉上可以把它理解成三件事：

#### 6.3.1 约束表示不要乱跑

如果多条 residual streams 的状态空间过于自由，模型可能会学到极不规则、局部有效但整体不稳的混合模式。几何约束的第一作用，就是让表示演化更有边界。

#### 6.3.2 约束混合规则不要过度病态

HC 的强项在于动态混合，风险也在于动态混合。mHC 的一大意义就是把“混”这件事做得更可控，而不是任由路由行为无限膨胀。

#### 6.3.3 把表达能力和训练稳定性重新平衡

很多结构创新失败，不是因为表达力不够，而是因为优化行为失控。mHC 的定位正是在这两个目标之间加一道桥：**保留 HC 的多流优势，同时降低训练风险。**

### 6.4 mHC 不是独立分支，而是 HC 的直接延伸

这点一定要明确，因为容易写偏。

- HC 解决的是“多流动态连接怎么建立”
- mHC 解决的是“这种多流动态连接怎么更稳、更可训练”

所以 mHC 更像是 **HC 的稳定化版本 / 约束化版本**，而不是另起炉灶的平行体系。

## 7. 注意力残差：从 DeepCrossAttention 到 Attention Residuals

如果说 HC / mHC 的关键词是“多流”和“约束”，那么注意力残差这条线的关键词就是：

**把深度方向的残差聚合，直接做成注意力问题。**

### 7.1 为什么注意力会自然进入残差设计

注意力机制最擅长做的事情就是：

- 从多个候选信息源中选择重要部分；
- 给不同信息源分配不同权重；
- 用内容相关的方式而不是固定规则做聚合。

而这恰好也是残差流升级时最需要的能力。

如果我们承认“当前层不一定只该依赖上一层，而可能需要从多层历史状态里取信息”，那么一个非常自然的问题就是：

**为什么不直接在深度维度上做 attention？**

### 7.2 DeepCrossAttention：注意力化跨层残差的前驱

DeepCrossAttention 可以看成一个非常清晰的信号：**跨层残差不一定非要靠加权平均或门控，也可以直接用 attention 来完成。**

这类方法的关键变化在于：

- 当前层不再机械地接收上一层输出；
- 它可以跨深度地查询更早层的表示；
- 跨层依赖关系变成内容相关的，而不是固定结构写死的。

于是，残差不再只是把旧表示“带过去”，而更像是在多层历史状态之间做一次有选择的信息检索。

### 7.3 注意力残差（Attention Residuals）：把 residual stream 直接注意力化

截至 `2026-03-25`，最值得作为“最新注意力残差”代表工作的，是 `2026-03-16` 提交到 arXiv 的 **Attention Residuals: Reinventing the Transformer Residual Stream**。

它最值得注意的地方，不是又在某个 block 里加了一个 attention，而是它把问题问得更直接：

**既然 residual stream 本质上是在深度维度上传递与聚合信息，那么为什么 residual update 仍必须是固定加法？**

从思想上，它更接近下面这种抽象：

$$
x_{l+1} = x_l + \sum_{i \le l} \alpha_{l,i} V_i,
$$

其中注意力权重满足：

$$
\alpha_{l,i} = \mathrm{softmax}(q_l^\top k_i)
$$

这里的重点不是具体符号，而是结构转变：

- 传统残差：直接加法
- DenseFormer / LAuReL：可学习跨层聚合
- HC / mHC：多流动态连接与约束
- Attention Residuals：把跨层聚合彻底提升为深度维度上的注意力选择

### 7.4 这一阶段真正改变了什么

注意力残差的出现，说明研究者已经不再满足于“让 residual 更聪明一点”，而是在重新定义 residual stream 本身：

- residual stream 不再只是被动累加器；
- 它开始像一个可检索、可选择、可重组的深度记忆系统；
- “层与层之间如何通信”正在从固定拓扑转向内容自适应拓扑。

所以这一节最值得记住的结论是：

> [!success]
> 残差连接正在从“固定加法的恒等旁路”演化为“深度维度上的动态注意力聚合器”。

## 8. 横向对比表

| 方法 | 年份 | 残差形态 | 核心机制 | 是否多流 | 是否显式注意力化 | 主要收益 | 主要代价 / 风险 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Highway Networks | 2015 | 门控跳连 | transform gate + carry gate | 否 | 否 | 让深层网络保留旧信息、降低训练难度 | 结构较复杂，门控带来额外参数与优化负担 |
| ResNet | 2015 | identity residual | $y=x+F(x)$ | 否 | 否 | 极大缓解深层退化，训练更稳定 | 融合方式固定，跨层交互能力有限 |
| Transformer residual stream | 2017 | 单流残差流 | `Add & Norm`，统一读写同一条 stream | 否 | 否 | 成为整个 Transformer 的表示主干 | 所有更新压回同一条流，容易信息混叠 |
| DenseFormer | 2024 | 跨层加权聚合 | depth-wise weighted averaging | 否 | 否 | 让当前层显式吸收多层历史状态 | 聚合规则增强后，设计和调参更复杂 |
| LAuReL | 2024 / 2025 | 学习式增强残差 | 让残差层本身变成可学习聚合器 | 否 | 否 | 比固定加法更灵活地整合层间信息 | 表达力提升同时也增加优化复杂度 |
| Hyper-Connections (HC) | 2024 | 多流动态残差 | 多 residual streams + 动态混合 / 路由 | 是 | 否 | 缓解单流拥挤，增强深度通信能力 | 路由更复杂，训练和实现难度上升 |
| Manifold-Constrained Hyper-Connections (mHC) | 2025 | 约束化多流残差 | 在 HC 上增加几何 / 流形约束 | 是 | 否 | 在保留多流优势时提升稳定性 | 设计更精细，对约束形式更敏感 |
| DeepCrossAttention | 2025 | 注意力化跨层残差 | 沿深度方向做 cross-attention | 可视作部分多路 | 是 | 让跨层依赖从固定拓扑转为内容相关选择 | 计算与实现更复杂，可能引入额外延迟 |
| Attention Residuals | 2026 | 深度注意力残差流 | 以注意力方式重构 residual stream 聚合 | 可支持多源聚合 | 是 | 把残差从固定相加升级为动态检索与聚合 | 需要重新权衡复杂度、稳定性与收益 |

## 9. 我的理解与记忆框架

如果只记住几句话，我建议记下面这些。

1. `Highway -> ResNet` 这一段，核心问题是“深层网络为什么难训练”，答案是给旧信息留一条低阻力通路。
2. `ResNet -> Transformer` 这一段，核心变化是残差从“优化捷径”变成了“表示主干”，即 residual stream。
3. 一旦 residual stream 成为主干，问题就不再是“要不要残差”，而是“这条流该怎么组织”。
4. `DenseFormer / LAuReL` 代表的是第一波觉醒：固定加法并不是唯一选择，跨层聚合本身值得建模。
5. `HC` 的关键不是“多加几条 skip”，而是把残差通信协议从单流升级为多流动态路由。
6. `mHC` 的关键不是另起一派，而是给 HC 加上几何纪律，让多流残差更稳、更可训。
7. `DeepCrossAttention -> Attention Residuals` 代表第二次升级：跨层残差不只是可学习，还可以直接内容相关地做注意力聚合。
8. 整条主线可以概括为：**残差连接正在从“恒等旁路”走向“深度路由器”，再走向“深度注意力记忆系统”。**

再把最重要的一句单独摘出来：

> [!abstract]
> 传统残差解决深层优化；Transformer 把残差变成 residual stream；HC / mHC 在多流与稳定性上扩展 residual stream；Attention Residuals 则把跨层残差进一步注意力化。

## 10. 两张图记住整条路线

### 10.1 时间线

```mermaid
graph LR
    A[2015<br/>Highway Networks] --> B[2015<br/>ResNet]
    B --> C[2017<br/>Transformer Residual Stream]
    C --> D[2024<br/>DenseFormer]
    D --> E[2024/2025<br/>LAuReL]
    E --> F[2024<br/>HC]
    F --> G[2025<br/>mHC]
    G --> H[2025<br/>DeepCrossAttention]
    H --> I[2026-03-16<br/>Attention Residuals]
```

### 10.2 从单流残差到注意力残差

```mermaid
flowchart TD
    A[传统残差<br/>x + F（x）] --> B[Transformer residual stream<br/>统一主干流]
    B --> C[可学习跨层聚合<br/>DenseFormer / LAuReL]
    C --> D[多流动态连接<br/>HC]
    D --> E[多流 + 几何约束<br/>mHC]
    E --> F[深度方向 cross-attention<br/>DeepCrossAttention]
    F --> G[深度维度注意力聚合<br/>Attention Residuals]
```

## 11. 参考论文与链接

1. Srivastava, Greff, Schmidhuber. *Highway Networks*. 2015. [arXiv](https://arxiv.org/abs/1505.00387)
2. He, Zhang, Ren, Sun. *Deep Residual Learning for Image Recognition*. 2015. [arXiv](https://arxiv.org/abs/1512.03385)
3. Vaswani et al. *Attention Is All You Need*. 2017. [arXiv](https://arxiv.org/abs/1706.03762)
4. DenseFormer. *Enhancing Information Flow in Transformers via Depth Weighted Averaging*. 2024. [arXiv](https://arxiv.org/abs/2402.02622)
5. LAuReL. *Learned Augmented Residual Layer*. 2024 preprint / 2025 venue version. [arXiv](https://arxiv.org/abs/2411.07501)
6. Hyper-Connections. *Hyper-Connections for Large Language Models*. 2024. [arXiv](https://arxiv.org/abs/2409.19606)
7. mHC. *Manifold-Constrained Hyper-Connections for Training Large Language Models*. 2025. [arXiv](https://arxiv.org/abs/2512.24880)
8. Heddes et al. *DeepCrossAttention: Supercharging Transformer Residual Connections*. 2025. [PMLR](https://proceedings.mlr.press/v267/heddes25a.html)
9. *Attention Residuals: Reinventing the Transformer Residual Stream*. arXiv 提交日期：`2026-03-16`。 [arXiv](https://arxiv.org/abs/2603.15031)

## 12. 最后一句

如果把 ResNet 时代的残差理解成“让网络更容易学到增量修正”，那么今天的大模型残差研究已经在问一个更大的问题：

**模型沿深度传播的，究竟应该是一条被动累加的向量流，还是一个可路由、可约束、可注意力检索的动态记忆系统？**

而从 HC、mHC 到 Attention Residuals，这个问题的答案正越来越倾向于后者。
