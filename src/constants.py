from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

from torchvision.models import (
    AlexNet_Weights,
    MobileNet_V2_Weights,
    ResNet18_Weights,
    VGG16_Weights,
    alexnet,
    mobilenet_v2,
    resnet18,
    vgg16,
)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    builder: Callable
    weights: object


@dataclass(frozen=True)
class ArchitectureStage:
    name: str
    stage_label: str
    operator: str
    output_shape: str
    stage_type: str
    blocks: str
    stride_or_downsample: str
    channels_or_width: str
    visual_note: str
    special_path: str = "main"

    @property
    def note(self) -> str:
        return self.visual_note


@dataclass(frozen=True)
class ArchitectureProfile:
    family: str
    input_resolution: str
    backbone_summary: str
    classifier_summary: str
    use_case: str
    keywords: Tuple[str, ...]
    highlights: Tuple[str, ...]
    takeaway: str
    strengths: Tuple[str, ...]
    limitations: Tuple[str, ...]
    best_for: str
    poor_for: str
    stages: Tuple[ArchitectureStage, ...]


MODEL_SPECS = OrderedDict(
    [
        (
            "alexnet",
            ModelSpec(
                key="alexnet",
                display_name="AlexNet",
                builder=alexnet,
                weights=AlexNet_Weights.DEFAULT,
            ),
        ),
        (
            "vgg16",
            ModelSpec(
                key="vgg16",
                display_name="VGG16",
                builder=vgg16,
                weights=VGG16_Weights.DEFAULT,
            ),
        ),
        (
            "resnet18",
            ModelSpec(
                key="resnet18",
                display_name="ResNet18",
                builder=resnet18,
                weights=ResNet18_Weights.DEFAULT,
            ),
        ),
        (
            "mobilenet_v2",
            ModelSpec(
                key="mobilenet_v2",
                display_name="MobileNetV2",
                builder=mobilenet_v2,
                weights=MobileNet_V2_Weights.DEFAULT,
            ),
        ),
    ]
)

MODEL_ORDER = list(MODEL_SPECS.keys())
MODEL_DISPLAY_ORDER = [MODEL_SPECS[key].display_name for key in MODEL_ORDER]

DEFAULT_SAMPLE_COUNTS = {
    "stl10": 200,
    "caltech101": 120,
}

MODEL_COLORS = {
    "AlexNet": "#4C78A8",
    "VGG16": "#F58518",
    "ResNet18": "#54A24B",
    "MobileNetV2": "#B279A2",
    "SE-ResNet18": "#E45756",
}

DATASET_COLORS = {
    "stl10": "#72B7B2",
    "caltech101": "#E45756",
    "all": "#4C78A8",
}

PAPER_THEME = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "#FBFBFC",
    "axes.edgecolor": "#222222",
    "axes.titleweight": "bold",
    "axes.labelweight": "regular",
    "axes.grid": True,
    "grid.color": "#D9DEE7",
    "grid.linestyle": "--",
    "grid.alpha": 0.35,
    "legend.frameon": False,
    "savefig.facecolor": "white",
}

STL10_CLASSES = [
    "airplane",
    "bird",
    "car",
    "cat",
    "deer",
    "dog",
    "horse",
    "monkey",
    "ship",
    "truck",
]

# 这里采用“关键词命中”的近似语义评测，目标是衡量 ImageNet 预训练模型在异构标签空间上的迁移表现。
STL10_KEYWORDS: Dict[str, List[str]] = {
    "airplane": ["airplane", "aircraft", "airliner", "warplane", "wing"],
    "bird": [
        "bird",
        "hen",
        "cock",
        "jay",
        "magpie",
        "robin",
        "bulbul",
        "kite",
        "vulture",
        "eagle",
        "owl",
        "duck",
        "goose",
        "swan",
        "pelican",
    ],
    "car": [
        "car",
        "cab",
        "convertible",
        "jeep",
        "limousine",
        "sports car",
        "sedan",
        "coupe",
        "minivan",
        "racer",
    ],
    "cat": ["cat", "kitten", "tabby", "persian", "siamese", "lynx"],
    "deer": ["deer", "stag", "doe", "gazelle", "antelope", "elk", "reindeer"],
    "dog": [
        "dog",
        "puppy",
        "terrier",
        "retriever",
        "spaniel",
        "shepherd",
        "husky",
        "poodle",
        "beagle",
        "hound",
        "chihuahua",
        "malamute",
        "dingo",
    ],
    "horse": ["horse", "pony", "stallion", "mare", "sorrel", "zebra"],
    "monkey": [
        "monkey",
        "macaque",
        "baboon",
        "capuchin",
        "langur",
        "gibbon",
        "chimpanzee",
        "gorilla",
        "orangutan",
        "lemur",
        "guenon",
    ],
    "ship": ["ship", "boat", "liner", "submarine", "destroyer", "carrier", "catamaran", "schooner"],
    "truck": [
        "truck",
        "lorry",
        "pickup",
        "trailer",
        "tow truck",
        "dump truck",
        "fire engine",
        "ambulance",
        "van",
        "moving van",
    ],
}

CALTECH101_KEYWORDS: Dict[str, List[str]] = {
    "airplanes": ["airplane", "aircraft", "airliner", "warplane"],
    "butterfly": ["butterfly", "monarch", "sulphur butterfly"],
    "cellphone": ["cellphone", "cellular telephone", "mobile phone", "telephone"],
    "dalmatian": ["dalmatian", "dog"],
    "dolphin": ["dolphin"],
    "electric_guitar": ["electric guitar", "guitar", "acoustic guitar"],
    "elephant": ["elephant"],
    "flamingo": ["flamingo"],
    "grand_piano": ["grand piano", "piano"],
    "helicopter": ["helicopter"],
    "laptop": ["laptop", "notebook"],
    "pizza": ["pizza"],
}

CALTECH101_QUANT_CATEGORIES = tuple(CALTECH101_KEYWORDS.keys())
CALTECH101_EXCLUDED = {"BACKGROUND_Google"}

MODEL_ARCHITECTURES = {
    "alexnet": ArchitectureProfile(
        family="Classic CNN",
        input_resolution="3×224×224",
        backbone_summary="大卷积核 + 浅层卷积堆叠 + 三次池化，强调经典特征抽取路径。",
        classifier_summary="4096→4096→1000 的全连接分类头，参数量较大。",
        use_case="适合作为经典 CNN 基线与教学展示模型。",
        keywords=("经典卷积", "大卷积核", "全连接头", "教学基线"),
        highlights=(
            "结构直观，便于解释卷积网络早期设计。",
            "参数量较大，但在简单类别上往往给出高置信预测。",
        ),
        takeaway="Large-kernel pioneer with aggressive early downsampling and a heavy classifier.",
        strengths=(
            "大卷积核提供强感受野，推理路径直观。",
            "粗粒度目标上常有较高置信预测。",
        ),
        limitations=(
            "全连接头很重，参数与显存占用偏高。",
            "浅层 plain CNN 对复杂细粒度语义有限。",
        ),
        best_for="经典 CNN 基线、教学展示、课堂演示。",
        poor_for="不适合轻量部署与复杂细粒度语义任务。",
        stages=(
            ArchitectureStage(
                name="Stem",
                stage_label="大核起步",
                operator="Conv 11×11, 64, s4 + ReLU",
                output_shape="64×55×55",
                stage_type="stem",
                blocks="1 conv",
                stride_or_downsample="s4 / ↓4",
                channels_or_width="64 ch",
                visual_note="大感受野快速压缩空间分辨率。",
            ),
            ArchitectureStage(
                name="Stage 1",
                stage_label="中层扩展",
                operator="MaxPool + Conv 5×5, 192",
                output_shape="192×27×27",
                stage_type="stage",
                blocks="1 conv",
                stride_or_downsample="pool / ↓2",
                channels_or_width="192 ch",
                visual_note="继续扩大感受野并聚合中层纹理。",
            ),
            ArchitectureStage(
                name="Stage 2",
                stage_label="局部细化",
                operator="Conv 3×3 ×3",
                output_shape="256×13×13",
                stage_type="stage",
                blocks="3 conv",
                stride_or_downsample="pool / ↓2",
                channels_or_width="256 ch",
                visual_note="通过连续 3×3 卷积提取部件级表征。",
            ),
            ArchitectureStage(
                name="Head",
                stage_label="重型分类头",
                operator="Pool + FC 4096 → 4096 → 1000",
                output_shape="1000 logits",
                stage_type="head",
                blocks="3 FC",
                stride_or_downsample="flatten",
                channels_or_width="4096→1000",
                visual_note="大量参数集中在全连接层，决定其部署成本。",
            ),
        ),
    ),
    "vgg16": ArchitectureProfile(
        family="Deep Plain CNN",
        input_resolution="3×224×224",
        backbone_summary="五段 3×3 卷积堆叠，通过更深层级逐步提升表达能力。",
        classifier_summary="4096→4096→1000 的全连接分类头，参数量在四模型中最大。",
        use_case="适合做深层纯卷积结构的对照基线。",
        keywords=("深层卷积", "3×3 堆叠", "参数量大", "纯卷积骨干"),
        highlights=(
            "通过统一的 3×3 卷积设计增强结构规整性。",
            "表达能力强，但推理代价和参数存储成本较高。",
        ),
        takeaway="Uniform 3×3 convolutional stacking yields deep yet highly regular feature hierarchies.",
        strengths=(
            "结构规整，便于分析深层 plain CNN。",
            "较深卷积堆叠增强层级表达能力。",
        ),
        limitations=(
            "参数量与延迟都较高，分类头尤其昂贵。",
            "缺少残差捷径，效率不如现代网络。",
        ),
        best_for="深层 plain CNN 对照、表达上限展示。",
        poor_for="不适合延迟敏感或显存严格受限场景。",
        stages=(
            ArchitectureStage(
                name="Block 1",
                stage_label="浅层纹理",
                operator="Conv 3×3 ×2 + Pool",
                output_shape="64×112×112",
                stage_type="stem",
                blocks="2 conv",
                stride_or_downsample="pool / ↓2",
                channels_or_width="64 ch",
                visual_note="统一小卷积核起步，捕捉边缘与纹理。",
            ),
            ArchitectureStage(
                name="Block 2",
                stage_label="模式增强",
                operator="Conv 3×3 ×2 + Pool",
                output_shape="128×56×56",
                stage_type="stage",
                blocks="2 conv",
                stride_or_downsample="pool / ↓2",
                channels_or_width="128 ch",
                visual_note="通道数翻倍，增强中低层组合模式。",
            ),
            ArchitectureStage(
                name="Block 3",
                stage_label="部件形成",
                operator="Conv 3×3 ×3 + Pool",
                output_shape="256×28×28",
                stage_type="stage",
                blocks="3 conv",
                stride_or_downsample="pool / ↓2",
                channels_or_width="256 ch",
                visual_note="更深卷积堆叠形成部件级特征。",
            ),
            ArchitectureStage(
                name="Block 4",
                stage_label="高层语义",
                operator="Conv 3×3 ×3 + Pool",
                output_shape="512×14×14",
                stage_type="stage",
                blocks="3 conv",
                stride_or_downsample="pool / ↓2",
                channels_or_width="512 ch",
                visual_note="进入高语义表征阶段，空间持续压缩。",
            ),
            ArchitectureStage(
                name="Block 5",
                stage_label="全局整合",
                operator="Conv 3×3 ×3 + Pool",
                output_shape="512×7×7",
                stage_type="stage",
                blocks="3 conv",
                stride_or_downsample="pool / ↓2",
                channels_or_width="512 ch",
                visual_note="深层语义整合，为全连接分类头供给特征。",
            ),
            ArchitectureStage(
                name="Head",
                stage_label="重参数头部",
                operator="FC 4096 → 4096 → 1000",
                output_shape="1000 logits",
                stage_type="head",
                blocks="3 FC",
                stride_or_downsample="flatten",
                channels_or_width="4096→1000",
                visual_note="巨大分类头决定其参数峰值与推理代价。",
            ),
        ),
    ),
    "resnet18": ArchitectureProfile(
        family="Residual Network",
        input_resolution="3×224×224",
        backbone_summary="残差连接缓解深层训练退化问题，兼顾效率与表达能力。",
        classifier_summary="Global Average Pooling + FC 1000，分类头轻量且稳定。",
        use_case="适合作为速度、参数量与泛化表现较平衡的基线。",
        keywords=("残差连接", "平衡基线", "中等规模", "稳定泛化"),
        highlights=(
            "残差结构提升信息流动效率，兼顾精度与速度。",
            "在多种迁移任务中往往表现稳健，是常用基线模型。",
        ),
        takeaway="Residual shortcuts stabilize deep feature reuse and make ResNet18 a balanced default baseline.",
        strengths=(
            "残差路径改善特征复用，结构效率均衡。",
            "分类头轻量，参数与延迟更可控。",
        ),
        limitations=(
            "相较更深残差网络，表达上限仍有限。",
            "极细粒度类别仍受 ImageNet 偏置影响。",
        ),
        best_for="默认平衡基线、迁移对照。",
        poor_for="不适合极致轻量或极深表达上限的两端场景。",
        stages=(
            ArchitectureStage(
                name="Stem",
                stage_label="标准入口",
                operator="Conv 7×7, 64, s2 + MaxPool",
                output_shape="64×56×56",
                stage_type="stem",
                blocks="1 conv",
                stride_or_downsample="s2 + pool",
                channels_or_width="64 ch",
                visual_note="经典大核入口后接池化，快速建立基础特征图。",
            ),
            ArchitectureStage(
                name="Stage 1",
                stage_label="残差保真",
                operator="BasicBlock ×2",
                output_shape="64×56×56",
                stage_type="stage",
                blocks="2 blocks",
                stride_or_downsample="identity",
                channels_or_width="64 ch",
                visual_note="保持空间分辨率，残差支路复用底层信息。",
                special_path="residual",
            ),
            ArchitectureStage(
                name="Stage 2",
                stage_label="首次降采样",
                operator="BasicBlock ×2, s2",
                output_shape="128×28×28",
                stage_type="stage",
                blocks="2 blocks",
                stride_or_downsample="projection / ↓2",
                channels_or_width="128 ch",
                visual_note="通过投影捷径完成通道扩展与尺度压缩。",
                special_path="residual",
            ),
            ArchitectureStage(
                name="Stage 3",
                stage_label="高层增强",
                operator="BasicBlock ×2, s2",
                output_shape="256×14×14",
                stage_type="stage",
                blocks="2 blocks",
                stride_or_downsample="projection / ↓2",
                channels_or_width="256 ch",
                visual_note="残差结构在更高层语义上保持稳定复用。",
                special_path="residual",
            ),
            ArchitectureStage(
                name="Stage 4",
                stage_label="语义压缩",
                operator="BasicBlock ×2, s2",
                output_shape="512×7×7",
                stage_type="stage",
                blocks="2 blocks",
                stride_or_downsample="projection / ↓2",
                channels_or_width="512 ch",
                visual_note="最终 stage 获得最强语义压缩表征。",
                special_path="residual",
            ),
            ArchitectureStage(
                name="Head",
                stage_label="轻量输出头",
                operator="GAP + FC 1000",
                output_shape="1000 logits",
                stage_type="head",
                blocks="GAP + FC",
                stride_or_downsample="global pool",
                channels_or_width="512→1000",
                visual_note="全局平均池化显著降低参数开销。",
            ),
        ),
    ),
    "mobilenet_v2": ArchitectureProfile(
        family="Mobile CNN",
        input_resolution="3×224×224",
        backbone_summary="倒残差 + 深度可分离卷积，在轻量化约束下保留较强表达能力。",
        classifier_summary="Conv 1×1 扩展到 1280 通道后接 GAP + FC 1000。",
        use_case="适合作为轻量化部署与实时演示模型。",
        keywords=("轻量化", "倒残差", "深度可分离卷积", "移动端友好"),
        highlights=(
            "参数量最小，适合做速度与部署成本的对照。",
            "对输入分辨率和语义复杂度更敏感，常见于实时场景。",
        ),
        takeaway="Inverted residual bottlenecks trade channel expansion for efficient mobile-friendly semantics.",
        strengths=(
            "参数量最低，倒残差显著降低计算开销。",
            "适合展示轻量网络如何保留语义表达。",
        ),
        limitations=(
            "对分辨率、背景噪声与细粒度类别更敏感。",
            "单图延迟会受实现与硬件差异影响。",
        ),
        best_for="轻量部署、移动端展示、实时推理。",
        poor_for="不适合追求稳定细粒度高置信识别的任务。",
        stages=(
            ArchitectureStage(
                name="Stem",
                stage_label="轻量入口",
                operator="Conv 3×3, 32, s2",
                output_shape="32×112×112",
                stage_type="stem",
                blocks="1 conv",
                stride_or_downsample="s2 / ↓2",
                channels_or_width="32 ch",
                visual_note="极轻入口卷积后转入倒残差序列。",
            ),
            ArchitectureStage(
                name="Bneck 1",
                stage_label="线性瓶颈",
                operator="IRB t1, c16 ×1",
                output_shape="16×112×112",
                stage_type="stage",
                blocks="1 IRB",
                stride_or_downsample="identity",
                channels_or_width="16 ch",
                visual_note="首个倒残差块不做扩张，用于建立瓶颈表征。",
                special_path="inverted_residual",
            ),
            ArchitectureStage(
                name="Bneck 2",
                stage_label="轻量浅层",
                operator="IRB t6, c24 ×2, s2",
                output_shape="24×56×56",
                stage_type="stage",
                blocks="2 IRB",
                stride_or_downsample="s2 / ↓2",
                channels_or_width="24 ch",
                visual_note="开始使用 expansion ratio=6 与 depthwise 分解。",
                special_path="depthwise",
            ),
            ArchitectureStage(
                name="Bneck 3",
                stage_label="中层增强",
                operator="IRB t6, c32 ×3, s2",
                output_shape="32×28×28",
                stage_type="stage",
                blocks="3 IRB",
                stride_or_downsample="s2 / ↓2",
                channels_or_width="32 ch",
                visual_note="倒残差在较低计算量下扩大中层语义容量。",
                special_path="inverted_residual",
            ),
            ArchitectureStage(
                name="Bneck 4",
                stage_label="高层提炼",
                operator="IRB t6, c64 ×4, s2",
                output_shape="64×14×14",
                stage_type="stage",
                blocks="4 IRB",
                stride_or_downsample="s2 / ↓2",
                channels_or_width="64 ch",
                visual_note="密集 depthwise 模块承担大部分空间-通道变换。",
                special_path="depthwise",
            ),
            ArchitectureStage(
                name="Bneck 5",
                stage_label="语义细化",
                operator="IRB t6, c96 ×3",
                output_shape="96×14×14",
                stage_type="stage",
                blocks="3 IRB",
                stride_or_downsample="identity",
                channels_or_width="96 ch",
                visual_note="在固定尺度上继续增加语义判别能力。",
                special_path="inverted_residual",
            ),
            ArchitectureStage(
                name="Bneck 6",
                stage_label="末端压缩",
                operator="IRB t6, c160 ×3, s2",
                output_shape="160×7×7",
                stage_type="stage",
                blocks="3 IRB",
                stride_or_downsample="s2 / ↓2",
                channels_or_width="160 ch",
                visual_note="末端倒残差压缩空间后，为 head 提供高语义特征。",
                special_path="depthwise",
            ),
            ArchitectureStage(
                name="Head",
                stage_label="部署友好头部",
                operator="Conv 1×1 + GAP + FC 1000",
                output_shape="1000 logits",
                stage_type="head",
                blocks="1×1 + GAP",
                stride_or_downsample="global pool",
                channels_or_width="1280→1000",
                visual_note="先用 1×1 升维，再以轻量 head 输出分类结果。",
            ),
        ),
    ),
}
