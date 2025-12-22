# PathRadMoE: Pathology-Radiology Mixture of Experts Network

> 点击下方链接可在中文和英文版本之间跳转 / Click the links below to switch language.

- [中文说明](#中文说明)
- [English Version](#english-version)

---

## English Version

### Project Introduction

**PathRadMoE** is a multi-task learning framework based on the Mixture of Experts (MoE) and Multi-gate Mixture-of-Experts (MMoE) architectures, designed for efficacy evaluation and survival analysis in Nasopharyngeal Carcinoma (NPC) patients. The model fuses information from two modalities—pathological Whole Slide Images (WSI) and radiological CT images—and uses the MMoE structure to perform classification and survival analysis tasks simultaneously.

### Key Features

- **Multimodal Fusion**: Supports joint analysis of pathological images (WSI) and CT imaging.
- **Multi-task Learning**: Simultaneously performs efficacy evaluation (classification) and survival time prediction (survival analysis).
- **Mixture of Experts Architecture**: Adopts the MMoE framework to allocate specialized expert networks for different tasks while sharing low-level representations.
- **Flexible Modality Selection**: Supports single-modality (CT-only or WSI-only) and multi-modality (CT+WSI) training.
- **Cross-Validation**: Supports K-fold cross-validation.
- **External Validation**: Supports validation using the external HuaYi dataset.

### Project Structure

```text
PathRadMoE/
├── datasets/                 # Data loading modules
│   ├── Data.py              # Dataset classes
│   ├── data_interface.py    # PyTorch Lightning data interface
│   └── __init__.py
├── models/                   # Model definitions
│   ├── PathRadMoE.py        # MoE multi-task model
│   ├── model_interface.py   # PyTorch Lightning model interface
│   ├── model_utils.py       # Model utility functions
│   └── __init__.py
├── MyLoss/                   # Loss functions
├── MyOptimizer/              # Optimizers
├── utils/                    # Utility functions
├── scripts/                  # Training scripts
├── Survival/                 # Configuration files (e.g., LANPC)
├── survival_data_with_labels.csv  # Data labels file
├── train.py                  # Main training script
└── README.md                 # This file
```

### Data Format (from `survival_data_with_labels.csv`)

The dataset consists of samples from NPC patients. Each row corresponds to one patient case.

#### Basic Information

- `case_id`: Case ID
- `patient_id`: Patient ID (used to match imaging features and CT images)

#### Efficacy Evaluation (Classification Task)

- `EfficacyEval`: Label for efficacy evaluation
  - `CR` (Complete Response)
  - `PR` (Partial Response)
  - `SD` (Stable Disease)
- **Model Mapping**: `CR/PR → 0`, `SD → 1`

#### Survival Analysis (Example: OS - Overall Survival)

- `os_censorship`: Censoring flag (0 = censored, 1 = event)
- `OS`: Cutoff date
- `os_months`: Survival time (in months)
- `os_label`: Discrete survival label (0–3)
- `os_fold`: Cross-validation fold index

> Other survival endpoints such as DFS/PFS/DMFS/LRFS also have corresponding fields in the CSV, defined similarly to OS.

#### Imaging Data

- `Image`: Filename/path of imaging data, used to align with pre-extracted features or raw images.

### Data Input Requirements

The model requires the following inputs:

1. **Pathological Features** (`.pt` files)
   - Location: `{data_high_dir}/{case_id}.pt`
   - Content: Feature vectors extracted from WSIs (PyTorch Tensor)

2. **Radiomics Features** (CSV file)
   - T1 phase features: Radiomics features extracted from T1-weighted CT.
   - T2 phase features: Radiomics features extracted from T2-weighted CT.

3. **CT Images** (PNG files)
   - Location: `{ct_image_dir}/{patient_id}/T1_roi.png`
   - Format: RGB image, resized to 224×224 during loading.

### Installation

```bash
pip install torch torchvision
pip install pytorch-lightning
pip install pandas numpy
pip install h5py pillow
pip install setproctitle
```

### Usage

#### Basic Training Commands

```bash
# Multi-task Training (Classification + Survival Analysis)
python train.py \
    --stage='train' \
    --config="Survival/LANPC/PathRadMoE.yaml" \
    --gpus=0 \
    --fold=0 \
    --task='prog' \
    --seed=0 \
    --modality='both' \
    --task_mode='multi'

# Classification Task Only
python train.py \
    --stage='train' \
    --config="Survival/LANPC/PathRadMoE.yaml" \
    --gpus=0 \
    --fold=0 \
    --task='cls' \
    --seed=0 \
    --modality='both' \
    --task_mode='cls_only'

# Survival Analysis Task Only
python train.py \
    --stage='train' \
    --config="Survival/LANPC/PathRadMoE.yaml" \
    --gpus=0 \
    --fold=0 \
    --task='prog' \
    --seed=0 \
    --modality='both' \
    --task_mode='surv_only'
```

#### Modality Selection

```bash
# Use CT images only
python train.py --modality='ct' [other arguments]

# Use pathological images (WSI) only
python train.py --modality='wsi' [other arguments]

# Use multi-modal (CT + WSI)
python train.py --modality='both' [other arguments]
```

#### External Validation

```bash
# Use the external HuaYi dataset as the validation set
python train.py --use_huayi_val [other arguments]
```

#### Test Mode

```bash
python train.py \
    --stage='test' \
    --config="Survival/LANPC/PathRadMoE.yaml" \
    --gpus=0 \
    --fold=0
```

### Key Arguments (Partial)

- `--config`: Path to the configuration file.
- `--stage`: Execution stage (`train` / `test`).
- `--task`: Task type (`cls` for classification / `prog` for prognosis/survival).
- `--gpus`: GPU device ID.
- `--epochs`: Number of training epochs.
- `--patience`: Patience for early stopping.
- `--fold`: Cross-validation fold index.
- `--modality`: Modality selection (`ct` / `wsi` / `both`).
- `--task_mode`: Task mode (`cls_only` / `surv_only` / `multi`).

### Model Architecture

```python
PathRadMoE(
    dim_in=768,              # Input feature dimension
    n_classes_cls=2,         # Number of classes for classification
    n_classes_surv=4,        # Number of discrete intervals for survival
    gate=False,              # Whether to use gated attention
    num_experts=4,           # Number of expert networks
    use_ct_image=True,       # Whether to use CT images
    ct_feature_dim=2048,     # CT feature dimension (ResNet50)
    modality='both'          # Modality mode
)
```

Key components:

1. **Pathological Feature Extraction**: Attention-based pooling for WSI patch features.
2. **CT Feature Extraction**: ResNet50 pre-trained model for CT feature extraction.
3. **Feature Fusion Layer**: Fuses multi-modal features.
4. **MMoE Layer**: Multiple expert networks with task-specific gates for multi-task learning.
5. **Task Heads**:
   - Classification head: Predicts efficacy evaluation (CR/PR vs SD).
   - Survival head: Predicts discretized survival time intervals.

### Performance Metrics

#### Classification Task

- Accuracy
- AUC-ROC

#### Survival Analysis Task

- C-Index (Concordance Index)


---

## 中文说明

### 项目简介

**PathRadMoE** 是一个基于混合专家（Mixture of Experts, MoE）和多门控混合专家（MMoE）架构的多任务学习框架，用于鼻咽癌（Nasopharyngeal Carcinoma, NPC）患者的疗效评估与生存分析。模型融合了两种模态的信息：病理全切片图像（Whole Slide Image, WSI）和放射影像（CT），通过 MMoE 结构同时完成分类任务和生存分析任务。

### 主要特性

- **多模态融合**：支持病理图像（WSI）和 CT 影像的联合分析。
- **多任务学习**：同时进行疗效评估（分类）和生存时间预测（生存分析）。
- **混合专家架构**：采用 MMoE 框架，为不同任务分配专门的专家网络，同时共享底层特征。
- **灵活的模态选择**：支持单模态（仅 CT 或仅 WSI）和多模态（CT+WSI）训练。
- **交叉验证**：支持 K 折交叉验证。
- **外部验证集**：支持使用华翊（HuaYi）外部数据集进行验证。

### 项目结构

```text
PathRadMoE/
├── datasets/                 # 数据加载模块
│   ├── Data.py              # 数据集类
│   ├── data_interface.py    # PyTorch Lightning 数据接口
│   └── __init__.py
├── models/                   # 模型定义
│   ├── PathRadMoE.py        # MoE 多任务模型
│   ├── model_interface.py   # PyTorch Lightning 模型接口
│   ├── model_utils.py       # 模型工具函数
│   └── __init__.py
├── MyLoss/                   # 损失函数
├── MyOptimizer/              # 优化器
├── utils/                    # 工具函数
├── scripts/                  # 训练脚本
├── Survival/                 # 配置文件（LANPC 等）
├── survival_data_with_labels.csv  # 带标注的生存数据
├── train.py                  # 主训练脚本
└── README.md                 # 本文件
```

### 数据格式（基于 `survival_data_with_labels.csv`）

数据集包含鼻咽癌患者样本，每一行对应一例病例。常用字段示例如下：

#### 基本信息

- `case_id`：病例 ID
- `patient_id`：患者 ID（与影像特征和 CT 图像路径对应）

#### 疗效评估（分类任务）

- `EfficacyEval`：疗效评估标签
  - `CR`：完全缓解
  - `PR`：部分缓解
  - `SD`：疾病稳定
- **模型映射**：`CR/PR → 0`，`SD → 1`

#### 生存分析（示例：OS，总生存期）

- `os_censorship`：删失标志（0=删失，1=事件）
- `OS`：随访截止日期
- `os_months`：生存时间（月）
- `os_label`：离散生存标签（0–3）
- `os_fold`：交叉验证折数

> 其它生存终点如 DFS/PFS/DMFS/LRFS 在原始 CSV 中也有对应字段，定义方式与 OS 类似。

#### 影像数据

- `Image`：对应的影像文件名/路径，用于与预提取特征或原始图像对应。

### 模型输入数据要求

1. **病理特征**（`.pt` 文件）
   - 位置：`{data_high_dir}/{case_id}.pt`
   - 内容：从 WSI 提取的特征（PyTorch Tensor）

2. **放射组学特征**（CSV 文件）
   - T1 期特征：从 T1 加权 CT 提取的放射组学特征
   - T2 期特征：从 T2 加权 CT 提取的放射组学特征

3. **CT 图像**（PNG 文件）
   - 位置：`{ct_image_dir}/{patient_id}/T1_roi.png`
   - 格式：RGB 图像，在加载时会被缩放到 224×224

### 安装依赖

```bash
pip install torch torchvision
pip install pytorch-lightning
pip install pandas numpy
pip install h5py pillow
pip install setproctitle
```

### 使用方法

#### 基本训练命令

```bash
# 多任务训练（分类 + 生存分析）
python train.py \
    --stage='train' \
    --config="Survival/LANPC/PathRadMoE.yaml" \
    --gpus=0 \
    --fold=0 \
    --task='prog' \
    --seed=0 \
    --modality='both' \
    --task_mode='multi'

# 仅分类任务
python train.py \
    --stage='train' \
    --config="Survival/LANPC/PathRadMoE.yaml" \
    --gpus=0 \
    --fold=0 \
    --task='cls' \
    --seed=0 \
    --modality='both' \
    --task_mode='cls_only'

# 仅生存分析任务
python train.py \
    --stage='train' \
    --config="Survival/LANPC/PathRadMoE.yaml" \
    --gpus=0 \
    --fold=0 \
    --task='prog' \
    --seed=0 \
    --modality='both' \
    --task_mode='surv_only'
```

#### 模态选择

```bash
# 仅使用 CT 图像
python train.py --modality='ct' [其他参数]

# 仅使用病理 WSI
python train.py --modality='wsi' [其他参数]

# 使用多模态（CT + WSI）
python train.py --modality='both' [其他参数]
```

#### 外部验证集

```bash
# 使用 HuaYi 外部数据集作为验证集
python train.py --use_huayi_val [其他参数]
```

#### 测试模式

```bash
python train.py \
    --stage='test' \
    --config="Survival/LANPC/PathRadMoE.yaml" \
    --gpus=0 \
    --fold=0
```

### 关键参数说明（部分）

- `--config`：配置文件路径
- `--stage`：执行阶段（`train` / `test`）
- `--task`：任务类型（`cls`=分类，`prog`=生存）
- `--gpus`：GPU 设备 ID
- `--epochs`：训练轮数
- `--patience`：早停耐心值
- `--fold`：交叉验证折数
- `--modality`：模态选择（`ct`/`wsi`/`both`）
- `--task_mode`：任务模式（`cls_only` / `surv_only` / `multi`）

### 模型结构

```python
PathRadMoE(
    dim_in=768,              # 输入特征维度
    n_classes_cls=2,         # 分类任务类别数
    n_classes_surv=4,        # 生存分析离散时间区间数
    gate=False,              # 是否使用门控注意力
    num_experts=4,           # 专家网络个数
    use_ct_image=True,       # 是否使用 CT 图像
    ct_feature_dim=2048,     # CT 特征维度（ResNet50）
    modality='both'          # 模态模式
)
```

主要组件：

1. **病理特征提取**：基于注意力机制对 WSI 补丁特征进行池化。
2. **CT 特征提取**：使用预训练 ResNet50 提取 CT 图像特征。
3. **特征融合层**：融合多模态特征。
4. **MMoE 层**：包含多个专家网络和任务门控，实现多任务之间软参数共享。
5. **任务头**：
   - 分类头：预测疗效评估（CR/PR vs SD）。
   - 生存头：预测离散化生存时间区间。

### 性能指标

- **分类任务**：Accuracy、AUC-ROC 等。
- **生存分析任务**：C-Index（一致性指数）等。
