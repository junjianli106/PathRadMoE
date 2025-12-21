Here is the English translation of the README.

---

# PathRadMoE: Pathology-Radiology Mixture of Experts Network

## Project Introduction

**PathRadMoE** is a multi-task learning framework based on the Mixture of Experts (MoE) architecture, designed for efficacy evaluation and survival analysis of patients with Nasopharyngeal Carcinoma (NPC). The model fuses information from two modalities—pathological images (Whole Slide Images, WSI) and radiological images (CT scans)—and utilizes the MMoE (Multi-gate Mixture-of-Experts) architecture to simultaneously perform classification and survival analysis tasks.

## Key Features

* **Multimodal Fusion**: Supports the joint analysis of pathological images (WSI) and CT imaging.
* **Multi-task Learning**: Simultaneously performs efficacy evaluation (classification) and survival time prediction.
* **Mixture of Experts Architecture**: Adopts the MMoE framework to assign specialized expert networks for different tasks.
* **Flexible Modality Selection**: Supports single-modality (CT-only or WSI-only) and multi-modality training.
* **Cross-Validation**: Supports K-fold cross-validation.
* **External Validation**: Supports validation using the external "HuaYi" dataset.

## Project Structure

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
│   └── [8 loss function files]
├── MyOptimizer/              # Optimizers
│   └── [14 optimizer files]
├── utils/                    # Utility functions
│   └── [2 utility files]
├── scripts/                  # Training scripts
│   └── [12 shell scripts]
├── configs/                 # Configuration files
│   └── LANPC/               # NPC configuration
├── survival_data_with_labels.csv  # Data labels file
├── train.py                  # Main training script
└── README.md                 # This file

```

## Data Format

### Dataset Overview

The dataset contains samples from Nasopharyngeal Carcinoma patients. Each sample includes the following information:

#### Basic Information

* `case_id`: Case ID
* `patient_id`: Patient ID

#### Efficacy Evaluation (Classification Task)

* `EfficacyEval`: Label for efficacy evaluation
* `CR` (Complete Response)
* `PR` (Partial Response)
* `SD` (Stable Disease)
* **Model Mapping**: `CR/PR = 0`, `SD = 1`



#### Survival Analysis (Multiple Survival Endpoints)

**1. OS (Overall Survival)**

* `os_censorship`: Censoring flag
* `OS`: Cutoff date
* `os_months`: Survival time (in months)
* `os_label`: Discrete label (0-3)
* `os_fold`: Cross-validation fold index

#### Imaging Data

* `Image`: Image filename/path

### Data Input Requirements

The model requires the following data inputs:

1. **Pathological Features** (`.pt` files): Feature vectors extracted from WSIs.
* Location: `{data_high_dir}/{case_id}.pt`
* Format: PyTorch Tensor


2. **Radiomics Features** (CSV file):
* T1 phase features: Radiomics features extracted from T1-weighted CT.
* T2 phase features: Radiomics features extracted from T2-weighted CT.


3. **CT Images** (PNG files):
* Location: `{ct_image_dir}/{patient_id}/T1_roi.png`
* Format: RGB image, will be resized to 224×224.



## Installation

```bash
pip install torch torchvision
pip install pytorch-lightning
pip install pandas numpy
pip install h5py pillow
pip install setproctitle

```

## Usage

### Basic Training Commands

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

### Modality Selection

```bash
# Use CT images only
python train.py --modality='ct' [other arguments]

# Use Pathological images (WSI) only
python train.py --modality='wsi' [other arguments]

# Use Multi-modal (CT + WSI)
python train.py --modality='both' [other arguments]

```

### External Validation

```bash
# Use the external HuaYi dataset as the validation set
python train.py --use_huayi_val [other arguments]

```

### Test Mode

```bash
python train.py \
    --stage='test' \
    --config="Survival/LANPC/PathRadMoE.yaml" \
    --gpus=0 \
    --fold=0

```

## Key Arguments

### Basic Configuration

* `--config`: Path to the configuration file.
* `--stage`: Execution stage (`train`/`test`).
* `--task`: Task type (`cls` for classification / `prog` for prognosis/survival).
* `--gpus`: GPU device ID.

### Training Control

* `--seed`: Random seed (Default: 0).
* `--epochs`: Number of training epochs (Default: 1000).
* `--patience`: Patience for early stopping (Default: 40).
* `--grad_acc`: Gradient accumulation steps (Default: 4).

### Data Related

* `--fold`: Cross-validation fold index (0-4).
* `--is_few_shot`: Enable few-shot learning.
* `--n_shot`: Number of samples per class (for few-shot learning).

### Modality & Task

* `--modality`: Modality selection (`ct`/`wsi`/`both`).
* `--task_mode`: Task mode (`cls_only`/`surv_only`/`multi`).

### Validation Set Selection

* `--use_huayi_val`: Use the external HuaYi dataset as the validation set.

## Model Architecture

### PathRadMoE Model Definition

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

### Key Components

1. **Pathological Feature Extraction**: Attention mechanism pooling for WSI features.
2. **CT Feature Extraction**: ResNet50 pre-trained model.
3. **Feature Fusion Layer**: Fuses multi-modal features.
4. **MMoE Layer**: 4 expert networks with 2 task gates.
5. **Task Heads**:
* Classification Head: Predicts efficacy evaluation (CR/PR vs SD).
* Survival Head: Predicts discretized survival time intervals.



## Performance Metrics

### Classification Task

* Accuracy
* AUC-ROC

### Survival Analysis Task

* C-Index (Concordance Index)