# PathRadMoE: Pathology-Radiology Mixture of Experts Network

PathRadMoE is a multi-task learning framework for treatment response classification and survival analysis in nasopharyngeal carcinoma. The model combines whole-slide pathology features with radiology image inputs and radiomics features.

In this repository, **radiology images are MRI T1/T2-derived inputs**. The public code uses `radiology_image` terminology consistently.

## Key Features

- Multimodal fusion of WSI pathology features and MRI-derived radiology inputs.
- Multi-task prediction for RECIST response classification and survival analysis.
- Mixture-of-experts architecture with task-specific gates.
- Fixed train/validation/test split matching the manuscript results.
- Optional external validation using the cohort from the First Affiliated Hospital of Jinan University, also known as Guangzhou Huayi Hospital or Huayi.

## Data Availability And Inputs

The model expects pre-extracted and de-identified feature files rather than raw protected clinical images.

Required inputs:

- `label_dir`: CSV file containing patient labels, follow-up information, and a fixed split column.
- `data_high_dir`: WSI patch-level feature tensors, loaded from `{data_high_dir}/{case_id}.pt`.
- `radiomics_dir`: MRI-derived radiomics feature CSV for T1. The corresponding T2 file is inferred by replacing `t1` with `t2` in the file path.
- `radiology_image_dir`: MRI-derived radiology image directory. The loader expects `{radiology_image_dir}/{patient_id}/T1_roi.png`.

The label CSV should include:

- `case_id`
- `patient_id`
- `EfficacyEval`
- `{label_name}_label`
- `{label_name}_censorship`
- `{label_name}_months`
- `split`

The default fixed split values are:

- `split=train`
- `split=val`
- `split=test`

For external validation, set `--use_external_val`. The loader then uses rows with `dataset=test1`, corresponding to the First Affiliated Hospital of Jinan University / Guangzhou Huayi Hospital / Huayi cohort.

## RECIST Mapping

The binary RECIST response endpoint is implemented as:

- Good responders: `CR`, `PR` -> `0`
- Poor responders: `SD`, `PD` -> `1`

The data loader prints the original RECIST category counts before mapping so the cohort composition can be reported directly.

## Project Structure

```text
PathRadMoE/
├── configs/
│   └── LANPC/PathRadMoE/PathRadMoE.yaml
├── datasets/
│   ├── Data.py
│   └── data_interface.py
├── models/
│   ├── PathRadMoE.py
│   ├── model_interface.py
│   └── model_utils.py
├── MyLoss/
├── MyOptimizer/
├── utils/
├── train.py
└── README.md
```

## Installation

```bash
pip install torch torchvision
pip install pytorch-lightning
pip install pandas numpy h5py pillow setproctitle
pip install scikit-learn scikit-survival colorama matplotlib
```

## Usage

### Multimodal Training

```bash
python train.py \
    --stage='train' \
    --config="configs/LANPC/PathRadMoE/PathRadMoE.yaml" \
    --gpus=0 \
    --task='prog' \
    --seed=0 \
    --modality='both' \
    --task_mode='multi'
```

### Classification Only

```bash
python train.py \
    --stage='train' \
    --config="configs/LANPC/PathRadMoE/PathRadMoE.yaml" \
    --gpus=0 \
    --task='cls' \
    --seed=0 \
    --modality='both' \
    --task_mode='cls_only'
```

### Survival Only

```bash
python train.py \
    --stage='train' \
    --config="configs/LANPC/PathRadMoE/PathRadMoE.yaml" \
    --gpus=0 \
    --task='prog' \
    --seed=0 \
    --modality='both' \
    --task_mode='surv_only'
```

### Modality Selection

```bash
# MRI-derived radiology image only
python train.py --modality='radiology' [other arguments]

# WSI pathology only
python train.py --modality='wsi' [other arguments]

# MRI-derived radiology image + WSI pathology
python train.py --modality='both' [other arguments]
```

### External Validation

```bash
python train.py --use_external_val [other arguments]
```

### Test

```bash
python train.py \
    --stage='test' \
    --config="configs/LANPC/PathRadMoE/PathRadMoE.yaml" \
    --gpus=0
```

## Main Arguments

- `--config`: Path to the YAML configuration file.
- `--stage`: `train` or `test`.
- `--task`: `cls` for classification or `prog` for prognosis/survival.
- `--gpus`: GPU device ID.
- `--epochs`: Number of training epochs for classification mode.
- `--patience`: Early stopping patience for classification mode.
- `--modality`: `radiology`, `wsi`, or `both`.
- `--task_mode`: `cls_only`, `surv_only`, or `multi`.
- `--use_external_val`: Use the First Affiliated Hospital of Jinan University / Guangzhou Huayi Hospital / Huayi cohort as validation data.

## Model Interface

```python
PathRadMoE(
    dim_in=768,
    n_classes_cls=2,
    n_classes_surv=4,
    gate=True,
    num_experts=3,
    use_radiology_image=True,
    radiology_feature_dim=2048,
    modality='both',
)
```

Main components:

- Attention pooling for WSI patch-level features.
- ResNet50 feature extraction for MRI-derived radiology image inputs.
- Fusion layer for pathology and radiology features.
- Multi-gate mixture-of-experts layer for shared and task-specific learning.
- Classification and survival prediction heads.
