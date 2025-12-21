'''
python train.py --stage='train' --config="Survival/BLCA/AMIL/AMIL.yaml" --gpus=0 --fold=0 --task='prog' --seed=0 --n_shot=1
python train.py --stage='train' --config="Cls/BRCA/AMIL/AMIL.yaml" --gpus=0 --fold=0 --task='cls' --seed=0 --n_shot=1

'''
import os
import time
import argparse
from pathlib import Path
import numpy as np
import glob
import pytorch_lightning as pl
from pytorch_lightning import Trainer
import setproctitle

from datasets import DataInterface
from models import ModelInterface
from glob import glob
from utils.utils import *




def parse_arguments():
    parser = argparse.ArgumentParser()

    # Basic configuration parameters
    parser.add_argument('--log_path',  default='./logs/', type=str, help='log_path')
    parser.add_argument('--config', default='', type=str, help='Path to configuration file')
    parser.add_argument('--task', default='prog', type=str, choices=['cls', 'prog'],
                        help='Task type: classification or progression')
    parser.add_argument('--stage', default='train', type=str, help='Stage: train or test')

    # Training control parameters
    parser.add_argument('--seed', default=0, type=int, help='Random seed for reproducibility')
    parser.add_argument('--epochs', default=1000, type=int, help='Number of training epochs')
    parser.add_argument('--patience', default=40, type=int, help='Patience for early stopping')

    # Text info
    parser.add_argument('--text_prompt_path', default='./text_prompt', type=str, help='Path to text prompt file')
    parser.add_argument('--llm_model', default='Gemini_25_flash', type=str, help='Gemini_2_flash')

    # Data-related parameters
    parser.add_argument('--fold', default=2, type=int, help='Cross-validation fold number')
    parser.add_argument('--is_few_shot', action='store_true', help='Enable few-shot learning')
    parser.add_argument('--n_shot', default=1, type=int, help='Number of samples per class (for few-shot learning)')

    # Hardware and performance parameters
    parser.add_argument('--gpus', default=[0], help='GPU indices to use')
    parser.add_argument('--grad_acc', default=4, type=int, help='Gradient accumulation steps')
    
    # Modality selection parameters
    parser.add_argument('--modality', default='both', type=str, choices=['ct', 'wsi', 'both'],
                        help='Modality to use: ct (CT image only), wsi (WSI pathology only), or both (multimodal)')
    
    # Data augmentation parameters
    parser.add_argument('--use_val_augment', action='store_true', 
                        help='Enable augmentation by adding 10-15 samples with label=1 from validation set to training set')
    
    # Task mode selection parameters
    parser.add_argument('--task_mode', default='multi', type=str, choices=['cls_only', 'surv_only', 'multi'],
                        help='Task mode: cls_only (classification only), surv_only (survival only), or multi (both tasks)')
    
    # External validation dataset parameters
    parser.add_argument('--use_huayi_val', action='store_true',
                        help='Use HuaYi external dataset (dataset=test1) as validation set')

    return parser.parse_args()

def initialize_trainer(cfg):
    return Trainer(
        num_sanity_val_steps=0,
        logger=cfg.load_loggers,
        callbacks=cfg.callbacks,
        max_epochs=cfg.General.epochs,
        devices=[int(cfg.General.gpus)],
        accelerator="gpu",
        precision=cfg.General.precision,
        accumulate_grad_batches=cfg.General.grad_acc,
        check_val_every_n_epoch=1,
    )

def load_data_interface(cfg):
    return DataInterface(
        train_batch_size=cfg.Data.train_dataloader.batch_size,
        train_num_workers=cfg.Data.train_dataloader.num_workers,
        test_batch_size=cfg.Data.test_dataloader.batch_size,
        test_num_workers=cfg.Data.test_dataloader.num_workers,
        dataset_name=cfg.Data.dataset_name,
        dataset_cfg=cfg.Data,
    )

def load_model_interface(cfg):
    model_params = {
        'model': cfg.Model,
        'loss': cfg.Loss,
        'optimizer': cfg.Optimizer,
        'data': cfg.Data,
        'log': cfg.log_path,
        'max_epochs': cfg.General.epochs  # Pass max_epochs to model
    }
    return ModelInterface(**model_params)


def main(cfg):
    # Set random seed for reproducibility
    pl.seed_everything(cfg.Data.sampling_seed)

    # Initialize logging and callbacks
    cfg.load_loggers = load_loggers(cfg)
    cfg.callbacks = load_callbacks(cfg)

    # Initialize data module and trainer
    dm = load_data_interface(cfg)
    trainer = initialize_trainer(cfg)

    test_metrics_path = os.path.join(cfg.log_path, "test_metrics.csv")
    test_survival_metrics_path = os.path.join(cfg.log_path, "result.csv")

    if os.path.exists(test_metrics_path) or os.path.exists(test_survival_metrics_path):
        print(f"Skipping training because {test_metrics_path} already exists in {cfg.log_path}.")
        return  # Exit the training block

    if cfg.General.server == 'train':
        # Training mode
        # Check if test_metrics.csv already exists
        model = load_model_interface(cfg)
        trainer.fit(model=model, datamodule=dm)
    else:
        # Testing mode - Load checkpoints and evaluate
        # Determine which model class to use based on task
        model_classes = {
            'cls': ModelInterface
        }

        model_class = model_classes[cfg.task]

        # Find all checkpoint files
        model_paths = [str(path) for path in glob(f'{cfg.log_path}/*.ckpt') if 'epoch' in str(path)]
        # Test each checkpoint
        for path in model_paths:
            print("\n" + "=" * 50)
            print(f"Testing checkpoint: {os.path.basename(path)}")
            print("=" * 50)

            # Check if test_metrics.csv exists in the log_path
            if os.path.exists(test_metrics_path):
                print(f"Skipping testing for {os.path.basename(path)} because {test_metrics_path} already exists.")
                continue  # Skip to the next checkpoint

            # Load model from checkpoint and test
            new_model = model_class.load_from_checkpoint(checkpoint_path=path, cfg=cfg, map_location='cpu')
            trainer.test(model=new_model, datamodule=dm)


if __name__ == '__main__':
    args = parse_arguments()
    # --config="Cls/BRACS-3/CoOpMIL/FOCUS.yaml"
    dataset_name = args.config.split('/')[1]
    model_name = args.config.split('/')[2]
    print(f"Dataset name: {dataset_name}")

    cfg = read_yaml(args.config)

    # Set basic configuration parameters
    cfg.task = args.task
    cfg.config = args.config
    cfg.General.server = args.stage
    cfg.General.log_path = args.log_path

    # Set training parameters
    cfg.General.seed = args.seed
    if args.task == 'cls':
        cfg.General.grad_acc = args.grad_acc
        cfg.General.epochs = args.epochs
        cfg.General.patience = args.patience
    else:
        cfg.General.grad_acc = 2
        cfg.General.epochs = 40
        cfg.General.patience = 40
    cfg.General.gpus = args.gpus

    # Set data parameters
    cfg.Data.fold = args.fold
    cfg.Data.sampling_seed = args.seed
    cfg.Data.is_few_shot = args.is_few_shot
    cfg.Data.n_shot = args.n_shot
    # cfg.Model.dim_in = 768
    
    # Set modality parameters
    cfg.Model.modality = args.modality
    cfg.Data.use_val_augment = args.use_val_augment
    cfg.Data.use_huayi_val = args.use_huayi_val
    cfg.Model.task_mode = args.task_mode
    print(f"Modality mode: {args.modality}")
    print(f"Task mode: {args.task_mode}")
    print(f"Validation augmentation: {args.use_val_augment}")
    print(f"Use HuaYi validation: {args.use_huayi_val}")

    start_ts = time.time()
    main(cfg)
    end_ts = time.time()

    elapsed_seconds = end_ts - start_ts

    minutes = int(elapsed_seconds // 60)
    seconds = elapsed_seconds % 60

    print(f"main 函数执行完毕，总耗时: {minutes} 分 {seconds:.2f} 秒")