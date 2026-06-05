import os
import sys
import numpy as np
import inspect
import importlib
import random
import pandas as pd

#---->
from MyOptimizer import create_optimizer
from MyLoss import create_loss
from utils.utils import NLLSurvLoss, CrossEntropySurvLoss, cox_log_rank, _predictions_to_pycox, CoxSurvLoss
from sksurv.metrics import concordance_index_censored
# from pycox.evaluation import EvalSurv
from sklearn.utils import resample


#---->
import torch
import torch.nn as nn
import torch.nn.functional as F

#---->
import pytorch_lightning as pl



import os
import sys
import numpy as np
import inspect
import importlib
import random
import pandas as pd

#---->

from sksurv.metrics import concordance_index_censored
# from pycox.evaluation import EvalSurv
from sklearn.utils import resample


#---->
import torch
import torch.nn as nn
import torch.nn.functional as F

#---->
import pytorch_lightning as pl

from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, roc_curve, auc as calc_auc, balanced_accuracy_score, accuracy_score
from sklearn.preprocessing import label_binarize
from colorama import Fore, Style, init
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend


def loss_reg_l1(coef=0.00001):
    print('[setup] L1 loss with coef={}'.format(coef))
    coef = .0 if coef is None else coef
    def func(model_params):
        if coef <= 1e-8:
            return 0.0
        else:
            return coef * sum([torch.abs(W).sum() for W in model_params])
    return func

# Initialize colorama for colored terminal output
init(autoreset=True)

def plot_roc_curve(y_true, y_probs, n_classes, save_path, dataset_name='Train'):
    """
    Plot and save ROC curve for binary or multi-class classification
    
    Args:
        y_true: True labels (numpy array)
        y_probs: Predicted probabilities (numpy array, shape: [n_samples, n_classes])
        n_classes: Number of classes
        save_path: Path to save the figure
        dataset_name: Name of the dataset (Train/Val/Test)
    """
    plt.figure(figsize=(10, 8))
    
    if n_classes == 2:
        # Binary classification
        fpr, tpr, _ = roc_curve(y_true, y_probs[:, 1])
        roc_auc = calc_auc(fpr, tpr)
        
        plt.plot(fpr, tpr, color='darkorange', lw=2,
                label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        
    else:
        # Multi-class classification
        # Binarize the labels
        y_true_bin = label_binarize(y_true, classes=range(n_classes))
        
        # Handle case where label_binarize returns n_classes-1 columns for binary case
        # This happens when n_classes=2, sklearn returns only 1 column
        if y_true_bin.shape[1] != n_classes:
            # Expand to full n_classes columns
            temp = np.zeros((y_true_bin.shape[0], n_classes))
            temp[:, 1] = y_true_bin[:, 0]
            temp[:, 0] = 1 - y_true_bin[:, 0]
            y_true_bin = temp
        
        # Ensure y_probs has the correct shape
        if y_probs.shape[1] != n_classes:
            raise ValueError(f"y_probs has {y_probs.shape[1]} classes but expected {n_classes}")
        
        # Compute ROC curve and AUC for each class
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        
        for i in range(n_classes):
            if np.sum(y_true_bin[:, i]) > 0:  # Only compute if class exists
                fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_probs[:, i])
                roc_auc[i] = calc_auc(fpr[i], tpr[i])
        
        # Plot ROC curve for each class
        colors = plt.cm.Set1(np.linspace(0, 1, n_classes))
        for i, color in zip(range(n_classes), colors):
            if i in roc_auc:
                plt.plot(fpr[i], tpr[i], color=color, lw=2,
                        label=f'Class {i} (AUC = {roc_auc[i]:.4f})')
        
        # Compute micro-average ROC curve and AUC (only if we have valid data)
        if len(roc_auc) > 0:
            fpr_micro, tpr_micro, _ = roc_curve(y_true_bin.ravel(), y_probs.ravel())
            roc_auc_micro = calc_auc(fpr_micro, tpr_micro)
            plt.plot(fpr_micro, tpr_micro, color='deeppink', linestyle=':', linewidth=3,
                    label=f'Micro-average (AUC = {roc_auc_micro:.4f})')
        
        # Compute macro-average ROC curve and AUC
        if len(roc_auc) > 0:
            all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes) if i in fpr]))
            mean_tpr = np.zeros_like(all_fpr)
            for i in range(n_classes):
                if i in fpr:
                    mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
            mean_tpr /= len(roc_auc)  # Divide by number of valid classes
            roc_auc_macro = calc_auc(all_fpr, mean_tpr)
            plt.plot(all_fpr, mean_tpr, color='navy', linestyle='--', linewidth=3,
                    label=f'Macro-average (AUC = {roc_auc_macro:.4f})')
        
        plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', alpha=0.5)
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=14)
    plt.ylabel('True Positive Rate', fontsize=14)
    plt.title(f'ROC Curve - {dataset_name} Set', fontsize=16, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    # Save figure
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"{Fore.GREEN}ROC curve saved to: {Fore.BLUE}{save_path}{Style.RESET_ALL}")

class ModelInterface(pl.LightningModule):

    # ---->init
    def __init__(self, model, loss, optimizer, **kargs):
        super(ModelInterface, self).__init__()
        self.save_hyperparameters()
        self.load_model()

        # Classification loss with class weights for imbalanced data
        # Calculate class weights based on inverse frequency
        # For now using default (no weights), but can be enabled
        self.use_class_weights = model.get('use_class_weights', True)
        
        # Initialize loss_cls with a default value to avoid NoneType error
        # If use_class_weights is True, it can be updated later via setup_class_weights()
        self.loss_cls = nn.CrossEntropyLoss()
        self.class_weights = None  # Will be set dynamically if weights are used
        
        self.loss_surv = NLLSurvLoss(loss.alpha_surv)

        self.n_classes = model.n_classes
        self.log_path = kargs['log']
        
        # Task mode: 'cls_only', 'surv_only', or 'multi'
        self.task_mode = model.get('task_mode', 'multi')
        
        # Get max epochs from trainer (will be set by trainer)
        self.max_epochs = kargs.get('max_epochs', 200)  # Default to 200 if not provided

        self.training_step_outputs = []
        self.val_step_outputs = []
        self.test_step_outputs = []
        
        # Track best validation metrics
        self.best_val_acc = 0.0
        self.best_val_f1 = 0.0
        self.best_val_c_index = 0.0
        self.best_val_acc_epoch = 0
        self.best_val_f1_epoch = 0
        self.best_val_c_index_epoch = 0

        # Print initialization information
        print(Fore.CYAN + "═" * 80)
        print(f"{Fore.GREEN}Multi-Task Model initialized: {Fore.YELLOW}ModelInterfaceMultiTask{Style.RESET_ALL}")
        print(f"  Task mode:           {Fore.MAGENTA}{self.task_mode.upper()}{Style.RESET_ALL}")
        print(f"  Log path:            {Fore.BLUE}{self.log_path}{Style.RESET_ALL}")
        if self.task_mode == 'cls_only':
            print(f"  {Fore.YELLOW}⚠ Classification task ONLY - Survival metrics disabled{Style.RESET_ALL}")
        elif self.task_mode == 'surv_only':
            print(f"  {Fore.YELLOW}⚠ Survival task ONLY - Classification metrics disabled{Style.RESET_ALL}")
        else:
            print(f"  {Fore.GREEN}✓ Multi-task mode - Both tasks enabled{Style.RESET_ALL}")
        print(Fore.CYAN + "═" * 80)

    def training_step(self, batch, batch_idx):
        # ---> IMPORTANT: Updated batch format to include radiology_image
        case_id, data, t1_features, t2_features, radiology_image, cls_label, surv_label, event_time, c = batch

        # ---> Forward pass
        # Your model's forward method must return a dictionary with both cls and surv outputs
        results_dict = self.model(data=[data, t1_features, t2_features, radiology_image])

        # ---> Unpack results
        # Classification outputs
        logits = results_dict['logits']
        Y_prob_cls = results_dict['Y_prob_cls']
        Y_hat_cls = results_dict['Y_hat_cls']
        # Survival outputs
        hazards = results_dict['hazards']
        S = results_dict['S']

        # ---> Calculate losses based on task mode
        total_loss = 0.0
        
        if self.task_mode in ['cls_only', 'multi']:
            loss_c = self.loss_cls(logits, cls_label)
            total_loss += loss_c
            self.log('train_loss_cls', loss_c, on_step=False, on_epoch=True, logger=True)
        
        if self.task_mode in ['surv_only', 'multi']:
            loss_s = self.loss_surv(hazards=hazards, S=S, Y=surv_label.long(), c=c)
            total_loss += loss_s
            self.log('train_loss_surv', loss_s, on_step=False, on_epoch=True, logger=True)

        # ---> Log total loss
        self.log('train_loss_total', total_loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)

        # ---> Store outputs for on_train_epoch_end
        self.training_step_outputs.append({
            'case_id': case_id.cpu() if isinstance(case_id, torch.Tensor) else case_id,  # Convert to CPU
            'logits': logits, 'Y_prob_cls': Y_prob_cls, 'Y_hat_cls': Y_hat_cls, 'cls_label': cls_label,
            # For CLS metrics
            'S': S, 'c': c, 'event_time': event_time,  # For SURV metrics
        })

        return total_loss

    def on_train_epoch_end(self):
        """Calculate and display training metrics including Classification and Survival metrics"""
        current_epoch = self.current_epoch + 1
        outputs = self.training_step_outputs

        # Beautified output header
        print(Fore.CYAN + "═" * 80)
        print(Fore.GREEN + f"【TRAINING RESULTS】- Epoch: {Fore.YELLOW}{current_epoch}{Style.RESET_ALL}")
        
        # ---> Classification Metrics (only if enabled)
        if self.task_mode in ['cls_only', 'multi']:
            all_pred_cls = torch.cat([x['Y_hat_cls'] for x in outputs]).cpu().detach().numpy()
            all_labels_cls = torch.cat([x['cls_label'] for x in outputs]).cpu().detach().numpy()
            all_probs_cls = torch.cat([x['Y_prob_cls'] for x in outputs]).cpu().detach().numpy()
            
            # Flatten predictions if needed (handle shape mismatch)
            if all_pred_cls.ndim > 1:
                all_pred_cls = all_pred_cls.flatten()
            
            train_acc = accuracy_score(all_labels_cls, all_pred_cls)
            train_balanced_acc = balanced_accuracy_score(all_labels_cls, all_pred_cls)
            train_f1 = f1_score(all_labels_cls, all_pred_cls, average='macro', zero_division=0)
            
            # Calculate per-class accuracy
            per_class_stats = {}
            for class_id in range(self.n_classes):
                class_mask = (all_labels_cls == class_id)  # 真实标签为class_id的样本
                if class_mask.sum() > 0:
                    # 在真实标签为class_id的样本中，预测也为class_id的数量
                    correct = ((all_pred_cls == class_id) & class_mask).sum()
                    # 真实标签为class_id的样本总数
                    total = class_mask.sum()
                    per_class_stats[class_id] = {'correct': int(correct), 'total': int(total)}

            # Calculate AUC (handle multi-class)
            if self.n_classes == 2:
                test_auc = roc_auc_score(all_labels_cls, all_probs_cls[:, 1])
            else:
                binary_labels = label_binarize(all_labels_cls, classes=range(self.n_classes))
                aucs = []
                for i in range(self.n_classes):
                    if np.sum(binary_labels[:, i]) > 0:
                        aucs.append(roc_auc_score(binary_labels[:, i], all_probs_cls[:, i]))
                test_auc = np.nanmean(aucs) if aucs else float('nan')

            print(Fore.WHITE + "--- Classification ---")
            print(f"  Accuracy:            {Fore.YELLOW}{train_acc:.4f}{Style.RESET_ALL}")
            print(f"  Balanced Accuracy:   {Fore.YELLOW}{train_balanced_acc:.4f}{Style.RESET_ALL}")
            print(f"   AUC:   {Fore.YELLOW}{test_auc:.4f}{Style.RESET_ALL}")
            print(f"  F1 Score:            {Fore.YELLOW}{train_f1:.4f}{Style.RESET_ALL}")
            
            # Display per-class accuracy
            print(f"  Per-class Performance:")
            for class_id in sorted(per_class_stats.keys()):
                stats = per_class_stats[class_id]
                acc_rate = stats['correct'] / stats['total'] if stats['total'] > 0 else 0.0
                print(f"    Class {class_id}: {Fore.CYAN}{stats['correct']:4d}/{stats['total']:4d}{Style.RESET_ALL} " +
                      f"({acc_rate:.2%})")
            
            # Save ROC curve for the last epoch (Classification task only)
            if (current_epoch == self.max_epochs or self.trainer.should_stop) and self.task_mode in ['cls_only', 'multi']:
                os.makedirs(self.log_path, exist_ok=True)
                roc_save_path = os.path.join(self.log_path, f'train_roc_curve_epoch{current_epoch}.png')
                plot_roc_curve(all_labels_cls, all_probs_cls, self.n_classes, roc_save_path, 'Training')


        # ---> Survival Metrics (only if enabled)
        if self.task_mode in ['surv_only', 'multi']:
            all_S = torch.cat([x['S'] for x in outputs]).cpu().detach()
            all_censorships = torch.cat([x['c'] for x in outputs]).cpu().numpy()
            all_event_times = torch.cat([x['event_time'] for x in outputs]).cpu().numpy()
            all_risk_scores = -torch.sum(all_S, dim=1).numpy()
            
            # Collect case_id - handle different formats
            all_case_ids = []
            for x in outputs:
                case_id = x['case_id']
                if isinstance(case_id, torch.Tensor):
                    # If it's a tensor, convert to list
                    all_case_ids.extend(case_id.cpu().tolist())
                elif isinstance(case_id, (list, tuple)):
                    # If it's already a list/tuple, extend directly
                    all_case_ids.extend(case_id)
                else:
                    # If it's a single value, append
                    all_case_ids.append(case_id)
            
            train_c_index = concordance_index_censored(
                (1 - all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08
            )[0]

            print(Fore.WHITE + "--- Survival Analysis ---")
            print(f"  C-Index:             {Fore.YELLOW}{train_c_index:.4f}{Style.RESET_ALL}")
            
            # Save training survival data for this epoch
            os.makedirs(self.log_path, exist_ok=True)
            train_survival_df = pd.DataFrame({
                'case_id': all_case_ids,
                'risk_score': all_risk_scores,
                'censorship': all_censorships,
                'event_time': all_event_times
            })
            train_survival_csv_path = os.path.join(self.log_path, f'train_survival_data_epoch{current_epoch}.csv')
            train_survival_df.to_csv(train_survival_csv_path, index=False)
            print(f"  {Fore.GREEN}✓ Saved: {Fore.BLUE}train_survival_data_epoch{current_epoch}.csv{Style.RESET_ALL}")
        
        print(Fore.CYAN + "═" * 80)

        self.training_step_outputs = []  # Clear memory

    def validation_step(self, batch, batch_idx):
        # ---> Unpack batch for both tasks (including radiology_image)
        case_id, data, t1_features, t2_features, radiology_image, cls_label, surv_label, event_time, c = batch

        # ---> Forward pass
        results_dict = self.model(data=[data, t1_features, t2_features, radiology_image])

        # ---> Unpack results
        logits, Y_prob_cls, Y_hat_cls = results_dict['logits'], results_dict['Y_prob_cls'], results_dict['Y_hat_cls']
        hazards, S = results_dict['hazards'], results_dict['S']

        # ---> Calculate and log loss based on task mode
        total_loss = 0.0
        
        if self.task_mode in ['cls_only', 'multi']:
            loss_c = self.loss_cls(logits, cls_label)
            total_loss += loss_c
        
        if self.task_mode in ['surv_only', 'multi']:
            loss_s = self.loss_surv(hazards=hazards, S=S, Y=surv_label.long(), c=c)
            total_loss += loss_s
        
        self.log('val_loss', total_loss, prog_bar=True, on_epoch=True)

        # ---> Calculate risk score for survival
        risk = -torch.sum(S, dim=1)

        # ---> Store all necessary outputs for metric calculation
        self.val_step_outputs.append({
            'case_id': case_id.cpu() if isinstance(case_id, torch.Tensor) else case_id,  # Convert to CPU
            'Y_prob_cls': Y_prob_cls, 'Y_hat_cls': Y_hat_cls, 'cls_label': cls_label,  # CLS
            'risk': risk, 'censorship': c, 'event_time': event_time,  # SURV
        })

    def on_validation_epoch_end(self):
        """Calculate validation metrics and track best results"""
        current_epoch = self.current_epoch + 1
        outputs = self.val_step_outputs

        # ---> Aggregate all outputs
        # CLS outputs
        all_probs_cls = torch.cat([x['Y_prob_cls'] for x in outputs]).cpu().numpy()
        all_pred_cls = torch.cat([x['Y_hat_cls'] for x in outputs]).cpu().numpy()
        all_labels_cls = torch.cat([x['cls_label'] for x in outputs]).cpu().numpy()
        
        # Flatten predictions if needed (handle shape mismatch)
        if all_pred_cls.ndim > 1:
            all_pred_cls = all_pred_cls.flatten()

        # SURV outputs
        all_risk_scores = torch.cat([x['risk'] for x in outputs]).cpu().numpy()
        all_censorships = torch.cat([x['censorship'] for x in outputs]).cpu().numpy()
        all_event_times = torch.cat([x['event_time'] for x in outputs]).cpu().numpy()

        # Beautified output header
        print(Fore.CYAN + "═" * 80)
        print(Fore.MAGENTA + f"【VALIDATION RESULTS】- Epoch: {Fore.YELLOW}{current_epoch}{Style.RESET_ALL}")

        # ---> Calculate CLASSIFICATION metrics (only if enabled)
        if self.task_mode in ['cls_only', 'multi']:
            val_acc = accuracy_score(all_labels_cls, all_pred_cls)
            val_balanced_acc = balanced_accuracy_score(all_labels_cls, all_pred_cls)
            val_f1 = f1_score(all_labels_cls, all_pred_cls, average='macro', zero_division=0)
            
            # Calculate per-class accuracy for validation
            val_per_class_stats = {}
            for class_id in range(self.n_classes):
                class_mask = (all_labels_cls == class_id)
                if class_mask.sum() > 0:
                    correct = ((all_pred_cls == class_id) & class_mask).sum()
                    total = class_mask.sum()
                    val_per_class_stats[class_id] = {'correct': int(correct), 'total': int(total)}
            
            # Calculate AUC (handle multi-class)
            if self.n_classes == 2:
                val_auc = roc_auc_score(all_labels_cls, all_probs_cls[:, 1])
            else:
                binary_labels = label_binarize(all_labels_cls, classes=range(self.n_classes))
                aucs = []
                for i in range(self.n_classes):
                    if np.sum(binary_labels[:, i]) > 0:
                        aucs.append(roc_auc_score(binary_labels[:, i], all_probs_cls[:, i]))
                val_auc = np.nanmean(aucs) if aucs else float('nan')

            # Track best classification performance
            is_best_cls = False
            if val_f1 > self.best_val_f1:
                self.best_val_f1 = val_f1
                self.best_val_f1_epoch = current_epoch
                is_best_cls = True
            
            # Also track best accuracy
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_val_acc_epoch = current_epoch

            # Log classification metrics
            self.log('val_acc', val_acc, prog_bar=True, on_epoch=True, logger=True)
            self.log('val_balanced_acc', val_balanced_acc, prog_bar=True, on_epoch=True, logger=True)
            self.log('val_f1', val_f1, prog_bar=True, on_epoch=True, logger=True)
            self.log('val_auc', val_auc, prog_bar=True, on_epoch=True, logger=True)

            # Display classification results
            print(Fore.WHITE + "--- Classification ---")
            
            # Highlight if this is the best classification result
            acc_color = Fore.GREEN + Style.BRIGHT if is_best_cls and val_acc == self.best_val_acc else Fore.GREEN
            f1_color = Fore.GREEN + Style.BRIGHT if is_best_cls else Fore.YELLOW
            
            print(f"  Accuracy:            {acc_color}{val_acc:.4f}{Style.RESET_ALL}" + 
                  (f" {Fore.RED}★ BEST!{Style.RESET_ALL}" if val_acc == self.best_val_acc and is_best_cls else ""))
            print(f"  Balanced Accuracy:   {Fore.GREEN}{val_balanced_acc:.4f}{Style.RESET_ALL}")
            print(f"  F1 Score:            {f1_color}{val_f1:.4f}{Style.RESET_ALL}" + 
                  (f" {Fore.RED}★ BEST CLS!{Style.RESET_ALL}" if is_best_cls else ""))
            print(f"  AUC:                 {Fore.YELLOW}{val_auc:.4f}{Style.RESET_ALL}")
            
            # Display per-class accuracy
            print(f"  Per-class Performance:")
            for class_id in sorted(val_per_class_stats.keys()):
                stats = val_per_class_stats[class_id]
                acc_rate = stats['correct'] / stats['total'] if stats['total'] > 0 else 0.0
                print(f"    Class {class_id}: {Fore.CYAN}{stats['correct']:4d}/{stats['total']:4d}{Style.RESET_ALL} " +
                      f"({acc_rate:.2%})")
            
            # Save ROC curve for the last epoch (Classification task only)
            if (current_epoch == self.max_epochs or self.trainer.should_stop) and self.task_mode in ['cls_only', 'multi']:
                os.makedirs(self.log_path, exist_ok=True)
                roc_save_path = os.path.join(self.log_path, f'val_roc_curve_epoch{current_epoch}.png')
                plot_roc_curve(all_labels_cls, all_probs_cls, self.n_classes, roc_save_path, 'Validation')

        # ---> Calculate SURVIVAL metrics (only if enabled)
        if self.task_mode in ['surv_only', 'multi']:
            val_c_index = concordance_index_censored(
                (1 - all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08
            )[0]

            # Track best survival performance
            is_best_surv = False
            if val_c_index > self.best_val_c_index:
                self.best_val_c_index = val_c_index
                self.best_val_c_index_epoch = current_epoch
                is_best_surv = True

            # Log survival metrics
            self.log('val_c_index', val_c_index, prog_bar=True, on_epoch=True, logger=True)

            # Display survival results
            print(Fore.WHITE + "--- Survival Analysis ---")
            c_index_color = Fore.GREEN + Style.BRIGHT if is_best_surv else Fore.GREEN
            print(f"  C-Index:             {c_index_color}{val_c_index:.4f}{Style.RESET_ALL}" + 
                  (f" {Fore.RED}★ BEST SURV!{Style.RESET_ALL}" if is_best_surv else ""))
            
            # Collect case_id from outputs - handle different formats
            all_case_ids = []
            for x in outputs:
                case_id = x['case_id']
                if isinstance(case_id, torch.Tensor):
                    # If it's a tensor, convert to list
                    all_case_ids.extend(case_id.cpu().tolist())
                elif isinstance(case_id, (list, tuple)):
                    # If it's already a list/tuple, extend directly
                    all_case_ids.extend(case_id)
                else:
                    # If it's a single value, append
                    all_case_ids.append(case_id)
            
            # Save validation survival data for this epoch
            os.makedirs(self.log_path, exist_ok=True)
            val_survival_df = pd.DataFrame({
                'case_id': all_case_ids,
                'risk_score': all_risk_scores,
                'censorship': all_censorships,
                'event_time': all_event_times
            })
            val_survival_csv_path = os.path.join(self.log_path, f'val_survival_data_epoch{current_epoch}.csv')
            val_survival_df.to_csv(val_survival_csv_path, index=False)
            print(f"  {Fore.GREEN}✓ Saved: {Fore.BLUE}val_survival_data_epoch{current_epoch}.csv{Style.RESET_ALL}")
        
        # Display historical best results
        print(Fore.WHITE + "--- Best Results So Far ---")
        if self.task_mode in ['cls_only', 'multi']:
            print(f"  Best Accuracy:       {Fore.CYAN}{self.best_val_acc:.4f}{Style.RESET_ALL} (Epoch {self.best_val_acc_epoch})")
            print(f"  Best F1 Score:       {Fore.CYAN}{self.best_val_f1:.4f}{Style.RESET_ALL} (Epoch {self.best_val_f1_epoch})")
        if self.task_mode in ['surv_only', 'multi']:
            print(f"  Best C-Index:        {Fore.CYAN}{self.best_val_c_index:.4f}{Style.RESET_ALL} (Epoch {self.best_val_c_index_epoch})")
        print(Fore.CYAN + "═" * 80)

        self.val_step_outputs = []  # Clear memory

    def test_step(self, batch, batch_idx):
        # This is very similar to validation_step, just storing outputs for the final test report.
        case_id, data, t1_features, t2_features, radiology_image, cls_label, surv_label, event_time, c = batch
        results_dict = self.model(data=[data, t1_features, t2_features, radiology_image])

        risk = -torch.sum(results_dict['S'], dim=1)

        self.test_step_outputs.append({
            'case_id': case_id.cpu() if isinstance(case_id, torch.Tensor) else case_id,  # Convert to CPU
            'logits': results_dict['logits'], 'Y_prob_cls': results_dict['Y_prob_cls'],
            'Y_hat_cls': results_dict['Y_hat_cls'], 'cls_label': cls_label,
            'risk': risk, 'censorship': c, 'event_time': event_time,
        })

    def on_test_epoch_end(self):
        # This method combines the final reporting and saving from both original classes.
        outputs = self.test_step_outputs

        # ---> Aggregate all outputs
        all_logits = torch.cat([x['logits'] for x in outputs]).cpu().numpy()
        all_probs_cls = torch.cat([x['Y_prob_cls'] for x in outputs]).cpu().numpy()
        all_pred_cls = torch.cat([x['Y_hat_cls'] for x in outputs]).cpu().numpy()
        all_labels_cls = torch.cat([x['cls_label'] for x in outputs]).cpu().numpy()

        all_risk_scores = torch.cat([x['risk'] for x in outputs]).cpu().numpy()
        all_censorships = torch.cat([x['censorship'] for x in outputs]).cpu().numpy()
        all_event_times = torch.cat([x['event_time'] for x in outputs]).cpu().numpy()
        
        # Collect case_id - handle different formats
        all_case_ids = []
        for x in outputs:
            case_id = x['case_id']
            if isinstance(case_id, torch.Tensor):
                # If it's a tensor, convert to list
                all_case_ids.extend(case_id.cpu().tolist())
            elif isinstance(case_id, (list, tuple)):
                # If it's already a list/tuple, extend directly
                all_case_ids.extend(case_id)
            else:
                # If it's a single value, append
                all_case_ids.append(case_id)

        # ---> Perform CLASSIFICATION final evaluation
        test_acc = accuracy_score(all_labels_cls, all_pred_cls)
        test_balanced_acc = balanced_accuracy_score(all_labels_cls, all_pred_cls)
        test_f1 = f1_score(all_labels_cls, all_pred_cls, average='macro', zero_division=0)
        # Calculate AUC... (same logic as validation)
        if self.n_classes == 2:
            test_auc = roc_auc_score(all_labels_cls, all_probs_cls[:, 1])
        else:
            binary_labels = label_binarize(all_labels_cls, classes=range(self.n_classes))
            aucs = [roc_auc_score(binary_labels[:, i], all_probs_cls[:, i]) for i in range(self.n_classes) if
                    np.sum(binary_labels[:, i]) > 0]
            test_auc = np.nanmean(aucs) if aucs else float('nan')

        # ---> Perform SURVIVAL final evaluation
        c_index = concordance_index_censored((1 - all_censorships).astype(bool), all_event_times, all_risk_scores,
                                             tied_tol=1e-08)[0]

        # ---> Print final results
        print(Fore.CYAN + "═" * 80)
        print(Fore.RED + "【FINAL TEST RESULTS】" + Style.RESET_ALL)
        print(Fore.WHITE + "--- Classification ---")
        print(f"  Accuracy:          {Fore.GREEN}{test_acc:.4f}{Style.RESET_ALL}")
        print(f"  Balanced Accuracy: {Fore.GREEN}{test_balanced_acc:.4f}{Style.RESET_ALL}")
        print(f"  F1 Score:          {Fore.YELLOW}{test_f1:.4f}{Style.RESET_ALL}")
        print(f"  AUC:               {Fore.YELLOW}{test_auc:.4f}{Style.RESET_ALL}")
        print(Fore.WHITE + "--- Survival Analysis ---")
        print(f"  C-Index:           {Fore.GREEN}{c_index:.4f}{Style.RESET_ALL}")
        print(Fore.CYAN + "═" * 80)

        # ---> Save results to files
        os.makedirs(self.log_path, exist_ok=True)
        # CLS Results
        cls_metrics = {'acc': [test_acc], 'balanced_acc': [test_balanced_acc], 'f1': [test_f1], 'auc': [test_auc]}
        pd.DataFrame(cls_metrics).to_csv(os.path.join(self.log_path, 'test_cls_metrics.csv'), index=False)
        pd.DataFrame(all_probs_cls).to_csv(os.path.join(self.log_path, 'test_cls_probs.csv'), index=False)
        pd.DataFrame(all_labels_cls).to_csv(os.path.join(self.log_path, 'test_cls_labels.csv'), index=False)

        # SURV Results
        surv_metrics = {'c_index': [c_index]}
        pd.DataFrame(surv_metrics).to_csv(os.path.join(self.log_path, 'test_surv_metrics.csv'), index=False)
        survival_df = pd.DataFrame({
            'case_id': all_case_ids,
            'risk_score': all_risk_scores, 
            'censorship': all_censorships, 
            'event_time': all_event_times
        })
        survival_df.to_csv(os.path.join(self.log_path, 'test_survival_data.csv'), index=False)

        print(f"{Fore.GREEN}All test results saved successfully to: {Fore.BLUE}{self.log_path}{Style.RESET_ALL}")

        self.test_step_outputs = []  # Clear memory

    def setup_class_weights(self, train_loader):
        """
        Calculate class weights from training data to handle class imbalance.
        This should be called before training starts.
        """
        if not self.use_class_weights:
            self.loss_cls = nn.CrossEntropyLoss()
            print(f"{Fore.YELLOW}[Class Weights] Disabled - using standard CrossEntropyLoss{Style.RESET_ALL}")
            return
        
        # Collect all labels from training data
        all_labels = []
        for batch in train_loader:
            _, _, _, _, _, cls_label, _, _, _ = batch
            all_labels.extend(cls_label.cpu().numpy())
        
        all_labels = np.array(all_labels)
        
        # Calculate class distribution
        class_counts = np.bincount(all_labels, minlength=self.n_classes)
        
        # Calculate weights (inverse frequency)
        total_samples = len(all_labels)
        class_weights = total_samples / (self.n_classes * class_counts + 1e-6)
        
        # Normalize weights so the minimum weight is 1.0
        class_weights = class_weights / class_weights.min()
        
        # Convert to tensor
        self.class_weights = torch.FloatTensor(class_weights).to(self.device)
        
        # Initialize CrossEntropyLoss with weights
        self.loss_cls = nn.CrossEntropyLoss(weight=self.class_weights)
        
        # Print class distribution and weights
        print(Fore.CYAN + "═" * 80)
        print(f"{Fore.GREEN}[Class Weights] Calculated from training data:{Style.RESET_ALL}")
        print(f"{Fore.WHITE}Class Distribution:{Style.RESET_ALL}")
        for class_id in range(self.n_classes):
            percentage = class_counts[class_id] / total_samples * 100
            print(f"  Class {class_id}: {Fore.CYAN}{class_counts[class_id]:4d}{Style.RESET_ALL} samples " +
                  f"({percentage:.2f}%) → Weight: {Fore.YELLOW}{class_weights[class_id]:.4f}{Style.RESET_ALL}")
        print(f"{Fore.WHITE}Imbalance Ratio:{Style.RESET_ALL} {Fore.RED}{class_counts.max() / class_counts.min():.2f}:1{Style.RESET_ALL}")
        print(Fore.CYAN + "═" * 80)

    def configure_optimizers(self):
        # This function should be fine as is, it creates optimizer for the whole model
        optimizer = create_optimizer(self.hparams.optimizer, self.model)
        return [optimizer]

    def load_model(self):
        # This function should be fine as is
        name = self.hparams.model.name
        camel_name = ''.join([i.capitalize() for i in name.split('_')]) if '_' in name else name
        try:
            Model = getattr(importlib.import_module(f'models.{name}'), camel_name)
            print(f"{Fore.GREEN}Model loaded successfully: {Fore.CYAN}{camel_name}{Style.RESET_ALL}")
        except Exception as e:
            print(f"{Fore.RED}Error loading model: {str(e)}{Style.RESET_ALL}")
            raise ValueError('Invalid Module File Name or Invalid Class Name!')
        self.model = self.instancialize(Model)

    def instancialize(self, Model, **other_args):
        # This function should be fine as is
        class_args = inspect.getfullargspec(Model.__init__).args[1:]
        inkeys = self.hparams.model.keys()
        args1 = {}
        for arg in class_args:
            if arg in inkeys:
                args1[arg] = getattr(self.hparams.model, arg)
        args1.update(other_args)
        return Model(**args1)
