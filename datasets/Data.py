import numpy as np
import torch
import pandas as pd
import os
from pathlib import Path
from PIL import Image
from torchvision import transforms

import torch.utils.data as data
from torch.utils.data import dataloader

class Data(data.Dataset):
    def __init__(self, dataset_cfg=None,
                 state=None):
        # Set all input args as attributes
        self.__dict__.update(locals())
        self.dataset_cfg = dataset_cfg
        self.state = state
        
        # 获取是否使用 HuaYi 验证集的参数
        self.use_huayi_val = getattr(dataset_cfg, 'use_huayi_val', False)

        exclude_ids = []
        # ---->data和label
        self.nfolds = self.dataset_cfg.nfold
        self.fold = self.dataset_cfg.fold
        self.feature_high_path = self.dataset_cfg.data_high_dir
        self.radiomics_dir = self.dataset_cfg.radiomics_dir
        self.ct_image_dir = self.dataset_cfg.ct_image_dir
        self.csv_dir = self.dataset_cfg.label_dir
        
        # 读取数据
        self.slide_data = pd.read_csv(self.csv_dir)
        self.slide_data = self.slide_data[~self.slide_data['case_id'].isin(exclude_ids)].reset_index(drop=True)
        # 删除缺失值
        self.slide_data = self.slide_data.dropna(subset=['patient_id'])
        self.slide_data = self.slide_data.dropna(subset=['case_id'])
        self.slide_data = self.slide_data.dropna(subset=['EfficacyEval'])
        
        print(self.slide_data['EfficacyEval'].value_counts())
        self.t1_data = pd.read_csv(self.dataset_cfg.radiomics_dir)
        self.t2_data = pd.read_csv(self.dataset_cfg.radiomics_dir.replace('t1', 't2'))

        self.need_cols = [col for col in self.t1_data.columns if col != 'PatientID']
        
        # 定义图像预处理转换
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # 疗效评估映射
        ee2index = {'CR':0, 'PR':0, 'SD':1, 'SD ':1}
        self.slide_data['EfficacyEval'] = self.slide_data['EfficacyEval'].map(ee2index)

        label_name = self.dataset_cfg.label_name
        
        # ---->os_months
        if state == 'train':
            col_dict = {f'{label_name}_label': 'disc_label', f'{label_name}_censorship': 'censorship',
                        f'{label_name}_months': 'survival_months', 'EfficacyEval': 'cls_label'}
            self.slide_data.rename(columns=col_dict, inplace=True)
            self.slide_data = self.slide_data[self.slide_data[f'{label_name}_fold'] != self.fold].reset_index(drop=True)

        # 验证集数据选择
        if state == 'val':
            col_dict = {f'{label_name}_label': 'disc_label', f'{label_name}_censorship': 'censorship',
                        f'{label_name}_months': 'survival_months', 'EfficacyEval': 'cls_label'}
            self.slide_data.rename(columns=col_dict, inplace=True)
            
            if self.use_huayi_val:
                # 使用华翊数据 (dataset='test1')
                print(f"[ClsData] Using HuaYi external dataset (dataset='test1') as validation set")
                self.slide_data = self.slide_data[self.slide_data['dataset'] == 'test1'].reset_index(drop=True)
            else:
                # 使用内部数据 (fold相同)
                print(f"[ClsData] Using internal dataset (fold={self.fold}) as validation set")
                self.slide_data = self.slide_data[self.slide_data[f'{label_name}_fold'] == self.fold].reset_index(drop=True)

        if state == 'test':
            col_dict = {f'{label_name}_label': 'disc_label', f'{label_name}_censorship': 'censorship',
                        f'{label_name}_months': 'survival_months', 'EfficacyEval': 'cls_label'}
            self.slide_data.rename(columns=col_dict, inplace=True)
            self.slide_data = self.slide_data[self.slide_data[f'{label_name}_fold'] == self.fold].reset_index(drop=True)

        self.case_ids = self.slide_data['case_id'].dropna()
        self.survival_months = self.slide_data['survival_months'].dropna()
        self.censorship = self.slide_data['censorship'].dropna()
        self.patient_id = self.slide_data['patient_id'].dropna()
        self.label = self.slide_data['disc_label'].dropna()
        self.cls_labels = self.slide_data['cls_label'].dropna()
        self.case_id2patient_id = {}

        for c_id, p_id in zip(self.slide_data['case_id'], self.slide_data['patient_id']):
            self.case_id2patient_id[c_id] = p_id.replace('t2', '').replace('T2', '').replace('HQ_', "")

        # #---->Concat related information together
        splits = [self.case_ids, self.survival_months, self.censorship, self.patient_id, self.label, self.cls_labels]
        self.split_data = pd.concat(splits, ignore_index = True, axis=1)
        self.split_data.columns = ['case_id', 'survival_months', 'censorship', 'patient_id', 'disc_label', 'cls_label']

        #---->get patient data
        self.patient_df = self.split_data.drop_duplicates(['case_id']).copy()
        self.patient_df.set_index(keys='case_id', drop=True, inplace=True)
        self.split_data.set_index(keys='case_id', drop=True, inplace=True)

        #---->Establish a connection between patient_df and data
        self.patient_dict = {}
        for patient_case_id in self.patient_df.index:
            case_ids_list = [patient_case_id]
            self.patient_dict.update({patient_case_id: case_ids_list})

    def __len__(self):
        return len(self.split_data)

    def __getitem__(self, idx):
        case_id = self.case_ids[idx]

        event_time = self.survival_months[idx]
        censorship = self.censorship[idx]
        label = self.label[idx]
        cls_label = int(self.cls_labels[idx])
        patient_ids = self.patient_dict[case_id]

        p_id = self.case_id2patient_id[case_id]
        features = []
        t1_features = []
        t2_features = []
        ct_images = []

        # for patient_id in patient_ids:
            # 578704 578704 205quanyuanxiang578704
        full_path = Path(self.feature_high_path) / f'{case_id}.pt'
        features.append(torch.load(full_path).float())

        t1_feats = torch.from_numpy(
            self.t1_data.loc[self.t1_data['PatientID'] == p_id][self.need_cols].values.astype(np.float32))
        t1_features.append(t1_feats)

        t2_feats = torch.from_numpy(
            self.t2_data.loc[self.t2_data['PatientID'] == p_id][self.need_cols].values.astype(np.float32))
        t2_features.append(t2_feats)
        
        # 加载T1_roi.png图像
        if self.ct_image_dir is not None:
            t1_roi_path = Path(self.ct_image_dir) / p_id / 'T1_roi.png'
            if t1_roi_path.exists():
                try:
                    img = Image.open(t1_roi_path).convert('RGB')
                    img_tensor = self.transform(img)
                    ct_images.append(img_tensor)
                except Exception as e:
                    print(f"Error loading image {t1_roi_path}: {e}")
                    # 如果加载失败，使用零张量
                    ct_images.append(torch.zeros(3, 224, 224))
            else:
                # 如果图像不存在，使用零张量
                ct_images.append(torch.zeros(3, 224, 224))
        else:
            # 如果未配置图像目录，使用零张量
            ct_images.append(torch.zeros(3, 224, 224))

        features = torch.cat(features, dim=0)
        t1_features = torch.cat(t1_features, dim=0)
        t2_features = torch.cat(t2_features, dim=0)
        ct_image = torch.stack(ct_images, dim=0).squeeze(0) if ct_images else torch.zeros(3, 224, 224)

        return case_id, features, t1_features, t2_features, ct_image, cls_label, label, event_time, censorship