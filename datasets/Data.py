from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.utils.data as data
from PIL import Image
from torchvision import transforms


class Data(data.Dataset):
    def __init__(self, dataset_cfg=None, state=None):
        self.dataset_cfg = dataset_cfg
        self.state = state

        self.use_external_val = getattr(dataset_cfg, 'use_external_val', False)

        self.feature_high_path = self.dataset_cfg.data_high_dir
        self.radiomics_dir = self.dataset_cfg.radiomics_dir
        self.radiology_image_dir = getattr(self.dataset_cfg, 'radiology_image_dir', None)
        self.csv_dir = self.dataset_cfg.label_dir

        self.split_column = getattr(self.dataset_cfg, 'split_column', 'split')
        self.train_split_value = getattr(self.dataset_cfg, 'train_split_value', 'train')
        self.val_split_value = getattr(self.dataset_cfg, 'val_split_value', 'val')
        self.test_split_value = getattr(self.dataset_cfg, 'test_split_value', 'test')
        self.external_dataset_value = getattr(self.dataset_cfg, 'external_dataset_value', 'test1')

        self.slide_data = pd.read_csv(self.csv_dir)
        self.slide_data = self.slide_data.dropna(subset=['patient_id', 'case_id', 'EfficacyEval']).reset_index(drop=True)

        self.slide_data['EfficacyEval'] = self.slide_data['EfficacyEval'].astype(str).str.strip()
        print("[Data] RECIST category counts before binary mapping:")
        print(self.slide_data['EfficacyEval'].value_counts(dropna=False))

        self.t1_data = pd.read_csv(self.radiomics_dir)
        self.t2_data = pd.read_csv(self.radiomics_dir.replace('t1', 't2'))
        self.need_cols = [col for col in self.t1_data.columns if col != 'PatientID']

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        recist_to_binary = {'CR': 0, 'PR': 0, 'SD': 1, 'PD': 1}
        self.slide_data['EfficacyEval'] = self.slide_data['EfficacyEval'].map(recist_to_binary)
        if self.slide_data['EfficacyEval'].isna().any():
            unknown = self.slide_data.loc[self.slide_data['EfficacyEval'].isna(), 'case_id'].tolist()
            raise ValueError(f"Unmapped EfficacyEval values found for case_id(s): {unknown}")

        label_name = self.dataset_cfg.label_name
        col_dict = {
            f'{label_name}_label': 'disc_label',
            f'{label_name}_censorship': 'censorship',
            f'{label_name}_months': 'survival_months',
            'EfficacyEval': 'cls_label',
        }
        self.slide_data.rename(columns=col_dict, inplace=True)

        if state == 'train':
            self.slide_data = self._filter_by_split(self.train_split_value, state).reset_index(drop=True)
        elif state == 'val':
            if self.use_external_val:
                print("[Data] Using external validation set: First Affiliated Hospital of Jinan University "
                      "(Guangzhou Huayi Hospital, Huayi)")
                if 'dataset' not in self.slide_data.columns:
                    raise ValueError("Expected a 'dataset' column when use_external_val=True.")
                self.slide_data = self.slide_data[
                    self.slide_data['dataset'] == self.external_dataset_value
                ].reset_index(drop=True)
                if self.slide_data.empty:
                    raise ValueError(
                        f"No external validation samples found with dataset='{self.external_dataset_value}'."
                    )
            else:
                print(f"[Data] Using fixed validation split ({self.split_column}={self.val_split_value})")
                self.slide_data = self._filter_by_split(self.val_split_value, state).reset_index(drop=True)
        elif state == 'test':
            self.slide_data = self._filter_by_split(self.test_split_value, state).reset_index(drop=True)
        else:
            raise ValueError(f"Unsupported dataset state: {state}")

        self.case_ids = self.slide_data['case_id'].dropna()
        self.survival_months = self.slide_data['survival_months'].dropna()
        self.censorship = self.slide_data['censorship'].dropna()
        self.patient_id = self.slide_data['patient_id'].dropna()
        self.label = self.slide_data['disc_label'].dropna()
        self.cls_labels = self.slide_data['cls_label'].dropna()

        self.case_id2patient_id = {}
        for c_id, p_id in zip(self.slide_data['case_id'], self.slide_data['patient_id']):
            self.case_id2patient_id[c_id] = p_id.replace('t2', '').replace('T2', '').replace('HQ_', "")

        splits = [self.case_ids, self.survival_months, self.censorship, self.patient_id, self.label, self.cls_labels]
        self.split_data = pd.concat(splits, ignore_index=True, axis=1)
        self.split_data.columns = ['case_id', 'survival_months', 'censorship', 'patient_id', 'disc_label', 'cls_label']

        self.patient_df = self.split_data.drop_duplicates(['case_id']).copy()
        self.patient_df.set_index(keys='case_id', drop=True, inplace=True)
        self.split_data.set_index(keys='case_id', drop=True, inplace=True)

        self.patient_dict = {}
        for patient_case_id in self.patient_df.index:
            self.patient_dict.update({patient_case_id: [patient_case_id]})

    def _filter_by_split(self, split_value, state):
        if self.split_column not in self.slide_data.columns:
            raise ValueError(
                f"Expected a '{self.split_column}' column in {self.csv_dir} for fixed train/val/test splitting. "
                "Please add the split column or update Data.split_column in the config."
            )
        filtered = self.slide_data[self.slide_data[self.split_column] == split_value]
        if filtered.empty:
            raise ValueError(f"No samples found for state='{state}' with {self.split_column}='{split_value}'.")
        return filtered

    def __len__(self):
        return len(self.split_data)

    def __getitem__(self, idx):
        case_id = self.case_ids[idx]

        event_time = self.survival_months[idx]
        censorship = self.censorship[idx]
        label = self.label[idx]
        cls_label = int(self.cls_labels[idx])

        p_id = self.case_id2patient_id[case_id]
        features = []
        t1_features = []
        t2_features = []
        radiology_images = []

        full_path = Path(self.feature_high_path) / f'{case_id}.pt'
        features.append(torch.load(full_path).float())

        t1_feats = torch.from_numpy(
            self.t1_data.loc[self.t1_data['PatientID'] == p_id][self.need_cols].values.astype(np.float32)
        )
        t1_features.append(t1_feats)

        t2_feats = torch.from_numpy(
            self.t2_data.loc[self.t2_data['PatientID'] == p_id][self.need_cols].values.astype(np.float32)
        )
        t2_features.append(t2_feats)

        if self.radiology_image_dir is not None:
            t1_roi_path = Path(self.radiology_image_dir) / p_id / 'T1_roi.png'
            if t1_roi_path.exists():
                try:
                    img = Image.open(t1_roi_path).convert('RGB')
                    radiology_images.append(self.transform(img))
                except Exception as e:
                    print(f"Error loading image {t1_roi_path}: {e}")
                    radiology_images.append(torch.zeros(3, 224, 224))
            else:
                radiology_images.append(torch.zeros(3, 224, 224))
        else:
            radiology_images.append(torch.zeros(3, 224, 224))

        features = torch.cat(features, dim=0)
        t1_features = torch.cat(t1_features, dim=0)
        t2_features = torch.cat(t2_features, dim=0)
        radiology_image = (
            torch.stack(radiology_images, dim=0).squeeze(0)
            if radiology_images
            else torch.zeros(3, 224, 224)
        )

        return case_id, features, t1_features, t2_features, radiology_image, cls_label, label, event_time, censorship
