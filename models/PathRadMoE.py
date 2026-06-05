import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torchvision.models import resnet50, ResNet50_Weights

#----> Attention module
class Attn_Net(nn.Module):
    
    def __init__(self, L = 1024, D = 256, dropout = False, n_classes = 1):
        super(Attn_Net, self).__init__()
        self.module = [
            nn.Linear(L, D),
            nn.Tanh()]

        if dropout:
            self.module.append(nn.Dropout(0.25))

        self.module.append(nn.Linear(D, n_classes))
        
        self.module = nn.Sequential(*self.module)
    
    def forward(self, x):
        return self.module(x), x # N x n_classes

#----> Attention Gated module
class Attn_Net_Gated(nn.Module):
    def __init__(self, L = 1024, D = 256, dropout = False, n_classes = 1):
        super(Attn_Net_Gated, self).__init__()
        self.attention_a = [
            nn.Linear(L, D),
            nn.Tanh()]
        
        self.attention_b = [nn.Linear(L, D),
                            nn.Sigmoid()]
        if dropout:
            self.attention_a.append(nn.Dropout(0.25))
            self.attention_b.append(nn.Dropout(0.25))

        self.attention_a = nn.Sequential(*self.attention_a)
        self.attention_b = nn.Sequential(*self.attention_b)
        
        self.attention_c = nn.Linear(D, n_classes)

    def forward(self, x):
        a = self.attention_a(x) #[N, 256]
        b = self.attention_b(x) #[N, 256]
        A = a.mul(b) #torch.mul(a, b)
        A = self.attention_c(A)  # N x n_classes
        return A, x


# ... (此处省略 Attn_Net 和 Attn_Net_Gated 的代码，因为它们没有变化) ...
class Attn_Net(nn.Module):
    def __init__(self, L=1024, D=256, dropout=False, n_classes=1):
        super(Attn_Net, self).__init__()
        self.module = [nn.Linear(L, D), nn.Tanh()]
        if dropout: self.module.append(nn.Dropout(0.25))
        self.module.append(nn.Linear(D, n_classes))
        self.module = nn.Sequential(*self.module)

    def forward(self, x): return self.module(x), x


class Attn_Net_Gated(nn.Module):
    def __init__(self, L=1024, D=256, dropout=False, n_classes=1):
        super(Attn_Net_Gated, self).__init__()
        self.attention_a = [nn.Linear(L, D), nn.Tanh()]
        self.attention_b = [nn.Linear(L, D), nn.Sigmoid()]
        if dropout:
            self.attention_a.append(nn.Dropout(0.25))
            self.attention_b.append(nn.Dropout(0.25))
        self.attention_a = nn.Sequential(*self.attention_a)
        self.attention_b = nn.Sequential(*self.attention_b)
        self.attention_c = nn.Linear(D, n_classes)

    def forward(self, x):
        a, b = self.attention_a(x), self.attention_b(x)
        A = self.attention_c(a.mul(b))
        return A, x


# ----------------- 新增的 Expert 模块 -----------------
class Expert(nn.Module):
    """
    一个独立的专家网络。
    """
    def __init__(self, dim_in, hidden_dim=256):
        super(Expert, self).__init__()
        self.expert_network = nn.Sequential(
            nn.Linear(dim_in, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.expert_network(x)


# ----------------- MMoE 门控网络 -----------------
class MMoELayer(nn.Module):
    """
    Multi-gate Mixture-of-Experts (MMoE) 层
    """
    def __init__(self, dim_in, num_experts=3, num_tasks=2, expert_hidden_dim=256):
        super(MMoELayer, self).__init__()
        self.num_experts = num_experts
        self.num_tasks = num_tasks
        
        # 创建多个专家网络
        self.experts = nn.ModuleList([
            Expert(dim_in, expert_hidden_dim) for _ in range(num_experts)
        ])
        
        # 为每个任务创建门控网络
        self.gates = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim_in, num_experts),
                nn.Softmax(dim=1)
            ) for _ in range(num_tasks)
        ])
    
    def forward(self, x):
        # 获取所有专家的输出 [num_experts, batch_size, expert_hidden_dim]
        expert_outputs = [expert(x) for expert in self.experts]
        expert_outputs = torch.stack(expert_outputs, dim=0)  # [num_experts, batch_size, hidden_dim]
        
        # 为每个任务计算加权输出
        task_outputs = []
        for gate in self.gates:
            gate_weights = gate(x)  # [batch_size, num_experts]
            gate_weights = gate_weights.unsqueeze(-1)  # [batch_size, num_experts, 1]
            
            # 加权求和: [batch_size, num_experts, 1] * [num_experts, batch_size, hidden_dim]
            expert_outputs_t = expert_outputs.permute(1, 0, 2)  # [batch_size, num_experts, hidden_dim]
            weighted_output = torch.sum(gate_weights * expert_outputs_t, dim=1)  # [batch_size, hidden_dim]
            task_outputs.append(weighted_output)
        
        return task_outputs  # 返回每个任务的特征表示


# ----------------- ResNet50 特征提取器 -----------------
class ResNet50FeatureExtractor(nn.Module):
    """
    Extract features from MRI-derived radiology image inputs with ResNet50.
    """
    def __init__(self, pretrained=True):
        super(ResNet50FeatureExtractor, self).__init__()
        # 加载预训练的ResNet50
        if pretrained:
            self.resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        else:
            self.resnet = resnet50(weights=None)
        
        # 移除最后的全连接层，保留特征提取部分
        self.feature_extractor = nn.Sequential(*list(self.resnet.children())[:-1])
        
        # 冻结ResNet的参数（可选）
        for param in self.feature_extractor.parameters():
            param.requires_grad = True
    
    def forward(self, x):
        # x: [batch_size, 3, 224, 224]
        features = self.feature_extractor(x)  # [batch_size, 2048, 1, 1]
        features = features.view(features.size(0), -1)  # [batch_size, 2048]
        return features


# ----------------- 最终的 MoEMIL 多任务模型 -----------------
class PathRadMoE(nn.Module):
    """
    MMoE multi-task model combining pathology features and MRI-derived radiology image features.
    Supported modality modes: 'radiology', 'wsi', and 'both'.
    """
    def __init__(self, dim_in=768, n_classes_cls=2, n_classes_surv=4, gate=False,
                 num_experts=4, use_radiology_image=True, radiology_feature_dim=2048, modality='both'):
        super(PathRadMoE, self).__init__()
        self.num_experts = num_experts
        self.use_radiology_image = use_radiology_image
        self.modality = modality  # 'radiology', 'wsi', 'both'
        dim_hidden = dim_in // 2

        # 1. ---> 病理特征提取 (Shared Backbone for Pathology)
        if gate:
            attention_net = Attn_Net_Gated(L=dim_hidden, D=dim_hidden // 2, n_classes=1)
        else:
            attention_net = Attn_Net(L=dim_hidden, D=dim_hidden // 2, n_classes=1)

        self.attention_net = nn.Sequential(
            nn.Linear(dim_in, dim_hidden),
            nn.ReLU(),
            attention_net
        )

        # 2. ---> Radiology image feature extraction (ResNet50)
        if self.use_radiology_image and self.modality in ['radiology', 'both']:
            self.radiology_feature_extractor = ResNet50FeatureExtractor(pretrained=True)
            # Radiology feature projection
            self.radiology_projection = nn.Sequential(
                nn.Linear(radiology_feature_dim, dim_hidden),
                nn.ReLU(),
                nn.Dropout(0.3)
            )
        
        # 确定输入MMoE的特征维度
        if self.modality == 'both':
            fusion_dim = dim_hidden * 2
        else:
            fusion_dim = dim_hidden  # 单模态

        # 3. ---> 特征融合层
        self.fusion_layer = nn.Sequential(
            nn.Linear(fusion_dim, dim_hidden),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        # 4. ---> MMoE多任务学习层
        self.mmoe = MMoELayer(
            dim_in=dim_hidden,
            num_experts=num_experts,
            num_tasks=2,  # 分类任务和生存分析任务
            expert_hidden_dim=dim_hidden
        )

        # 5. ---> 任务特定的输出头
        # 分类任务头
        self.cls_head = nn.Sequential(
            nn.Linear(dim_hidden, dim_hidden // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(dim_hidden // 2, n_classes_cls)
        )
        
        # 生存分析任务头
        self.surv_head = nn.Sequential(
            nn.Linear(dim_hidden, dim_hidden // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(dim_hidden // 2, n_classes_surv)
        )
        
        print(f"[MoEMIL] Initialized with modality mode: {self.modality}")

    def forward(self, **kwargs):
        h, t1_features, t2_features, radiology_image = kwargs['data']
        h = h.clone().float().squeeze(0)

        # ---> 根据modality模式选择特征
        if self.modality == 'wsi':
            # 仅使用病理WSI特征
            A, h = self.attention_net(h)
            A = F.softmax(torch.transpose(A, 1, 0), dim=1)
            pathology_repr = torch.mm(A, h)  # Shape: [1, dim_hidden]
            combined_features = pathology_repr
            
        elif self.modality == 'radiology':
            # Use radiology image features only.
            if radiology_image is not None:
                if radiology_image.dim() == 3:
                    radiology_image = radiology_image.unsqueeze(0)  # [1, 3, 224, 224]
                radiology_features = self.radiology_feature_extractor(radiology_image)  # [1, 2048]
                radiology_features = self.radiology_projection(radiology_features)  # [1, dim_hidden]
                combined_features = radiology_features
            else:
                # Fall back to zeros if radiology images are unavailable.
                dim_hidden = self.attention_net[0].out_features // 2
                combined_features = torch.zeros(1, dim_hidden).to(h.device)
                
        else:  # self.modality == 'both'
            # Multimodal fusion: pathology and radiology image features.
            # 1. 提取病理WSI特征
            A, h = self.attention_net(h)
            A = F.softmax(torch.transpose(A, 1, 0), dim=1)
            pathology_repr = torch.mm(A, h)  # Shape: [1, dim_hidden]

            # 2. Extract radiology image features.
            if self.use_radiology_image and radiology_image is not None:
                if radiology_image.dim() == 3:
                    radiology_image = radiology_image.unsqueeze(0)  # [1, 3, 224, 224]
                radiology_features = self.radiology_feature_extractor(radiology_image)  # [1, 2048]
                radiology_features = self.radiology_projection(radiology_features)  # [1, dim_hidden]
                # Fuse pathology and radiology image features.
                combined_features = torch.cat([pathology_repr, radiology_features], dim=1)  # [1, dim_hidden*2]
            else:
                combined_features = pathology_repr

        # ---> 3. 特征融合
        fused_features = self.fusion_layer(combined_features)  # [1, dim_hidden]

        # ---> 4. MMoE多任务学习
        task_features = self.mmoe(fused_features)  # 返回两个任务的特征
        cls_features = task_features[0]  # 分类任务特征 [1, dim_hidden]
        surv_features = task_features[1]  # 生存分析任务特征 [1, dim_hidden]

        # ---> 5. 任务特定的预测
        logits_cls = self.cls_head(cls_features)  # [1, n_classes_cls]
        logits_surv = self.surv_head(surv_features)  # [1, n_classes_surv]

        # ---> 6. 后处理并打包返回
        Y_prob_cls = F.softmax(logits_cls, dim=1)
        Y_hat_cls = torch.topk(logits_cls, 1, dim=1)[1]

        hazards = torch.sigmoid(logits_surv)
        S = torch.cumprod(1 - hazards, dim=1)

        results_dict = {
            'logits': logits_cls,
            'Y_prob_cls': Y_prob_cls,
            'Y_hat_cls': Y_hat_cls,
            'hazards': hazards,
            'S': S,
        }

        return results_dict
