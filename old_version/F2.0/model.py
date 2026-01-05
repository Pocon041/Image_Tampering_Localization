"""
F2.0 SOTA级图像篡改定位模型

基于预训练DINOv3 + SRM噪声流 + 多尺度融合
参考TruFor、MVSS-Net等SOTA方法设计

创新点:
1. DINOv3预训练backbone - 强大的自监督视觉特征
2. SRM噪声流 - 捕捉篡改边界的噪声不一致性
3. 频域感知模块 - DCT系数异常检测
4. 跨模态门控融合 - 自适应融合RGB语义与噪声特征
5. 多尺度深度监督 - 提升边界定位精度
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Optional, Dict
import timm


# ==================== SRM滤波器 ====================

def get_srm_kernels() -> torch.Tensor:
    """获取30个SRM高通滤波器核（完整版）"""
    
    # 基础SRM核
    filter1 = np.array([
        [0, 0, 0, 0, 0],
        [0, -1, 2, -1, 0],
        [0, 2, -4, 2, 0],
        [0, -1, 2, -1, 0],
        [0, 0, 0, 0, 0]
    ], dtype=np.float32) / 4.0
    
    filter2 = np.array([
        [-1, 2, -2, 2, -1],
        [2, -6, 8, -6, 2],
        [-2, 8, -12, 8, -2],
        [2, -6, 8, -6, 2],
        [-1, 2, -2, 2, -1]
    ], dtype=np.float32) / 12.0
    
    filter3 = np.array([
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 1, -2, 1, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0]
    ], dtype=np.float32)
    
    # 一阶边缘
    filter4 = np.array([
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 1, -1, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0]
    ], dtype=np.float32)
    
    # Laplacian
    filter5 = np.array([
        [0, 0, -1, 0, 0],
        [0, 0, 2, 0, 0],
        [-1, 2, -4, 2, -1],
        [0, 0, 2, 0, 0],
        [0, 0, -1, 0, 0]
    ], dtype=np.float32) / 4.0
    
    # 组合所有滤波器
    all_filters = [filter1, filter2, filter3, filter4, filter5]
    
    # 添加旋转版本
    for f in [filter3, filter4]:
        for k in [1, 2, 3]:
            all_filters.append(np.rot90(f, k))
    
    # 扩展为RGB输入
    kernels = []
    for f in all_filters:
        kernel = np.stack([f, f, f], axis=0)  # (3, 5, 5)
        kernels.append(kernel)
    
    kernels = np.stack(kernels, axis=0)  # (N, 3, 5, 5)
    return torch.from_numpy(kernels).float()


# ==================== 注意力模块 ====================

class CBAM(nn.Module):
    """Convolutional Block Attention Module"""
    
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        
        # 通道注意力
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1)
        )
        
        self.channel_gate_max = nn.Sequential(
            nn.AdaptiveMaxPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1)
        )
        
        # 空间注意力
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 通道注意力
        ca = torch.sigmoid(self.channel_gate(x) + self.channel_gate_max(x))
        x = x * ca
        
        # 空间注意力
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial = torch.cat([avg_out, max_out], dim=1)
        sa = self.spatial_gate(spatial)
        x = x * sa
        
        return x


class CrossModalAttention(nn.Module):
    """跨模态注意力融合"""
    
    def __init__(self, channels: int, num_heads: int = 8):
        super().__init__()
        
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.q_proj = nn.Conv2d(channels, channels, 1)
        self.k_proj = nn.Conv2d(channels, channels, 1)
        self.v_proj = nn.Conv2d(channels, channels, 1)
        self.out_proj = nn.Conv2d(channels, channels, 1)
        
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
    
    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 主特征 (B, C, H, W)
            context: 上下文特征 (B, C, H, W)
        """
        B, C, H, W = x.shape
        
        # 投影
        q = self.q_proj(x).view(B, self.num_heads, self.head_dim, -1)
        k = self.k_proj(context).view(B, self.num_heads, self.head_dim, -1)
        v = self.v_proj(context).view(B, self.num_heads, self.head_dim, -1)
        
        # 注意力
        attn = torch.matmul(q.transpose(-2, -1), k) * self.scale
        attn = F.softmax(attn, dim=-1)
        
        out = torch.matmul(v, attn.transpose(-2, -1))
        out = out.view(B, C, H, W)
        out = self.out_proj(out)
        
        return x + out


# ==================== ASPP模块 ====================

class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling"""
    
    def __init__(self, in_channels: int, out_channels: int = 256):
        super().__init__()
        
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=6, dilation=6, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=12, dilation=12, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        self.conv4 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=18, dilation=18, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * 5, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[2:]
        
        feat1 = self.conv1(x)
        feat2 = self.conv2(x)
        feat3 = self.conv3(x)
        feat4 = self.conv4(x)
        feat5 = F.interpolate(self.pool(x), size=size, mode='bilinear', align_corners=False)
        
        out = torch.cat([feat1, feat2, feat3, feat4, feat5], dim=1)
        return self.project(out)


# ==================== SRM噪声编码器 ====================

class SRMNoiseEncoder(nn.Module):
    """SRM噪声特征编码器"""
    
    def __init__(self, out_channels: int = 256):
        super().__init__()
        
        # 固定SRM滤波器
        srm_kernels = get_srm_kernels()
        self.register_buffer('srm_kernels', srm_kernels)
        self.num_srm = srm_kernels.shape[0]
        
        # 编码网络
        self.encoder = nn.Sequential(
            nn.Conv2d(self.num_srm, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(256, out_channels, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        
        self.attention = CBAM(out_channels)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: RGB图像 (B, 3, H, W)
        Returns:
            噪声特征 (B, out_channels, H/8, W/8)
        """
        # SRM滤波
        noise = F.conv2d(x, self.srm_kernels, padding=2)
        
        # 编码
        feat = self.encoder(noise)
        feat = self.attention(feat)
        
        return feat


# ==================== 频域感知模块 ====================

class FrequencyAwareModule(nn.Module):
    """频域感知模块 - 检测DCT系数异常"""
    
    def __init__(self, out_channels: int = 256):
        super().__init__()
        
        # 学习频域特征
        self.freq_conv = nn.Sequential(
            nn.Conv2d(3, 64, 8, stride=8, bias=False),  # 8x8 DCT-like
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(128, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        
        self.attention = CBAM(out_channels)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.freq_conv(x)
        feat = self.attention(feat)
        return feat


# ==================== 门控融合模块 ====================

class GatedFusion(nn.Module):
    """多模态门控融合"""
    
    def __init__(self, channels: int, num_modalities: int = 3):
        super().__init__()
        
        self.num_modalities = num_modalities
        
        # 门控网络
        self.gates = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(channels, channels // 4),
                nn.ReLU(inplace=True),
                nn.Linear(channels // 4, 1)
            ) for _ in range(num_modalities)
        ])
        
        # 融合后精炼
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, features: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            features: 各模态特征列表
        Returns:
            fused: 融合特征
            gate_weights: 门控权重 (B, num_modalities)
        """
        # 计算门控权重
        gate_logits = []
        for i, feat in enumerate(features):
            g = self.gates[i](feat)
            gate_logits.append(g)
        
        gate_logits = torch.stack(gate_logits, dim=1)  # (B, num_modalities, 1)
        gate_weights = F.softmax(gate_logits, dim=1)   # (B, num_modalities, 1)
        
        # 加权融合
        fused = torch.zeros_like(features[0])
        for i, feat in enumerate(features):
            weight = gate_weights[:, i:i+1, :].unsqueeze(-1)  # (B, 1, 1, 1)
            fused = fused + weight * feat
        
        fused = self.refine(fused)
        
        return fused, gate_weights.squeeze(-1)


# ==================== 解码器 ====================

class MultiScaleDecoder(nn.Module):
    """多尺度解码器 with 深度监督"""
    
    def __init__(self, in_channels: int = 256, mid_channels: int = 128):
        super().__init__()
        
        # 上采样模块
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(in_channels, mid_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True)
        )
        
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(mid_channels, mid_channels // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels // 2),
            nn.ReLU(inplace=True)
        )
        
        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(mid_channels // 2, mid_channels // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels // 4),
            nn.ReLU(inplace=True)
        )
        
        # 深度监督头
        self.ds1 = nn.Conv2d(in_channels, 1, 1)
        self.ds2 = nn.Conv2d(mid_channels, 1, 1)
        self.ds3 = nn.Conv2d(mid_channels // 2, 1, 1)
        
        # 最终输出
        self.final = nn.Sequential(
            nn.Conv2d(mid_channels // 4, mid_channels // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels // 4, 1, 1)
        )
        
        # 边界头
        self.boundary = nn.Sequential(
            nn.Conv2d(mid_channels // 4, mid_channels // 8, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels // 8),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels // 8, 1, 1)
        )
    
    def forward(self, x: torch.Tensor, target_size: Tuple[int, int]) -> Dict[str, torch.Tensor]:
        # 深度监督输出
        ds1 = torch.sigmoid(F.interpolate(self.ds1(x), size=target_size, mode='bilinear', align_corners=False))
        
        x = self.up1(x)
        ds2 = torch.sigmoid(F.interpolate(self.ds2(x), size=target_size, mode='bilinear', align_corners=False))
        
        x = self.up2(x)
        ds3 = torch.sigmoid(F.interpolate(self.ds3(x), size=target_size, mode='bilinear', align_corners=False))
        
        x = self.up3(x)
        
        # 确保尺寸匹配
        if x.shape[2:] != target_size:
            x = F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)
        
        mask = torch.sigmoid(self.final(x))
        boundary = torch.sigmoid(self.boundary(x))
        
        return {
            'mask': mask,
            'boundary': boundary,
            'ds1': ds1,
            'ds2': ds2,
            'ds3': ds3
        }


# ==================== 主模型 ====================

class DINOv3ForgeryDetector(nn.Module):
    """
    F2.0 SOTA级篡改定位模型
    
    架构:
    - DINOv3预训练backbone (冻结)
    - SRM噪声分支
    - 频域感知分支
    - 跨模态门控融合
    - 多尺度深度监督解码器
    """
    
    def __init__(
        self,
        backbone_name: str = 'timm/vit_base_patch16_dinov3.lvd1689m',
        img_size: int = 448,  # DINOv3推荐尺寸 (16的倍数)
        freeze_backbone: bool = True,
        feature_channels: int = 256
    ):
        super().__init__()
        
        self.img_size = img_size
        self.feature_channels = feature_channels
        
        # DINOv3骨干网络
        print(f"加载预训练backbone: {backbone_name}")
        
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=True,
            features_only=True,
            img_size=img_size,
            out_indices=[-1]  # 只要最后一层
        )
        
        # 获取实际的输出通道数
        with torch.no_grad():
            dummy = torch.randn(1, 3, img_size, img_size)
            dummy_out = self.backbone(dummy)
            if isinstance(dummy_out, (list, tuple)):
                self.embed_dim = dummy_out[-1].shape[1]
            else:
                self.embed_dim = dummy_out.shape[1]
        
        print(f"Backbone实际输出维度: {self.embed_dim}")
        
        # 冻结backbone
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            print("Backbone已冻结")
        
        # 特征投影 (从backbone dim到统一dim)
        self.backbone_proj = nn.Sequential(
            nn.Conv2d(self.embed_dim, feature_channels, 1, bias=False),
            nn.BatchNorm2d(feature_channels),
            nn.ReLU(inplace=True)
        )
        
        # SRM噪声分支
        self.srm_encoder = SRMNoiseEncoder(out_channels=feature_channels)
        
        # 频域感知分支
        self.freq_module = FrequencyAwareModule(out_channels=feature_channels)
        
        # 跨模态注意力
        self.cross_attn_srm = CrossModalAttention(feature_channels)
        self.cross_attn_freq = CrossModalAttention(feature_channels)
        
        # ASPP多尺度特征
        self.aspp = ASPP(feature_channels, feature_channels)
        
        # 门控融合
        self.gated_fusion = GatedFusion(feature_channels, num_modalities=3)
        
        # 解码器
        self.decoder = MultiScaleDecoder(feature_channels, feature_channels // 2)
        
        # 初始化
        self._init_weights()
    
    def _init_weights(self):
        """初始化非backbone权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                if not any(m is p for p in self.backbone.parameters()):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                if not any(m is p for p in self.backbone.parameters()):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)
    
    def extract_backbone_features(self, x: torch.Tensor) -> torch.Tensor:
        """提取DINOv3特征 (features_only模式)"""
        features = self.backbone(x)
        
        # features_only=True返回列表，取最后一层
        if isinstance(features, (list, tuple)):
            feat = features[-1]
        else:
            feat = features
        
        # features_only模式已经返回4D的(B, C, H, W)，无需reshape
        return feat
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入图像 (B, 3, H, W)
        
        Returns:
            dict包含:
                - mask: 篡改区域概率图
                - boundary: 边界概率图
                - ds1, ds2, ds3: 深度监督输出
                - gates: 门控权重 [backbone, SRM, freq]
        """
        B, C, H, W = x.shape
        
        # 1. DINOv3 backbone特征（backbone已冻结，无需梯度）
        backbone_feat = self.extract_backbone_features(x)
        backbone_feat = self.backbone_proj(backbone_feat)
        
        # 2. SRM噪声特征
        srm_feat = self.srm_encoder(x)
        
        # 3. 频域特征
        freq_feat = self.freq_module(x)
        
        # 对齐特征尺寸到backbone特征尺寸
        target_size = backbone_feat.shape[2:]
        if srm_feat.shape[2:] != target_size:
            srm_feat = F.interpolate(srm_feat, size=target_size, mode='bilinear', align_corners=False)
        if freq_feat.shape[2:] != target_size:
            freq_feat = F.interpolate(freq_feat, size=target_size, mode='bilinear', align_corners=False)
        
        # 4. 跨模态注意力增强
        backbone_enhanced = self.cross_attn_srm(backbone_feat, srm_feat)
        backbone_enhanced = self.cross_attn_freq(backbone_enhanced, freq_feat)
        
        # 5. ASPP多尺度
        backbone_enhanced = self.aspp(backbone_enhanced)
        
        # 6. 门控融合
        fused, gate_weights = self.gated_fusion([backbone_enhanced, srm_feat, freq_feat])
        
        # 7. 解码
        outputs = self.decoder(fused, (H, W))
        outputs['gates'] = gate_weights
        
        return outputs


# ==================== 损失函数 ====================

def dice_loss(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    intersection = (pred_flat * target_flat).sum()
    return 1 - (2. * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)


class FocalLoss(nn.Module):
    """Focal Loss - 处理类别不平衡"""
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy(pred, target, reduction='none')
        pt = torch.where(target == 1, pred, 1 - pred)
        focal_weight = self.alpha * (1 - pt) ** self.gamma
        return (focal_weight * bce).mean()


class CombinedLoss(nn.Module):
    """组合损失: BCE + Dice + Focal + 边界 + 深度监督"""
    
    def __init__(
        self,
        bce_weight: float = 0.3,
        dice_weight: float = 0.3,
        focal_weight: float = 0.2,
        boundary_weight: float = 0.1,
        ds_weight: float = 0.1
    ):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.boundary_weight = boundary_weight
        self.ds_weight = ds_weight
        
        self.bce = nn.BCELoss()
        self.focal = FocalLoss()
    
    def compute_boundary_target(self, mask: torch.Tensor) -> torch.Tensor:
        """从mask生成边界目标"""
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                               dtype=torch.float32, device=mask.device).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                               dtype=torch.float32, device=mask.device).view(1, 1, 3, 3)
        
        grad_x = F.conv2d(mask, sobel_x, padding=1)
        grad_y = F.conv2d(mask, sobel_y, padding=1)
        boundary = torch.sqrt(grad_x**2 + grad_y**2)
        return (boundary > 0.1).float()
    
    def forward(self, outputs: Dict[str, torch.Tensor], target: torch.Tensor) -> Dict[str, torch.Tensor]:
        mask_pred = outputs['mask']
        boundary_pred = outputs['boundary']
        
        # 主mask损失
        bce_loss = self.bce(mask_pred, target)
        dice = dice_loss(mask_pred, target)
        focal = self.focal(mask_pred, target)
        
        # 边界损失
        boundary_target = self.compute_boundary_target(target)
        boundary_loss = self.bce(boundary_pred, boundary_target)
        
        # 深度监督损失
        ds_loss = 0.0
        for key in ['ds1', 'ds2', 'ds3']:
            if key in outputs:
                ds_loss += self.bce(outputs[key], target)
        ds_loss /= 3.0
        
        # 总损失
        total = (self.bce_weight * bce_loss + 
                 self.dice_weight * dice + 
                 self.focal_weight * focal +
                 self.boundary_weight * boundary_loss +
                 self.ds_weight * ds_loss)
        
        return {
            'total': total,
            'bce': bce_loss,
            'dice': dice,
            'focal': focal,
            'boundary': boundary_loss,
            'ds': ds_loss
        }


if __name__ == '__main__':
    # 测试模型
    print("测试 F2.0 DINOv3 篡改定位模型...")
    
    model = DINOv3ForgeryDetector(
        backbone_name='timm/vit_base_patch16_dinov3.lvd1689m',
        img_size=448,
        freeze_backbone=True
    )
    
    # 测试输入
    x = torch.randn(2, 3, 448, 448)
    
    with torch.no_grad():
        outputs = model(x)
    
    print(f"Mask输出: {outputs['mask'].shape}")
    print(f"门控权重: {outputs['gates']}")
    
    # 参数统计
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数: {total:,}")
    print(f"可训练: {trainable:,}")
