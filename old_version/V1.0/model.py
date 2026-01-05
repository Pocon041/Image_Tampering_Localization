"""
模型模块 - 基于DINOv3的图像篡改定位模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional
import timm


class ForgeryAwareAttention(nn.Module):
    """篡改感知注意力模块"""
    
    def __init__(self, channels: int):
        super().__init__()
        
        # 通道注意力
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels, 1),
            nn.Sigmoid()
        )
        
        # 空间注意力 - 关注边界和噪声模式
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(channels, channels // 4, 3, padding=1),
            nn.BatchNorm2d(channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, 1, 1),
            nn.Sigmoid()
        )
        
        # 边界增强卷积
        self.boundary_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 通道注意力
        ca = self.channel_attention(x)
        x = x * ca
        
        # 空间注意力
        sa = self.spatial_attention(x)
        x = x * sa
        
        # 边界增强
        x = x + self.boundary_conv(x)
        
        return x


class FeaturePyramidDecoder(nn.Module):
    """特征金字塔解码器"""
    
    def __init__(self, in_channels: int = 768, out_channels: int = 1):
        super().__init__()
        
        # 特征融合层
        self.fusion = nn.Sequential(
            nn.Conv2d(in_channels * 3, in_channels, 1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        
        # 渐进式上采样: 28 -> 56 -> 112 -> 224 -> 448
        self.up1 = self._make_upsample_block(in_channels, 384)      # 28 -> 56
        self.up2 = self._make_upsample_block(384, 192)              # 56 -> 112
        self.up3 = self._make_upsample_block(192, 96)               # 112 -> 224
        self.up4 = self._make_upsample_block(96, 48)                # 224 -> 448
        
        # 注意力模块
        self.attention1 = ForgeryAwareAttention(192)  # 在112x112处
        self.attention2 = ForgeryAwareAttention(96)   # 在224x224处
        
        # 输出头
        self.output_head = nn.Sequential(
            nn.Conv2d(48, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_channels, 1),
            nn.Sigmoid()
        )
    
    def _make_upsample_block(self, in_ch: int, out_ch: int) -> nn.Module:
        return nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            features: [shallow, middle, deep] 特征列表，每个形状为 (B, C, H, W)
        """
        # 融合多尺度特征
        x = torch.cat(features, dim=1)  # (B, 3*768, 28, 28)
        x = self.fusion(x)               # (B, 768, 28, 28)
        
        # 渐进式上采样
        x = self.up1(x)                  # (B, 384, 56, 56)
        x = self.up2(x)                  # (B, 192, 112, 112)
        x = self.attention1(x)           # 应用注意力
        x = self.up3(x)                  # (B, 96, 224, 224)
        x = self.attention2(x)           # 应用注意力
        x = self.up4(x)                  # (B, 48, 448, 448)
        
        # 输出
        x = self.output_head(x)          # (B, 1, 448, 448)
        
        return x


class DINOv3ForgeryDetector(nn.Module):
    """基于DINOv3的篡改检测模型"""
    
    def __init__(
        self,
        backbone_name: str = 'vit_base_patch16_dinov2.lvd142m',
        img_size: int = 448,
        freeze_backbone: bool = True
    ):
        super().__init__()
        
        self.img_size = img_size
        self.freeze_backbone = freeze_backbone
        
        # 加载DINOv3骨干网络
        try:
            self.backbone = timm.create_model(
                backbone_name,
                pretrained=True,
                img_size=img_size,
                num_classes=0
            )
        except Exception as e:
            print(f"加载 {backbone_name} 失败，尝试使用 vit_base_patch16_dinov2.lvd142m")
            self.backbone = timm.create_model(
                'vit_base_patch16_dinov2.lvd142m',
                pretrained=True,
                img_size=img_size,
                num_classes=0
            )
        
        # 获取特征维度
        self.embed_dim = self.backbone.embed_dim  # 通常是768
        
        # 冻结骨干网络
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # 解码器
        self.decoder = FeaturePyramidDecoder(
            in_channels=self.embed_dim,
            out_channels=1
        )
        
        # 计算patch数量
        self.patch_size = self.backbone.patch_embed.patch_size[0]
        self.num_patches = (img_size // self.patch_size) ** 2
        self.feature_size = img_size // self.patch_size  # 28 for 448/16
        
        # 注册hook来提取中间特征
        self.features = {}
        self._register_hooks()
    
    def _register_hooks(self):
        """注册hook来提取中间层特征"""
        blocks = self.backbone.blocks
        num_blocks = len(blocks)
        
        # 定义提取特征的层索引
        self.shallow_idx = num_blocks // 3        # ~4
        self.middle_idx = 2 * num_blocks // 3     # ~8
        self.deep_idx = num_blocks - 1            # ~11
        
        def get_hook(name):
            def hook(module, input, output):
                self.features[name] = output
            return hook
        
        blocks[self.shallow_idx].register_forward_hook(get_hook('shallow'))
        blocks[self.middle_idx].register_forward_hook(get_hook('middle'))
        blocks[self.deep_idx].register_forward_hook(get_hook('deep'))
    
    def extract_multi_scale_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        从DINOv3提取多尺度特征
        
        Args:
            x: 输入图像 (B, 3, H, W)
        
        Returns:
            [shallow_features, middle_features, deep_features]
        """
        B = x.shape[0]
        
        # 清空特征缓存
        self.features = {}
        
        # 前向传播（会触发hook）
        _ = self.backbone.forward_features(x)
        
        # 处理提取的特征
        processed_features = []
        for name in ['shallow', 'middle', 'deep']:
            feat = self.features[name]
            
            # feat形状可能是 (B, N, C) 或 (B, N+1, C)（带CLS token）
            if feat.dim() == 3:
                # 检查是否有CLS token
                expected_patches = self.feature_size * self.feature_size
                if feat.shape[1] == expected_patches + 1:
                    feat = feat[:, 1:, :]  # 移除CLS token
                elif feat.shape[1] != expected_patches:
                    # 可能有register tokens等，取最后expected_patches个
                    feat = feat[:, -expected_patches:, :]
                
                # 重塑: (B, N, C) -> (B, C, H, W)
                feat = feat.transpose(1, 2).reshape(B, self.embed_dim, self.feature_size, self.feature_size)
            
            processed_features.append(feat)
        
        return processed_features
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入图像 (B, 3, 448, 448)
        
        Returns:
            概率图 (B, 1, 448, 448)
        """
        # 提取多尺度特征
        features = self.extract_multi_scale_features(x)
        
        # 解码
        output = self.decoder(features)
        
        return output


# ==================== 损失函数 ====================

def dice_loss(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """
    Dice损失函数
    
    Args:
        pred: 预测概率图 (B, 1, H, W)
        target: 真值掩码 (B, 1, H, W)
        smooth: 平滑因子
    
    Returns:
        Dice损失
    """
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum()
    
    dice = (2. * intersection + smooth) / (union + smooth)
    
    return 1 - dice


class CombinedLoss(nn.Module):
    """BCE + Dice组合损失"""
    
    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCELoss()
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        计算组合损失
        
        Args:
            pred: 预测概率图 (B, 1, H, W)
            target: 真值掩码 (B, 1, H, W)
        
        Returns:
            组合损失
        """
        bce_loss = self.bce(pred, target)
        d_loss = dice_loss(pred, target)
        
        return self.bce_weight * bce_loss + self.dice_weight * d_loss


if __name__ == '__main__':
    # 测试模型
    model = DINOv3ForgeryDetector(img_size=448, freeze_backbone=True)
    
    # 测试输入
    x = torch.randn(2, 3, 448, 448)
    
    # 前向传播
    with torch.no_grad():
        output = model(x)
    
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    print(f"输出范围: [{output.min():.4f}, {output.max():.4f}]")
    
    # 统计参数
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
