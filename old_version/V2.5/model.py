"""
模型模块 V2.4 - 边界锐化优化版（Sobel 梯度 + 边缘感知损失）
V2.4 核心突破：解决边界圆滑问题 ⭐⭐⭐⭐⭐

继承 V2.3：Two-Stage 端到端架构

V2.4 新增优化（治本）：
1. **Sobel 梯度增强** ⭐⭐⭐⭐⭐
   - HighResBoundaryBranch 输入从 RGB (3通道) 扩展到 RGB+Gradient (4通道)
   - 固定 Sobel 算子提取梯度幅值，直接喂给 CNN
   - 解决对梯度变化不敏感的问题，边界更尖锐

2. **边缘感知损失权重**
   - 显著提高 boundary_loss 权重（5-10倍）
   - 强制模型关注边界细节

V2.3 架构（保留）：Two-Stage 端到端训练
1. **Stage 1: 粗定位**（DINOv3 全图语义理解）
   - 28×28 特征 → 快速定位篡改区域
   - 输出 coarse_mask 作为注意力引导

2. **Stage 2: 精细边界**（直接从原始图像提取）⭐⭐⭐⭐⭐
   - HighResBoundaryBranch: 轻量级CNN，不经过ViT下采样
   - 从 448×448 原图提取真实高分辨率特征
   - 使用 coarse_mask 作为注意力权重，聚焦篡改区域
   - 输出真实的高分辨率边界（勺把连续、两腿分离）

3. **Attention Fusion**
   - 融合粗定位和精细边界
   - 端到端训练，多任务Loss优化

本质改进：
- ✅ V2.3: 绕过ViT的信息瓶颈，直接从原图提取边界
- ✅ V2.3: 真实高分辨率（非插值），物理上可表示细线
- ✅ V2.4: Sobel 梯度特征，CNN 天然对边缘敏感 ⭐NEW⭐
- ✅ V2.4: 边缘感知损失，边界预测更锐利 ⭐NEW⭐

继承 V2.1: 边界引导Mask预测 + Hausdorff边界Loss + 自适应Focal Loss
继承V2.0：Sobel边缘检测 + 边界细化后处理
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional
import timm
import numpy as np
import cv2


# ==================== SRM噪声分支 ====================

class SRMConv(nn.Module):
    """SRM (Steganalysis Rich Model) 滤波器 - 提取图像噪声特征"""
    
    def __init__(self):
        super().__init__()
        # 30个SRM滤波器核 (3个基础核 x 不同方向)
        self.srm_kernels = self._get_srm_kernels()
        
        # 固定SRM滤波器权重
        self.srm_conv = nn.Conv2d(3, 30, kernel_size=5, padding=2, bias=False)
        self.srm_conv.weight.data = self.srm_kernels
        self.srm_conv.weight.requires_grad = False
        
        # 噪声特征编码器
        self.noise_encoder = nn.Sequential(
            nn.Conv2d(30, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
    
    def _get_srm_kernels(self) -> torch.Tensor:
        """生成30个SRM滤波器核"""
        # 基础SRM滤波器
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
        
        # 为每个RGB通道创建滤波器
        kernels = []
        for f in [filter1, filter2, filter3]:
            for _ in range(10):  # 每个基础滤波器10个变体
                # 添加随机旋转变体
                k = np.rot90(f, k=np.random.randint(4))
                if np.random.rand() > 0.5:
                    k = np.fliplr(k)
                kernel = np.stack([k, k, k], axis=0)  # (3, 5, 5)
                kernels.append(kernel)
        
        kernels = np.stack(kernels, axis=0)  # (30, 3, 5, 5)
        return torch.from_numpy(kernels).float()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入图像 (B, 3, H, W)
        Returns:
            noise_feat: 噪声特征 (B, 64, H, W)
        """
        noise = self.srm_conv(x)
        noise_feat = self.noise_encoder(noise)
        return noise_feat


class NoiseBranch(nn.Module):
    """噪声分支 - 提取并处理噪声特征"""
    
    def __init__(self, out_channels: int = 192):
        super().__init__()
        self.srm = SRMConv()
        
        # 下采样到与主分支特征相同的尺寸
        self.downsample = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1),  # /2
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, stride=2, padding=1),  # /4
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, out_channels, 3, stride=2, padding=1),  # /8
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, stride=2, padding=1),  # /16
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入图像 (B, 3, 448, 448)
        Returns:
            noise_feat: 噪声特征 (B, out_channels, 28, 28)
        """
        noise_feat = self.srm(x)  # (B, 64, 448, 448)
        noise_feat = self.downsample(noise_feat)  # (B, out_channels, 28, 28)
        return noise_feat


# ==================== 注意力模块 ====================

class ForgeryAwareAttention(nn.Module):
    """篡改感知注意力模块"""
    
    def __init__(self, channels: int):
        super().__init__()
        
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels, 1),
            nn.Sigmoid()
        )
        
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(channels, channels // 4, 3, padding=1),
            nn.BatchNorm2d(channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, 1, 1),
            nn.Sigmoid()
        )
        
        self.boundary_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ca = self.channel_attention(x)
        x = x * ca
        sa = self.spatial_attention(x)
        x = x * sa
        x = x + self.boundary_conv(x)
        return x


# ==================== V2.6 核心模块：CBAM 注意力机制 ====================

class ChannelAttention(nn.Module):
    """通道注意力：自适应学习哪些特征通道重要（RGB vs Sobel）"""
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # 共享 MLP
        self.fc = nn.Sequential(
            nn.Conv2d(channels, max(channels // reduction, 8), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(channels // reduction, 8), channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # 双路池化：平均特征 + 峰值特征
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        
        # 融合生成通道权重
        attention = self.sigmoid(avg_out + max_out)  # (B, C, 1, 1)
        return attention


class SpatialAttention(nn.Module):
    """空间注意力：自适应学习哪些空间位置重要（边界 vs 内部）"""
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, 
                             padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # 通道维度的统计特征
        avg_out = torch.mean(x, dim=1, keepdim=True)  # (B, 1, H, W)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        
        # 拼接并生成空间权重
        spatial_feat = torch.cat([avg_out, max_out], dim=1)  # (B, 2, H, W)
        attention = self.sigmoid(self.conv(spatial_feat))  # (B, 1, H, W)
        return attention


class CBAM(nn.Module):
    """
    CBAM: Convolutional Block Attention Module
    论文: https://arxiv.org/abs/1807.06521
    
    核心思想：
    1. Channel Attention: 关注"什么特征"重要（RGB? Sobel? 纹理? 边缘?）
    2. Spatial Attention: 关注"哪个位置"重要（边界? 内部? 背景?）
    
    优势：
    - 自适应特征选择（解决纹理 vs 边界权衡）
    - 空间定位增强（解决细长部分检测）
    - 轻量级（参数少，速度快）
    """
    def __init__(self, channels: int, reduction: int = 16, spatial_kernel: int = 7):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(spatial_kernel)
    
    def forward(self, x):
        # 先通道注意力（选择重要特征）
        ca = self.channel_attention(x)
        x = x * ca
        
        # 再空间注意力（聚焦重要位置）
        sa = self.spatial_attention(x)
        x = x * sa
        
        return x


# ==================== V2.6 核心模块：多尺度边缘增强 ====================

class MultiScaleEdgeEnhance(nn.Module):
    """
    多尺度边缘增强模块
    
    问题：细长部分和低对比度区域难以检测
    原因：
    1. 单一尺度卷积核（3x3）感受野有限
    2. 细长部分需要不同方向的感受野
    3. 低对比度需要多尺度聚合增强
    
    解决方案：空洞卷积金字塔 (Atrous Spatial Pyramid Pooling)
    """
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        
        # 多尺度分支（不同空洞率）
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 4, 1, bias=False),
            nn.BatchNorm2d(out_channels // 4),
            nn.ReLU(inplace=True)
        )
        
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 4, 3, padding=6, dilation=6, bias=False),
            nn.BatchNorm2d(out_channels // 4),
            nn.ReLU(inplace=True)
        )
        
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 4, 3, padding=12, dilation=12, bias=False),
            nn.BatchNorm2d(out_channels // 4),
            nn.ReLU(inplace=True)
        )
        
        self.branch4 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 4, 3, padding=18, dilation=18, bias=False),
            nn.BatchNorm2d(out_channels // 4),
            nn.ReLU(inplace=True)
        )
        
        # 全局池化分支（捕获全局上下文）
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels // 4, 1, bias=False),
            nn.BatchNorm2d(out_channels // 4),
            nn.ReLU(inplace=True)
        )
        
        # 融合
        self.conv_cat = nn.Sequential(
            nn.Conv2d(out_channels + out_channels // 4, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        size = x.size()[2:]
        
        # 多尺度特征提取
        feat1 = self.branch1(x)
        feat2 = self.branch2(x)
        feat3 = self.branch3(x)
        feat4 = self.branch4(x)
        feat_global = F.interpolate(self.global_pool(x), size=size, 
                                    mode='bilinear', align_corners=False)
        
        # 拼接并融合
        feat_cat = torch.cat([feat1, feat2, feat3, feat4, feat_global], dim=1)
        out = self.conv_cat(feat_cat)
        
        return out


# ==================== V2.6 核心模块：Two-Stage 高分辨率边界检测 ====================

class HighResBoundaryBranch(nn.Module):
    """
    V2.4 优化：Sobel 梯度增强的边界检测 ⭐⭐⭐⭐⭐
    
    核心改进：
    - V2.3: 从原始图像提取高分辨率边界（绕过 ViT 瓶颈）
    - V2.4: 添加 Sobel 梯度特征，输入从 3 通道扩展到 4 通道
    
    为什么需要梯度？
    - 纯 RGB CNN 对平滑区域的微小梯度变化不敏感
    - Sobel 算子直接计算梯度幅值，放大边缘信号
    - 梯度图天然对边界敏感，CNN 学习更容易收敛到尖锐边界
    
    架构：轻量级 CNN + 梯度增强 + 注意力门控
    """
    
    def __init__(self):
        super().__init__()
        
        # Sobel 算子（固定参数，不可学习）
        # X 方向梯度核
        sobel_x = torch.tensor([
            [-1., 0., 1.],
            [-2., 0., 2.],
            [-1., 0., 1.]
        ], dtype=torch.float32).view(1, 1, 3, 3)
        
        # Y 方向梯度核
        sobel_y = torch.tensor([
            [-1., -2., -1.],
            [ 0.,  0.,  0.],
            [ 1.,  2.,  1.]
        ], dtype=torch.float32).view(1, 1, 3, 3)
        
        # 注册为 buffer（不参与梯度更新，但会随模型移动设备）
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)
        
        # V2.6 升级：高分辨率特征提取 + CBAM 注意力
        # 输入通道从 3 改为 4（RGB + Gradient）
        self.conv1 = nn.Sequential(
            nn.Conv2d(4, 32, 3, padding=1, stride=1),   # 448×448，输入 4 通道
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            CBAM(32)  # V2.6: 添加注意力机制
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1, stride=1),  # 448×448
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            CBAM(64)  # V2.6: 添加注意力机制
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1, stride=2), # 224×224
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            CBAM(128)  # V2.6: 添加注意力机制
        )
        
        # V2.6: 多尺度边缘增强（解决细长部分和低对比度）
        self.multiscale_enhance = MultiScaleEdgeEnhance(128, 256)
        
        self.conv4 = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1, stride=2), # 112×112
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            CBAM(256)  # V2.6: 添加注意力机制
        )
        
        # 注意力门控（用粗mask引导特征提取）
        self.attention_gate_early = nn.Sequential(
            nn.Conv2d(1, 32, 1),  # 粗mask → attention weights
            nn.Sigmoid()
        )
        
        self.attention_gate_mid = nn.Sequential(
            nn.Conv2d(1, 64, 1),
            nn.Sigmoid()
        )
        
        # 边界检测头（从112×112上采样到448×448）
        self.boundary_head = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 224
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 448
            nn.Conv2d(64, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid()
        )
    
    def forward(self, image: torch.Tensor, attention_map: torch.Tensor) -> torch.Tensor:
        """
        Args:
            image: (B, 3, 448, 448) 原始输入图像
            attention_map: (B, 1, 448, 448) 粗mask，作为注意力引导
        
        Returns:
            boundary: (B, 1, 448, 448) 高分辨率边界预测
        """
        # V2.4: 计算 Sobel 梯度特征
        # 1. 转灰度图（使用标准权重）
        gray = 0.299 * image[:, 0:1, :, :] + \
               0.587 * image[:, 1:2, :, :] + \
               0.114 * image[:, 2:3, :, :]  # (B, 1, 448, 448)
        
        # 2. 应用 Sobel 算子
        grad_x = F.conv2d(gray, self.sobel_x, padding=1)  # X 方向梯度
        grad_y = F.conv2d(gray, self.sobel_y, padding=1)  # Y 方向梯度
        
        # 3. 计算梯度幅值
        gradient_magnitude = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-6)  # (B, 1, 448, 448)
        
        # 4. 向量化归一化（逐样本，避免 for 循环）
        # Reshape to (B, -1) for min/max per sample
        B, C, H, W = gradient_magnitude.shape
        gm_flat = gradient_magnitude.view(B, -1)  # (B, H*W)
        gm_min = gm_flat.min(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
        gm_max = gm_flat.max(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
        # 防止除零和全0梯度
        gradient_magnitude = (gradient_magnitude - gm_min) / (gm_max - gm_min + 1e-6).clamp(min=1e-6)
        
        # 5. 拼接 RGB 和梯度特征
        x_enhanced = torch.cat([image, gradient_magnitude], dim=1)  # (B, 4, 448, 448)
        
        # Stage 1: 早期高分辨率特征提取（输入现在是 4 通道）
        x = self.conv1(x_enhanced)  # (B, 32, 448, 448)
        
        # V2.5 关键修复：移除 attention 门控，让 CNN 分支独立判断！
        # 问题根源：
        # - 用 DINO 的 attention_map 门控 CNN 输入会导致：
        #   1. 缝隙处：DINO 认为是篡改（值=1），CNN 无法纠正
        #   2. 细线断裂：DINO 认为是背景（值=0），x*0=0，CNN 根本看不到！
        # 解决方案：
        # - CNN 必须拥有完全独立的视野，看完整原图
        # - 自主提取边界特征，不受 DINO 错误的干扰
        # - 在融合阶段再与 DINO 结果结合
        
        # Stage 2: 继续提取特征
        x = self.conv2(x)  # (B, 64, 448, 448)
        
        # 第二层软门控（可选，保持一致性）
        attention_mid = self.attention_gate_mid(attention_map)
        x = x * (0.5 + 0.5 * attention_mid)
        
        # Stage 3: 下采样（但仍保留比ViT更高的分辨率）
        x = self.conv3(x)  # (B, 128, 224, 224)
        
        # V2.6: 多尺度边缘增强（解决细长部分和低对比度）
        x = self.multiscale_enhance(x)  # (B, 256, 224, 224)
        
        x = self.conv4(x)  # (B, 256, 112, 112)
        
        # Stage 4: 边界预测（上采样回448×448）
        boundary = self.boundary_head(x)  # (B, 1, 448, 448)
        
        return boundary


class AttentionFusion(nn.Module):
    """
    V2.6 注意力融合模块（升级版）
    
    融合：
    1. coarse_mask: 粗定位（DINO 语义理解）
    2. fine_boundary: 精细边界（CNN 高分辨率特征）
    
    V2.6 升级：
    - 添加 CBAM 注意力机制
    - 分别提取各自特征再融合（而非直接拼接）
    - 更强的跨模态特征交互
    """
    
    def __init__(self):
        super().__init__()
        
        # V2.6: 独立特征提取（带 CBAM）
        self.coarse_encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            CBAM(32)  # 自适应选择语义特征
        )
        
        self.boundary_encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            CBAM(32)  # 自适应选择边界特征
        )
        
        # V2.6: 融合网络（带 CBAM）
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),  # 拼接后 64 通道
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            CBAM(64),  # 融合后注意力
            
            nn.Conv2d(64, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid()
        )
        
        # 可学习的融合权重
        self.coarse_weight = nn.Parameter(torch.tensor(0.4))
        self.fine_weight = nn.Parameter(torch.tensor(0.6))
    
    def forward(self, coarse_mask: torch.Tensor, fine_boundary: torch.Tensor) -> torch.Tensor:
        """
        Args:
            coarse_mask: (B, 1, 448, 448) 粗定位（DINO 语义区域）
            fine_boundary: (B, 1, 448, 448) 精细边界（CNN 边缘强度）
        
        Returns:
            final_mask: (B, 1, 448, 448) 融合结果
        """
        # V2.6 改进：带注意力机制的跨模态融合
        # 
        # 核心思想：
        # 1. 各自提取特征（带 CBAM）→ 自适应选择重要信息
        # 2. 拼接后融合（带 CBAM）→ 自适应融合策略
        # 3. 显式约束 → 确保 DINO 语义主导
        
        # Step 1: 独立特征提取（各自带注意力）
        coarse_feat = self.coarse_encoder(coarse_mask)    # (B, 32, 448, 448)
        boundary_feat = self.boundary_encoder(fine_boundary)  # (B, 32, 448, 448)
        
        # Step 2: 拼接并融合（带注意力）
        concat = torch.cat([coarse_feat, boundary_feat], dim=1)  # (B, 64, 448, 448)
        fused = self.fusion_conv(concat)  # (B, 1, 448, 448)
        
        # Step 3: 门控边界增强（显式约束）
        # boundary 只在 coarse_mask 认为是前景的区域起作用
        gated_boundary = coarse_mask * fine_boundary
        boundary_refined = coarse_mask + 0.3 * gated_boundary
        boundary_refined = torch.clamp(boundary_refined, 0.0, 1.0)
        
        # Step 4: 组合策略
        # 70% 可学习（CBAM 自适应）+ 30% 显式约束（DINO 主导）
        final_mask = 0.7 * fused + 0.3 * boundary_refined
        
        # 双保险：确保输出在 [0, 1] 范围
        final_mask = torch.clamp(final_mask, 0.0, 1.0)
        
        return final_mask


class CrossModalAttention(nn.Module):
    """跨模态注意力 - 融合RGB特征和噪声特征"""
    
    def __init__(self, channels: int):
        super().__init__()
        self.query = nn.Conv2d(channels, channels // 4, 1)
        self.key = nn.Conv2d(channels, channels // 4, 1)
        self.value = nn.Conv2d(channels, channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))
    
    def forward(self, rgb_feat: torch.Tensor, noise_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            rgb_feat: RGB特征 (B, C, H, W)
            noise_feat: 噪声特征 (B, C, H, W)
        Returns:
            fused: 融合特征 (B, C, H, W)
        """
        B, C, H, W = rgb_feat.shape
        
        q = self.query(rgb_feat).view(B, -1, H * W).permute(0, 2, 1)  # (B, HW, C/4)
        k = self.key(noise_feat).view(B, -1, H * W)  # (B, C/4, HW)
        v = self.value(noise_feat).view(B, -1, H * W)  # (B, C, HW)
        
        attn = torch.bmm(q, k)  # (B, HW, HW)
        attn = F.softmax(attn / (C // 4) ** 0.5, dim=-1)
        
        out = torch.bmm(v, attn.permute(0, 2, 1))  # (B, C, HW)
        out = out.view(B, C, H, W)
        
        return rgb_feat + self.gamma * out


# ==================== 多尺度边界检测分支（V2.2 核心创新）====================

class MultiScaleBoundaryBranch(nn.Module):
    """
    V2.2 多尺度边界检测分支 - 根本解决细节丢失问题
    
    核心思想：
    - 在多个分辨率（112×112, 56×56, 28×28）提取边界
    - 高分辨率捕捉细线和拓扑（勺把连续、两腿空隙）
    - 多尺度融合兼顾细节和语义
    
    输入：ViT 多层特征（上采样后）
    - layer_early_112: (B, 768, 112, 112) - 早期层，细节丰富
    - layer_mid_56:    (B, 768, 56, 56)   - 中期层，语义平衡
    - layer_deep:      (B, 768, 28, 28)   - 深层，高层语义
    
    输出：(B, 1, 112, 112) 融合边界预测
    """
    
    def __init__(self):
        super().__init__()
        
        # 高分辨率边界检测头（112×112，捕捉细节）
        self.boundary_head_high = nn.Sequential(
            nn.Conv2d(768, 64, 3, padding=1),  # 修正：ViT所有层都是768维
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid()
        )
        
        # 中分辨率边界检测头（56×56，平衡细节和语义）
        self.boundary_head_mid = nn.Sequential(
            nn.Conv2d(768, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid()
        )
        
        # 低分辨率边界检测头（28×28，高层语义）
        self.boundary_head_low = nn.Sequential(
            nn.Conv2d(768, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid()
        )
        
        # 边界融合模块（注意力加权）
        self.boundary_fusion = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),  # 3通道边界输入
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 8, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 1, 1),
            nn.Sigmoid()
        )
        
        # 边界特征投影（用于融合到主干）
        self.boundary_proj = nn.Sequential(
            nn.Conv2d(64, 192, 1),  # 投影到768//4=192维
            nn.ReLU(inplace=True)
        )
        
        # 边界特征编码器（用于投影）
        self.boundary_encoder = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),  # 3通道边界 -> 64维特征
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, feat_dict: dict) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            feat_dict: {
                'layer_early_112': (B, 768, 112, 112),
                'layer_mid_56': (B, 768, 56, 56),
                'layer_deep': (B, 768, 28, 28)
            }
        
        Returns:
            boundary_pred: (B, 1, 112, 112) 融合边界预测
            boundary_feat: (B, 192, 112, 112) 边界特征（用于融合到主干）
        """
        # 在各个尺度检测边界
        boundary_high = self.boundary_head_high(feat_dict['layer_early_112'])   # (B, 1, 112, 112)
        boundary_mid = self.boundary_head_mid(feat_dict['layer_mid_56'])        # (B, 1, 56, 56)
        boundary_low = self.boundary_head_low(feat_dict['layer_deep'])          # (B, 1, 28, 28)
        
        # 上采样到统一尺度 (112×112)
        boundary_mid_up = F.interpolate(boundary_mid, size=112, mode='bilinear', align_corners=False)
        boundary_low_up = F.interpolate(boundary_low, size=112, mode='bilinear', align_corners=False)
        
        # 融合三个尺度的边界（高分辨率主导细节）
        boundary_stack = torch.cat([boundary_high, boundary_mid_up, boundary_low_up], dim=1)  # (B, 3, 112, 112)
        boundary_fused = self.boundary_fusion(boundary_stack)  # (B, 1, 112, 112)
        
        # 编码边界特征用于融合
        boundary_encoded = self.boundary_encoder(boundary_stack)  # (B, 64, 112, 112)
        boundary_feat = self.boundary_proj(boundary_encoded)      # (B, 192, 112, 112)
        
        return boundary_fused, boundary_feat


# ==================== 边界检测分支（V2.0 增强版：Sobel算子）====================

class BoundaryDetectionBranch(nn.Module):
    """边界检测辅助分支 - V2.0 增强版
    
    改进：
    1. 引入 Sobel 边缘检测算子（固定权重）
    2. 减少卷积层数，避免过度平滑
    3. 去除 BatchNorm，保留边界细节
    4. 使用 1x1 卷积保持分辨率
    """
    
    def __init__(self, in_channels: int = 768):
        super().__init__()
        
        # Sobel 边缘检测算子（固定权重，不参与训练）
        # Sobel X: 检测水平边缘 - 形状 (1, 1, 3, 3)
        sobel_x = torch.tensor([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        self.register_buffer('sobel_x', sobel_x)
        
        # Sobel Y: 检测垂直边缘 - 形状 (1, 1, 3, 3)
        sobel_y = torch.tensor([
            [-1, -2, -1],
            [ 0,  0,  0],
            [ 1,  2,  1]
        ], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        self.register_buffer('sobel_y', sobel_y)
        
        # Laplacian: 检测各方向边缘 - 形状 (1, 1, 3, 3)
        laplacian = torch.tensor([
            [ 0, -1,  0],
            [-1,  4, -1],
            [ 0, -1,  0]
        ], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        self.register_buffer('laplacian', laplacian)
        
        # 特征投影层（1x1卷积，保留细节）
        self.edge_conv = nn.Conv2d(in_channels, 64, 1)
        
        # 边界编码器（减少层数，避免平滑）
        # 输入: 64 (edge_feat) + 3 (Sobel_X, Sobel_Y, Laplacian) = 67 通道
        self.boundary_encoder = nn.Sequential(
            nn.Conv2d(67, 128, 3, padding=1),
            nn.ReLU(inplace=True),  # 去掉 BatchNorm
            nn.Conv2d(128, 64, 1),  # 使用 1x1 卷积
            nn.ReLU(inplace=True),
        )
        
        # 边界预测头（简化，避免过度平滑）
        self.boundary_head = nn.Sequential(
            nn.Conv2d(64, 32, 1),  # 1x1 卷积
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid()
        )
        
        # 边界特征投影（用于融合到主干）
        self.boundary_proj = nn.Sequential(
            nn.Conv2d(64, in_channels // 4, 1),
            nn.ReLU(inplace=True)
        )
    
    def _apply_sobel(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """应用 Sobel 和 Laplacian 边缘检测
        
        Args:
            x: 输入特征 (B, C, H, W)
        Returns:
            sobel_x_map, sobel_y_map, laplacian_map: 每个都是 (B, 1, H, W)
        """
        B, C, H, W = x.shape
        
        # 对每个通道应用 Sobel X
        sobel_x_kernel = self.sobel_x.repeat(C, 1, 1, 1)  # (C, 1, 3, 3)
        sobel_x_out = F.conv2d(x, sobel_x_kernel, padding=1, groups=C)  # (B, C, H, W)
        sobel_x_map = sobel_x_out.abs().mean(dim=1, keepdim=True)  # (B, 1, H, W)
        
        # 对每个通道应用 Sobel Y
        sobel_y_kernel = self.sobel_y.repeat(C, 1, 1, 1)
        sobel_y_out = F.conv2d(x, sobel_y_kernel, padding=1, groups=C)
        sobel_y_map = sobel_y_out.abs().mean(dim=1, keepdim=True)
        
        # 对每个通道应用 Laplacian
        laplacian_kernel = self.laplacian.repeat(C, 1, 1, 1)
        laplacian_out = F.conv2d(x, laplacian_kernel, padding=1, groups=C)
        laplacian_map = laplacian_out.abs().mean(dim=1, keepdim=True)
        
        return sobel_x_map, sobel_y_map, laplacian_map
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: 输入特征 (B, in_channels, H, W)
        Returns:
            boundary_pred: 边界预测 (B, 1, H, W)
            boundary_proj: 边界特征投影 (B, in_channels//4, H, W)
        """
        # 1. 特征投影
        edge_feat = self.edge_conv(x)  # (B, 64, H, W)
        
        # 2. 应用 Sobel 边缘检测
        sobel_x_map, sobel_y_map, laplacian_map = self._apply_sobel(edge_feat)
        
        # 3. 融合原始特征和边缘特征
        combined = torch.cat([
            edge_feat,      # (B, 64, H, W)
            sobel_x_map,    # (B, 1, H, W)
            sobel_y_map,    # (B, 1, H, W)
            laplacian_map   # (B, 1, H, W)
        ], dim=1)  # (B, 67, H, W)
        
        # 4. 边界编码
        boundary_feat = self.boundary_encoder(combined)  # (B, 64, H, W)
        
        # 5. 边界预测
        boundary_pred = self.boundary_head(boundary_feat)  # (B, 1, H, W)
        
        # 6. 边界特征投影（用于融合）
        boundary_proj = self.boundary_proj(boundary_feat)  # (B, in_channels//4, H, W)
        
        return boundary_pred, boundary_proj


# ==================== 特征投影头（对比学习） ====================

class ProjectionHead(nn.Module):
    """对比学习投影头"""
    
    def __init__(self, in_channels: int, proj_dim: int = 128):
        super().__init__()
        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, proj_dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(x), dim=-1)



# ==================== 解码器 ====================

class FeaturePyramidDecoderWithNoise(nn.Module):
    """带噪声分支的特征金字塔解码器"""
    
    def __init__(self, in_channels: int = 768, noise_channels: int = 192, out_channels: int = 1, dropout: float = 0.1):
        super().__init__()
        
        self.dropout = nn.Dropout2d(dropout)  # 空间Dropout
        
        # RGB特征融合层
        self.rgb_fusion = nn.Sequential(
            nn.Conv2d(in_channels * 3, in_channels, 1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        
        # 噪声特征投影
        self.noise_proj = nn.Sequential(
            nn.Conv2d(noise_channels, in_channels, 1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        
        # 跨模态注意力融合
        self.cross_attn = CrossModalAttention(in_channels)
        
        # V2.2: 使用多尺度边界检测分支
        self.boundary_branch = MultiScaleBoundaryBranch()
        
        # V2.2: 边界特征融合层（输入从192维边界特征）
        # 边界特征在112×112，需要下采样到28×28与主分支融合
        self.boundary_fusion = nn.Conv2d(in_channels + 192, in_channels, 1)
        
        # 渐进式上采样: 28 -> 56 -> 112 -> 224 -> 448
        self.up1 = self._make_upsample_block(in_channels, 384, dropout)
        self.up2 = self._make_upsample_block(384, 192, dropout)
        self.up3 = self._make_upsample_block(192, 96, dropout)
        self.up4 = self._make_upsample_block(96, 48, dropout)
        
        # 注意力模块
        self.attention1 = ForgeryAwareAttention(192)
        self.attention2 = ForgeryAwareAttention(96)
        
        # 主输出头（V2.1：接受48+1=49通道，包含边界引导信息）
        self.output_head = nn.Sequential(
            nn.Conv2d(49, 32, 3, padding=1),  # 49 = 48 (features) + 1 (boundary guidance)
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(32, out_channels, 1),
            nn.Sigmoid()
        )
        
        # 对比学习投影头
        self.proj_head = ProjectionHead(in_channels, proj_dim=128)
    
    def _make_upsample_block(self, in_ch: int, out_ch: int, dropout: float = 0.1) -> nn.Module:
        return nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, rgb_features: List[torch.Tensor], noise_feat: torch.Tensor, 
                feat_dict: Optional[dict] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        V2.2: 支持多尺度边界检测
        
        Args:
            rgb_features: [shallow, middle, deep] RGB特征列表 (28×28)
            noise_feat: 噪声特征 (B, noise_channels, 28, 28)
            feat_dict: V2.2 多尺度特征字典 {
                'layer_9': (B, 384, 112, 112),
                'layer_18': (B, 768, 56, 56),
                'layer_24': (B, 768, 28, 28)
            }
        
        Returns:
            mask_pred: 篡改区域预测 (B, 1, 448, 448)
            boundary_pred: 边界预测 (B, 1, 112, 112) - V2.2: 高分辨率边界
            proj_feat: 对比学习特征 (B, 128)
        """
        # 融合多尺度RGB特征
        x = torch.cat(rgb_features, dim=1)
        x = self.rgb_fusion(x)  # (B, 768, 28, 28)
        x = self.dropout(x)  # Dropout正则化
        
        # 噪声特征投影并融合
        noise_proj = self.noise_proj(noise_feat)  # (B, 768, 28, 28)
        x = self.cross_attn(x, noise_proj)  # 跨模态注意力融合
        
        # 对比学习特征（在融合后提取）
        proj_feat = self.proj_head(x)
        
        # V2.2: 多尺度边界检测
        if feat_dict is not None:
            boundary_pred_112, boundary_feat_112 = self.boundary_branch(feat_dict)
            # boundary_pred_112: (B, 1, 112, 112)
            # boundary_feat_112: (B, 192, 112, 112)
            
            # 下采样边界特征到28×28与主分支融合
            boundary_feat_28 = F.adaptive_avg_pool2d(boundary_feat_112, (28, 28))  # (B, 192, 28, 28)
        else:
            # 降级为单尺度（兼容性）
            raise ValueError("V2.2 requires feat_dict with multi-scale features")
        
        # 融合边界特征到主分支
        x = torch.cat([x, boundary_feat_28], dim=1)  # (B, 768+192, 28, 28)
        x = self.boundary_fusion(x)  # (B, 768, 28, 28)
        
        # 渐进式上采样
        x = self.up1(x)  # 56x56
        x = self.up2(x)  # 112x112
        x = self.attention1(x)
        x = self.up3(x)  # 224x224
        x = self.attention2(x)
        x = self.up4(x)  # 448x448
        
        # V2.2 增强：高分辨率边界引导的Mask预测
        # 上采样112×112边界到448×448（保留更多细节）
        boundary_pred_448 = F.interpolate(boundary_pred_112, size=(448, 448), 
                                          mode='bilinear', align_corners=False)
        
        # 使用边界信息引导mask预测（停止梯度，只作为引导信号）
        boundary_guidance = boundary_pred_448.detach()  # 停止梯度回传
        guided_features = torch.cat([x, boundary_guidance], dim=1)  # (B, 48+1, 448, 448)
        
        # 适应新的输入通道数（48+1=49）
        mask_pred = self.output_head(guided_features)
        
        # V2.2: 返回112×112边界（用于Loss计算时的高分辨率监督）
        return mask_pred, boundary_pred_448, proj_feat


# ==================== 主模型 ====================

class DINOv3ForgeryDetectorV2(nn.Module):
    """基于DINOv3的篡改检测模型 V1.1
    
    特性：
    - DINOv3骨干网络提取RGB特征
    - SRM噪声分支提取篡改痕迹
    - 跨模态注意力融合
    - 边界检测辅助分支
    - 对比学习增强特征区分度
    """
    
    def __init__(
        self,
        backbone_name: str = 'timm/vit_base_patch16_dinov3.lvd1689m',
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
        except Exception:
            print(f"加载 {backbone_name} 失败，尝试使用 timm/vit_base_patch16_dinov3.lvd1689m")
            self.backbone = timm.create_model(
                'timm/vit_base_patch16_dinov3.lvd1689m',
                pretrained=True,
                img_size=img_size,
                num_classes=0
            )
        
        self.embed_dim = self.backbone.embed_dim
        
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # 噪声分支
        self.noise_branch = NoiseBranch(out_channels=192)
        
        # Stage 1: 粗定位解码器（带噪声融合）
        self.coarse_decoder = FeaturePyramidDecoderWithNoise(
            in_channels=self.embed_dim,
            noise_channels=192,
            out_channels=1
        )
        
        # V2.3: Stage 2 高分辨率边界分支
        self.high_res_boundary = HighResBoundaryBranch()
        
        # V2.3: 注意力融合模块
        self.attention_fusion = AttentionFusion()
        
        self.patch_size = self.backbone.patch_embed.patch_size[0]
        self.num_patches = (img_size // self.patch_size) ** 2
        self.feature_size = img_size // self.patch_size
        
        self.features = {}
        self._register_hooks()
    
    def _register_hooks(self):
        """V2.2: 注册多层特征提取钩子"""
        blocks = self.backbone.blocks
        num_blocks = len(blocks)
        
        # DINOv3 ViT-Base 只有 12 个 blocks (0-11)
        # 调整索引以适应实际 blocks 数量
        if num_blocks >= 12:
            # 标准 ViT-Base: 12 blocks
            self.layer_early_idx = 3    # Block 3: 早期层，细节丰富
            self.layer_mid_idx = 7      # Block 7: 中期层，平衡语义
            self.layer_deep_idx = 11    # Block 11: 最后一层，高层语义
        else:
            # 降级为均匀分布
            self.layer_early_idx = num_blocks // 3
            self.layer_mid_idx = 2 * num_blocks // 3
            self.layer_deep_idx = num_blocks - 1
        
        def get_hook(name):
            def hook(module, input, output):
                self.features[name] = output
            return hook
        
        blocks[self.layer_early_idx].register_forward_hook(get_hook('layer_early'))
        blocks[self.layer_mid_idx].register_forward_hook(get_hook('layer_mid'))
        blocks[self.layer_deep_idx].register_forward_hook(get_hook('layer_deep'))
    
    def extract_multi_scale_features(self, x: torch.Tensor) -> dict:
        """
        V2.2: 提取多层特征（ViT架构所有层输出相同分辨率28×28）
        
        策略：通过上采样创建多尺度特征
        
        Returns:
            feat_dict: {
                'layer_early': (B, 768, 28, 28),  # Block 3 特征
                'layer_mid': (B, 768, 28, 28),    # Block 7 特征
                'layer_deep': (B, 768, 28, 28),   # Block 11 特征
                'layer_early_112': (B, 768, 112, 112),  # 上采样到112×112
                'layer_mid_56': (B, 768, 56, 56),       # 上采样到56×56
                'deep_for_decoder': [early, mid, deep]  # 用于decoder主分支
            }
        """
        B = x.shape[0]
        self.features = {}
        _ = self.backbone.forward_features(x)
        
        feat_dict = {}
        expected_patches = self.feature_size * self.feature_size  # 28*28 = 784
        
        # 处理早期层特征 (Block 3)
        feat_early = self.features['layer_early']
        if feat_early.dim() == 3:
            if feat_early.shape[1] == expected_patches + 1:
                feat_early = feat_early[:, 1:, :]  # 移除 class token
            elif feat_early.shape[1] != expected_patches:
                feat_early = feat_early[:, -expected_patches:, :]
            
            # Reshape: (B, 768, 28, 28)
            feat_early = feat_early.transpose(1, 2).reshape(B, self.embed_dim, 28, 28)
        
        # 处理中期层特征 (Block 7)
        feat_mid = self.features['layer_mid']
        if feat_mid.dim() == 3:
            if feat_mid.shape[1] == expected_patches + 1:
                feat_mid = feat_mid[:, 1:, :]
            elif feat_mid.shape[1] != expected_patches:
                feat_mid = feat_mid[:, -expected_patches:, :]
            
            # Reshape: (B, 768, 28, 28)
            feat_mid = feat_mid.transpose(1, 2).reshape(B, self.embed_dim, 28, 28)
        
        # 处理深层特征 (Block 11/最后一层)
        feat_deep = self.features['layer_deep']
        if feat_deep.dim() == 3:
            if feat_deep.shape[1] == expected_patches + 1:
                feat_deep = feat_deep[:, 1:, :]
            elif feat_deep.shape[1] != expected_patches:
                feat_deep = feat_deep[:, -expected_patches:, :]
            
            # Reshape: (B, 768, 28, 28)
            feat_deep = feat_deep.transpose(1, 2).reshape(B, self.embed_dim, 28, 28)
        
        # 保存原始28×28特征
        feat_dict['layer_early'] = feat_early
        feat_dict['layer_mid'] = feat_mid
        feat_dict['layer_deep'] = feat_deep
        
        # V2.2: 上采样早期层特征到更高分辨率（模拟多尺度）
        # 早期层包含更多细节，上采样后用于高分辨率边界检测
        feat_dict['layer_early_112'] = F.interpolate(
            feat_early, size=112, mode='bilinear', align_corners=False
        )  # (B, 768, 112, 112)
        
        feat_dict['layer_mid_56'] = F.interpolate(
            feat_mid, size=56, mode='bilinear', align_corners=False
        )  # (B, 768, 56, 56)
        
        # 为decoder保留原有格式
        feat_dict['deep_for_decoder'] = [feat_early, feat_mid, feat_deep]
        
        return feat_dict
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        V2.3 前向传播 - Two-Stage 端到端高分辨率边界检测
        
        Args:
            x: 输入图像 (B, 3, 448, 448)
        
        Returns:
            final_mask: 最终融合预测 (B, 1, 448, 448)
            coarse_mask: Stage 1 粗定位 (B, 1, 448, 448)
            fine_boundary: Stage 2 精细边界 (B, 1, 448, 448)
            proj_feat: 对比学习特征 (B, 128)
        """
        # Stage 1: 粗定位（ViT全图语义理解）
        # 提取多层特征
        feat_dict = self.extract_multi_scale_features(x)
        
        # 噪声特征
        noise_feat = self.noise_branch(x)
        
        # 粗定位解码
        coarse_mask, _, proj_feat = self.coarse_decoder(
            feat_dict['deep_for_decoder'],  # 主分支特征
            noise_feat,                      # 噪声特征
            feat_dict                        # 多尺度特征字典
        )
        # coarse_mask: (B, 1, 448, 448) 粗定位结果
        
        # Stage 2: 精细边界（从原始图像直接提取）
        # 使用 coarse_mask 作为注意力引导
        fine_boundary = self.high_res_boundary(
            image=x,                    # 原始 448×448 图像
            attention_map=coarse_mask   # 粗mask作为注意力权重
        )
        # fine_boundary: (B, 1, 448, 448) 高分辨率精细边界
        
        # Stage 3: 注意力融合
        final_mask = self.attention_fusion(coarse_mask, fine_boundary)
        # final_mask: (B, 1, 448, 448) 最终融合结果
        
        return final_mask, coarse_mask, fine_boundary, proj_feat


# ==================== 损失函数 ====================

def dice_loss(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum()
    dice = (2. * intersection + smooth) / (union + smooth)
    return 1 - dice


def extract_boundary_from_mask(mask: torch.Tensor) -> torch.Tensor:
    """
    V2.3 辅助函数：从mask中提取边界
    使用形态学膨胀-腐蚀操作
    
    Args:
        mask: (B, 1, H, W) 二值mask
    
    Returns:
        boundary: (B, 1, H, W) 边界mask
    """
    # 使用膨胀和腐蚀提取边界
    kernel_size = 3
    padding = kernel_size // 2
    
    # 膨胀
    dilated = F.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=padding)
    
    # 腐蚀（使用负的max_pool实现）
    eroded = -F.max_pool2d(-mask, kernel_size=kernel_size, stride=1, padding=padding)
    
    # 边界 = 膨胀 - 腐蚀
    boundary = dilated - eroded
    
    return boundary


def focal_loss(pred: torch.Tensor, target: torch.Tensor, alpha: float = 0.75, gamma: float = 2.0, 
               adaptive_alpha: bool = False) -> torch.Tensor:
    """
    Focal Loss - 解决类别不平衡问题（V2.1增强：自适应alpha）
    对难分类样本（预测概率低的正样本）给予更高权重
    
    Args:
        pred: 预测概率 (B, 1, H, W)
        target: 真值掩码 (B, 1, H, W)
        alpha: 正样本权重（默认值，当adaptive_alpha=False时使用）
        gamma: 聚焦参数，越大越关注难分类样本
        adaptive_alpha: V2.1新增 - 是否根据正负样本比例自适应调整alpha
    """
    eps = 1e-7
    pred = torch.clamp(pred, eps, 1 - eps)
    
    # V2.1: 自适应alpha参数
    if adaptive_alpha:
        # 计算当前batch的正样本比例
        pos_ratio = target.mean()  # [0, 1]
        # 自适应公式：pos_ratio越高，alpha越大（更关注正样本）
        # 范围：[0.25, 0.75]
        alpha = 0.25 + 0.5 * pos_ratio
        # 极端情况处理
        if pos_ratio < 0.05:  # 困难样本：篡改区域<5%
            alpha = 0.80  # 显著提高正样本权重
        elif pos_ratio > 0.95:  # 困难样本：篡改区域>95%
            alpha = 0.20  # 提高负样本权重
    
    # 计算focal weight
    pt = pred * target + (1 - pred) * (1 - target)  # p_t
    focal_weight = (1 - pt) ** gamma
    
    # alpha权重：正样本用alpha，负样本用1-alpha
    alpha_weight = alpha * target + (1 - alpha) * (1 - target)
    
    # BCE
    bce = -target * torch.log(pred) - (1 - target) * torch.log(1 - pred)
    
    # Focal Loss
    loss = alpha_weight * focal_weight * bce
    return loss.mean()


def ce_loss(pred: torch.Tensor, target: torch.Tensor, label_smoothing: float = 0.1) -> torch.Tensor:
    """
    带Label Smoothing的交叉熵损失
    
    Args:
        pred: 预测概率 (B, 1, H, W)
        target: 真值掩码 (B, 1, H, W)
        label_smoothing: 平滑系数，0.1表示标签从0/1变为0.05/0.95
    """
    eps = 1e-7
    pred = torch.clamp(pred, eps, 1 - eps)
    
    # Label Smoothing: 将硬标签软化
    # 0 -> smoothing/2, 1 -> 1 - smoothing/2
    if label_smoothing > 0:
        target = target * (1 - label_smoothing) + label_smoothing / 2
    
    ce = -target * torch.log(pred) - (1 - target) * torch.log(1 - pred)
    return ce.mean()


def hausdorff_distance_loss(pred: torch.Tensor, target: torch.Tensor, alpha: float = 2.0) -> torch.Tensor:
    """
    Hausdorff距离边界Loss（V2.1新增）- 形状感知的边界匹配
    
    使用距离变换近似Hausdorff距离，GPU高效实现
    
    Args:
        pred: 预测边界 (B, 1, H, W)
        target: 真实边界 (B, 1, H, W)
        alpha: 平滑参数，控制对最大距离的敏感度
    
    Returns:
        hausdorff_loss: 标量损失
    """
    B, C, H, W = pred.shape
    
    # 提取边界（阈值化）
    pred_boundary = (pred > 0.5).float()
    target_boundary = (target > 0.5).float()
    
    # 距离变换近似（使用最大池化的多次迭代）
    def distance_transform_approx(binary_mask: torch.Tensor, iterations: int = 5) -> torch.Tensor:
        """近似距离变换：每次迭代膨胀1像素"""
        dist = torch.zeros_like(binary_mask)
        current_mask = binary_mask
        
        for i in range(1, iterations + 1):
            # 膨胀操作（3x3最大池化）
            dilated = F.max_pool2d(current_mask, kernel_size=3, stride=1, padding=1)
            # 新增加的边界像素距离为 i
            new_pixels = (dilated > 0) & (current_mask == 0)
            dist = torch.where(new_pixels, torch.tensor(float(i), device=dist.device), dist)
            current_mask = dilated
        
        return dist
    
    # 计算距离变换
    dist_pred_to_target = distance_transform_approx(target_boundary)  # 预测点到真实边界的距离
    dist_target_to_pred = distance_transform_approx(pred_boundary)    # 真实点到预测边界的距离
    
    # Hausdorff距离：h(A, B) = max_{a in A} min_{b in B} ||a - b||
    # 使用softmax近似max（可微分）
    hausdorff_ab = torch.sum(dist_pred_to_target * pred_boundary, dim=[1, 2, 3]) / (pred_boundary.sum(dim=[1, 2, 3]) + 1e-6)
    hausdorff_ba = torch.sum(dist_target_to_pred * target_boundary, dim=[1, 2, 3]) / (target_boundary.sum(dim=[1, 2, 3]) + 1e-6)
    
    # 双向Hausdorff距离
    hausdorff = torch.maximum(hausdorff_ab, hausdorff_ba).mean()
    
    return hausdorff


def boundary_loss(pred: torch.Tensor, target: torch.Tensor, use_hausdorff: bool = True) -> torch.Tensor:
    """
    边界损失（V2.1增强版）
    
    Args:
        pred: 预测边界 (B, 1, H, W)
        target: 真值掩码 (B, 1, H, W)
        use_hausdorff: 是否使用Hausdorff距离（V2.1新增）
    
    Returns:
        loss: 边界损失
    """
    # 提取真实边界
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                           dtype=torch.float32, device=target.device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                           dtype=torch.float32, device=target.device).view(1, 1, 3, 3)
    
    edge_x = F.conv2d(target, sobel_x, padding=1)
    edge_y = F.conv2d(target, sobel_y, padding=1)
    target_boundary = torch.sqrt(edge_x ** 2 + edge_y ** 2)
    target_boundary = (target_boundary > 0.1).float()
    
    if use_hausdorff:
        # V2.1: 使用Hausdorff距离 + 传统Loss组合
        hausdorff_loss = hausdorff_distance_loss(pred, target_boundary)
        bce = F.binary_cross_entropy(pred, target_boundary)
        d_loss = dice_loss(pred, target_boundary)
        
        # 组合：60% Hausdorff（形状匹配） + 40% 传统Loss（像素准确性）
        return 0.6 * hausdorff_loss + 0.2 * bce + 0.2 * d_loss
    else:
        # 传统方法（保留兼容性）
        bce = F.binary_cross_entropy(pred, target_boundary)
        d_loss = dice_loss(pred, target_boundary)
        return 0.5 * bce + 0.5 * d_loss


def contrastive_loss(proj_feat: torch.Tensor, target: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """
    像素级对比损失 - 让篡改区域和真实区域的特征更可分
    
    Args:
        proj_feat: 投影特征 (B, 128)
        target: 真值掩码 (B, 1, H, W)
        temperature: 温度参数
    """
    B = proj_feat.shape[0]
    if B < 2:
        return torch.tensor(0.0, device=proj_feat.device)
    
    # 计算每个样本的篡改比例作为标签
    forgery_ratio = target.view(B, -1).mean(dim=1)  # (B,)
    
    # 将样本分为高篡改和低篡改两类
    labels = (forgery_ratio > 0.1).float()  # (B,)
    
    # 计算相似度矩阵
    sim_matrix = torch.mm(proj_feat, proj_feat.t()) / temperature  # (B, B)
    
    # 创建正样本掩码（同类样本）
    labels = labels.unsqueeze(1)
    pos_mask = (labels == labels.t()).float()
    neg_mask = 1 - pos_mask
    
    # 移除对角线
    eye = torch.eye(B, device=proj_feat.device)
    pos_mask = pos_mask * (1 - eye)
    neg_mask = neg_mask * (1 - eye)
    
    # 如果没有正样本对，返回0
    if pos_mask.sum() == 0:
        return torch.tensor(0.0, device=proj_feat.device)
    
    # InfoNCE损失
    exp_sim = torch.exp(sim_matrix)
    
    # 正样本相似度
    pos_sim = (exp_sim * pos_mask).sum(dim=1)
    
    # 所有样本相似度（除自己）
    all_sim = (exp_sim * (1 - eye)).sum(dim=1)
    
    # 避免除零
    loss = -torch.log(pos_sim / (all_sim + 1e-8) + 1e-8)
    loss = loss[pos_mask.sum(dim=1) > 0].mean()
    
    return loss if not torch.isnan(loss) else torch.tensor(0.0, device=proj_feat.device)


class AdaptiveLossWeights(nn.Module):
    """自适应损失权重 - 基于不确定性加权"""
    
    def __init__(self, num_losses: int = 4):
        super().__init__()
        # 可学习的log方差参数
        # 动态创建，根据 num_losses 参数
        # V2.4: 显著提高 Boundary Loss 的初始权重（解决边界圆滑问题）
        init_log_vars = torch.zeros(num_losses)
        if num_losses == 6:
            # V2.4 Two-Stage: [Final, Coarse, Fine, Boundary, Contrastive, Consistency]
            # 降低权重，避免训练不稳定
            init_log_vars[2] = -0.7  # Fine boundary 权重 2 倍
            init_log_vars[3] = -1.0  # Boundary loss 权重 2.7 倍
        elif num_losses >= 3:
            init_log_vars[2] = -0.5  # 默认 Boundary Loss 权重更高
        self.log_vars = nn.Parameter(init_log_vars)
    
    def forward(self, losses: List[torch.Tensor]) -> Tuple[torch.Tensor, List[float]]:
        """
        Args:
            losses: 各项损失列表
        Returns:
            total_loss: 加权总损失
            weights: 当前权重列表
        """
        total_loss = 0
        weights = []
        
        for i, loss in enumerate(losses):
            # 权重 = 1 / (2 * exp(log_var))
            # 损失 = loss / (2 * exp(log_var)) + log_var / 2
            precision = torch.exp(-self.log_vars[i])
            total_loss += precision * loss + self.log_vars[i] * 0.5
            weights.append(precision.item())
        
        return total_loss, weights


class CombinedLossWithBoundary(nn.Module):
    """自适应组合损失（V2.3 Two-Stage 版）
    
    V2.3 核心改进：
    - 多任务训练：final_mask + coarse_mask + fine_boundary
    - 端到端优化 Two-Stage 架构
    
    继承 V2.1：
    - 自适应Focal Loss参数
    - Hausdorff距离边界Loss
    - 不确定性加权自动学习各损失的权重
    """
    
    def __init__(self, adaptive: bool = True, use_adaptive_focal: bool = True, 
                 use_hausdorff: bool = True, two_stage: bool = True):
        super().__init__()
        self.adaptive = adaptive
        self.use_adaptive_focal = use_adaptive_focal  # V2.1: 自适应Focal Loss
        self.use_hausdorff = use_hausdorff            # V2.1: Hausdorff边界Loss
        self.two_stage = two_stage                    # V2.3: Two-Stage训练
        
        if adaptive:
            if two_stage:
                # V2.3: 6个损失（Final, Coarse, Fine, Boundary, Contrastive, Consistency）
                self.adaptive_weights = AdaptiveLossWeights(num_losses=6)
            else:
                # 原有：4个损失
                self.adaptive_weights = AdaptiveLossWeights(num_losses=4)
        else:
            # 固定权重
            self.focal_weight = 0.35
            self.dice_weight = 0.35
            self.boundary_weight = 0.2
            self.contrastive_weight = 0.1
    
    def forward(
        self, 
        mask_pred: torch.Tensor, 
        boundary_pred: torch.Tensor,
        proj_feat: torch.Tensor,
        target: torch.Tensor,
        coarse_mask: Optional[torch.Tensor] = None,
        fine_boundary: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, dict]:
        """
        计算组合损失（V2.3 Two-Stage 版）
        
        Args:
            mask_pred: 最终融合预测 (B, 1, H, W) - V2.3 final_mask
            boundary_pred: 边界预测 (B, 1, H, W) - 兼容旧版
            proj_feat: 对比学习特征 (B, 128)
            target: 真值掩码 (B, 1, H, W)
            coarse_mask: V2.3 Stage 1 粗定位 (B, 1, H, W)
            fine_boundary: V2.3 Stage 2 精细边界 (B, 1, H, W)
        
        Returns:
            total_loss: 总损失
            loss_dict: 各项损失的字典
        """
        if self.two_stage and coarse_mask is not None and fine_boundary is not None:
            # V2.3: Two-Stage 多任务训练
            
            # Loss 1: 最终融合mask的主要loss
            loss_final_focal = focal_loss(mask_pred, target, alpha=0.75, gamma=2.0, 
                                         adaptive_alpha=self.use_adaptive_focal)
            loss_final_dice = dice_loss(mask_pred, target)
            
            # Loss 2: 粗定位的辅助loss（帮助Stage 1学习全局语义）
            loss_coarse_focal = focal_loss(coarse_mask, target, alpha=0.75, gamma=2.0,
                                          adaptive_alpha=self.use_adaptive_focal)
            loss_coarse_dice = dice_loss(coarse_mask, target)
            loss_coarse = 0.5 * loss_coarse_focal + 0.5 * loss_coarse_dice
            
            # Loss 3: 精细边界的边界loss（帮助Stage 2学习高分辨率细节）
            target_boundary = extract_boundary_from_mask(target)
            loss_fine = boundary_loss(fine_boundary, target_boundary, use_hausdorff=self.use_hausdorff)
            
            # Loss 4: 一致性loss（确保coarse和fine在篡改区域一致）
            loss_consistency = F.mse_loss(coarse_mask * fine_boundary, mask_pred)
            
            # Loss 5: 对比学习loss
            con_loss = contrastive_loss(proj_feat, target)
            
            # Loss 6: 主要边界loss（用于兼容）
            b_loss = boundary_loss(mask_pred, target, use_hausdorff=self.use_hausdorff)
            
            if self.adaptive:
                # 自适应加权 6 个loss
                losses = [
                    loss_final_focal + loss_final_dice,  # 主要loss
                    loss_coarse,                         # 粗定位辅助
                    loss_fine,                           # 精细边界
                    b_loss,                              # 边界
                    con_loss,                            # 对比学习
                    loss_consistency                     # 一致性
                ]
                total_loss, weights = self.adaptive_weights(losses)
                
                loss_dict = {
                    'final': (loss_final_focal + loss_final_dice).item(),
                    'coarse': loss_coarse.item(),
                    'fine': loss_fine.item(),
                    'boundary': b_loss.item(),
                    'contrastive': con_loss.item(),
                    'consistency': loss_consistency.item(),
                    'total': total_loss.item(),
                    'w_final': weights[0],
                    'w_coarse': weights[1],
                    'w_fine': weights[2],
                    'w_boundary': weights[3],
                    'w_contrastive': weights[4],
                    'w_consistency': weights[5]
                }
            else:
                # 固定权重
                total_loss = (0.4 * (loss_final_focal + loss_final_dice) + 
                             0.2 * loss_coarse + 
                             0.2 * loss_fine + 
                             0.1 * b_loss + 
                             0.05 * con_loss + 
                             0.05 * loss_consistency)
                
                loss_dict = {
                    'final': (loss_final_focal + loss_final_dice).item(),
                    'coarse': loss_coarse.item(),
                    'fine': loss_fine.item(),
                    'boundary': b_loss.item(),
                    'contrastive': con_loss.item(),
                    'consistency': loss_consistency.item(),
                    'total': total_loss.item()
                }
        else:
            # 降级为 V2.1 模式（向后兼容）
            # 1. 自适应Focal Loss
            f_loss = focal_loss(mask_pred, target, alpha=0.75, gamma=2.0, 
                               adaptive_alpha=self.use_adaptive_focal)
            
            # 2. Dice Loss
            d_loss = dice_loss(mask_pred, target)
            
            # 3. Hausdorff边界Loss
            b_loss = boundary_loss(boundary_pred, target, use_hausdorff=self.use_hausdorff)
            
            # 4. 对比学习Loss
            con_loss = contrastive_loss(proj_feat, target)
            
            if self.adaptive:
                # 自适应加权
                losses = [f_loss, d_loss, b_loss, con_loss]
                total_loss, weights = self.adaptive_weights(losses)
                
                loss_dict = {
                    'focal': f_loss.item(),
                    'dice': d_loss.item(),
                    'boundary': b_loss.item(),
                    'contrastive': con_loss.item(),
                    'total': total_loss.item(),
                    'w_focal': weights[0],
                    'w_dice': weights[1],
                    'w_boundary': weights[2],
                    'w_contrastive': weights[3]
                }
            else:
                # 固定权重
                mask_loss = self.focal_weight * f_loss + self.dice_weight * d_loss
                total_loss = mask_loss + self.boundary_weight * b_loss + self.contrastive_weight * con_loss
                
                loss_dict = {
                    'focal': f_loss.item(),
                    'dice': d_loss.item(),
                    'boundary': b_loss.item(),
                    'contrastive': con_loss.item(),
                    'total': total_loss.item()
                }
        
        return total_loss, loss_dict


# ==================== CRF 后处理 ====================

class CRFPostProcessor:
    """
    CRF (条件随机场) 后处理器
    使用全连接CRF优化预测边界，结合图像颜色和空间信息
    """
    
    def __init__(
        self,
        bilateral_weight: float = 10.0,
        bilateral_spatial_sigma: float = 80.0,
        bilateral_color_sigma: float = 13.0,
        gaussian_weight: float = 3.0,
        gaussian_spatial_sigma: float = 3.0,
        iterations: int = 5
    ):
        """
        Args:
            bilateral_weight: 双边滤波权重（考虑颜色和空间）
            bilateral_spatial_sigma: 双边滤波空间标准差
            bilateral_color_sigma: 双边滤波颜色标准差
            gaussian_weight: 高斯滤波权重（仅空间）
            gaussian_spatial_sigma: 高斯滤波空间标准差
            iterations: CRF迭代次数
        """
        self.bilateral_weight = bilateral_weight
        self.bilateral_spatial_sigma = bilateral_spatial_sigma
        self.bilateral_color_sigma = bilateral_color_sigma
        self.gaussian_weight = gaussian_weight
        self.gaussian_spatial_sigma = gaussian_spatial_sigma
        self.iterations = iterations
    
    def __call__(
        self, 
        image: np.ndarray, 
        mask_pred: np.ndarray
    ) -> np.ndarray:
        """
        使用CRF优化预测掩码
        
        Args:
            image: 原始图像 (H, W, 3), uint8, RGB格式
            mask_pred: 预测掩码 (H, W), float32, 范围[0, 1]
        
        Returns:
            refined_mask: 优化后的掩码 (H, W), float32, 范围[0, 1]
        """
        try:
            import pydensecrf.densecrf as dcrf
            from pydensecrf.utils import unary_from_softmax
        except ImportError:
            print("警告: pydensecrf未安装，跳过CRF后处理")
            print("安装命令: pip install pydensecrf")
            return mask_pred
        
        h, w = mask_pred.shape
        
        # 转换为概率分布 (2, H*W)
        prob_fg = mask_pred.flatten()
        prob_bg = 1 - prob_fg
        probs = np.stack([prob_bg, prob_fg], axis=0)
        
        # 创建CRF模型
        d = dcrf.DenseCRF2D(w, h, 2)
        
        # 设置一元势能（来自模型预测）
        U = unary_from_softmax(probs)
        d.setUnaryEnergy(U)
        
        # 添加成对势能 - 高斯核（仅空间）
        d.addPairwiseGaussian(
            sxy=self.gaussian_spatial_sigma,
            compat=self.gaussian_weight
        )
        
        # 添加成对势能 - 双边核（空间+颜色）
        if image is not None:
            # 确保图像格式正确
            if image.dtype != np.uint8:
                image = (image * 255).astype(np.uint8)
            
            d.addPairwiseBilateral(
                sxy=self.bilateral_spatial_sigma,
                srgb=self.bilateral_color_sigma,
                rgbim=image,
                compat=self.bilateral_weight
            )
        
        # 推理
        Q = d.inference(self.iterations)
        
        # 提取前景概率
        refined_mask = np.array(Q[1]).reshape(h, w)
        
        return refined_mask.astype(np.float32)


# 兼容接口
DINOv3ForgeryDetector = DINOv3ForgeryDetectorV2
CombinedLoss = CombinedLossWithBoundary


# ==================== 边界细化后处理（V2.0 新增）====================

def refine_boundary(boundary_pred: np.ndarray, 
                   kernel_size: int = 3,
                   enable_morphology: bool = True,
                   enable_thinning: bool = False) -> np.ndarray:
    """边界细化后处理
    
    改进边界预测的连贯性和清晰度：
    1. 形态学闭运算：连接断开的边界
    2. 骨架化（可选）：细化边界为单像素宽度
    
    Args:
        boundary_pred: 边界预测 (H, W)，值域 [0, 1]
        kernel_size: 形态学操作的核大小
        enable_morphology: 是否启用形态学操作
        enable_thinning: 是否启用骨架化（细化）
    
    Returns:
        refined_boundary: 细化后的边界 (H, W)，值域 [0, 1]
    """
    # 转换为 uint8 格式
    boundary_uint8 = (boundary_pred * 255).astype(np.uint8)
    
    if enable_morphology:
        # 形态学闭运算：先膨胀后腐蚀，连接断开的边界
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        boundary_uint8 = cv2.morphologyEx(boundary_uint8, cv2.MORPH_CLOSE, kernel)
        
        # 可选：形态学开运算，去除小噪点
        if kernel_size > 3:
            small_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            boundary_uint8 = cv2.morphologyEx(boundary_uint8, cv2.MORPH_OPEN, small_kernel)
    
    if enable_thinning:
        # 骨架化：细化边界为单像素宽度
        try:
            # OpenCV 3.x+ 支持 ximgproc.thinning
            boundary_uint8 = cv2.ximgproc.thinning(boundary_uint8)
        except AttributeError:
            # 如果不支持，使用备选的 Zhang-Suen 细化算法
            boundary_uint8 = _zhang_suen_thinning(boundary_uint8)
    
    # 转换回 float32 [0, 1]
    return boundary_uint8.astype(np.float32) / 255.0


def _zhang_suen_thinning(image: np.ndarray, max_iterations: int = 100) -> np.ndarray:
    """Zhang-Suen 细化算法（备选方案）
    
    Args:
        image: 二值图像 (H, W)，uint8格式
        max_iterations: 最大迭代次数
    
    Returns:
        thinned: 细化后的图像
    """
    # 二值化
    _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
    binary = binary // 255  # 转换为 0/1
    
    def _get_neighbors(y, x, img):
        """获取8邻域像素值"""
        h, w = img.shape
        neighbors = []
        for dy, dx in [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w:
                neighbors.append(img[ny, nx])
            else:
                neighbors.append(0)
        return neighbors
    
    def _should_remove(neighbors):
        """判断是否应该删除该点"""
        # 条件1: 2 <= B(P1) <= 6 (黑色邻域数量)
        B = sum(neighbors)
        if not (2 <= B <= 6):
            return False
        
        # 条件2: A(P1) = 1 (0->1的转换次数)
        A = 0
        for i in range(8):
            if neighbors[i] == 0 and neighbors[(i + 1) % 8] == 1:
                A += 1
        if A != 1:
            return False
        
        return True
    
    prev = binary.copy()
    for iteration in range(max_iterations):
        # Step 1
        to_remove1 = []
        for y in range(1, binary.shape[0] - 1):
            for x in range(1, binary.shape[1] - 1):
                if binary[y, x] == 1:
                    neighbors = _get_neighbors(y, x, binary)
                    if _should_remove(neighbors):
                        # P2 * P4 * P6 = 0
                        if neighbors[0] * neighbors[2] * neighbors[4] == 0:
                            # P4 * P6 * P8 = 0
                            if neighbors[2] * neighbors[4] * neighbors[6] == 0:
                                to_remove1.append((y, x))
        
        for y, x in to_remove1:
            binary[y, x] = 0
        
        # Step 2
        to_remove2 = []
        for y in range(1, binary.shape[0] - 1):
            for x in range(1, binary.shape[1] - 1):
                if binary[y, x] == 1:
                    neighbors = _get_neighbors(y, x, binary)
                    if _should_remove(neighbors):
                        # P2 * P4 * P8 = 0
                        if neighbors[0] * neighbors[2] * neighbors[6] == 0:
                            # P2 * P6 * P8 = 0
                            if neighbors[0] * neighbors[4] * neighbors[6] == 0:
                                to_remove2.append((y, x))
        
        for y, x in to_remove2:
            binary[y, x] = 0
        
        # 如果没有变化，结束
        if np.array_equal(binary, prev):
            break
        prev = binary.copy()
    
    return (binary * 255).astype(np.uint8)


if __name__ == '__main__':
    # 测试模型
    model = DINOv3ForgeryDetectorV2(img_size=448, freeze_backbone=True)
    
    x = torch.randn(2, 3, 448, 448)
    
    with torch.no_grad():
        mask_pred, boundary_pred, proj_feat = model(x)
    
    print(f"输入形状: {x.shape}")
    print(f"掩码输出形状: {mask_pred.shape}")
    print(f"边界输出形状: {boundary_pred.shape}")
    print(f"对比特征形状: {proj_feat.shape}")
    print(f"掩码输出范围: [{mask_pred.min():.4f}, {mask_pred.max():.4f}]")
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    
    # 测试边界细化
    print("\n测试边界细化后处理...")
    boundary_np = boundary_pred[0, 0].cpu().numpy()
    refined = refine_boundary(boundary_np, kernel_size=3, enable_morphology=True)
    print(f"细化前: min={boundary_np.min():.4f}, max={boundary_np.max():.4f}")
    print(f"细化后: min={refined.min():.4f}, max={refined.max():.4f}")
