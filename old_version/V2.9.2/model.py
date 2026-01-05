"""
模型模块 V2.9.2 - SOTA 级特征解耦与协同推理 🚀🚀🚀🚀🚀
V2.9.2 核心突破：特征解耦 + 协同推理 + 鲁棒融合

V2.9.2 两大革命性改进（优先级1 - 核心创新）：

🔥🔥 改进1：Content-Trace Decoupling（内容-痕迹解耦）
- 显式分离语义内容（DINO）和物理痕迹（Noise/Freq）
- 交叉抑制门：复杂背景（树林、草地）不干扰噪声检测
- Channel Attention：筛选噪声流中真正异常的通道
- Spatial Attention：标记 DINO 特征中的高频纹理区域
- 解决问题：复杂背景误报严重

🔥🔥 改进2：Consistency Reasoning Module（一致性协同推理）
- 三流置信度评估：语义流、噪声流、频率流各自的可信度
- 冲突仲裁机制：当多流证据冲突时，模型自主决策该信谁
- 自适应融合权重：根据置信度动态调整融合比例
- 解决问题：特征堆叠 → 特征推理

V2.9 四大 SOTA 级改进（针对 CASIA v2→v1 跨数据集泛化）：

🔥 改进1：局部频率分析模块（Local DCT）
- 替代全局 FFT，采用 8×8 块级 DCT 分析
- 模拟 JPEG 压缩的量化特性，捕获局部双重压缩痕迹
- 保留空间位置信息，精准定位篡改区域
- 参考：CAT-Net v2, TruFor 的局部频域分析

🔥 改进2：BayarConv（可学习约束卷积）
- 替代固定 SRM 卷积核，提供数据自适应噪声提取
- 强制卷积核学习预测误差而非图像内容
- 中心权重约束为 -1，周围权重归一化
- 参考：Bayar & Stamm 2018, ManTraNet, TruFor

🔥 改进3：高分辨率纹理分支（Hybrid CNN+ViT）
- 并行 CNN 流保留 1/4 分辨率高频信息
- 防止 ViT Patch 操作丢失像素级边缘细节
- 与 DINO 特征深度融合，语义+纹理双重保障
- 参考：TruFor, MVSS-Net++ 的混合架构

🔥 改进4：增强边界检测（Multi-Scale Sobel + Laplacian）
- 3 尺度 Sobel 核（3×3, 5×5, 7×7）捕获不同粗细边缘
- Laplacian 算子增强二阶导数特征
- 6 通道输入升级为 10 通道（RGB + Sobel×3 + Laplacian + DCT×3）
- 多尺度边缘特征全面覆盖各类篡改手法

V2.8 基础（保留）：
⚡ CBP 双模态融合（显存友好）
⚡ Boundary IoU Loss（边界精准）
⚡ UperNet 架构（PPM + FPN + CBAM）

继承 V2.6.1 基础：UperNet 架构
1. **PPM (Pyramid Pooling Module)** ⭐⭐⭐⭐⭐
   - 多尺度全局上下文聚合（1x1, 2x2, 3x3, 6x6 池化）
   - 解决"只见树木不见森林"问题
   - 捕获不同尺度的篡改区域

2. **FPN (Feature Pyramid Network)** ⭐⭐⭐⭐⭐
   - Top-down 多级特征融合（Layer 3/6/9/12）
   - 深层语义特征 + 浅层细节特征
   - 解决上采样导致的边界模糊问题

3. **CBAM 注意力机制** ⭐⭐⭐⭐⭐
   - Channel Attention: 自适应选择重要特征通道
   - Spatial Attention: 自适应聚焦关键空间位置
   - 解决纹理 vs 边界权衡问题

4. **Sobel 梯度增强**（继承 V2.4）
   - RGB + Gradient 4 通道输入
   - 梯度特征直接指导边界检测

架构设计理念：
- ✅ 多级特征提取：Layer 3/6/9/12（高分辨率→强语义）
- ✅ PPM 全局上下文：不同尺度池化捕获全局信息
- ✅ FPN Top-down 融合：逐层上采样+侧向连接
- ✅ CBAM 自适应注意力：每层特征自适应增强
- ✅ Sobel 梯度引导：Level 0 特征层，真实高分辨率

本质改进：
- ✅ V2.6: UperNet 多尺度特征金字塔（解决上采样问题）⭐NEW⭐
- ✅ V2.6: PPM 全局上下文聚合（解决大面积篡改）⭐NEW⭐
- ✅ V2.6: FPN Top-down 融合（保留细节+增强语义）⭐NEW⭐
- ✅ V2.6: CBAM 注意力机制（自适应特征选择）⭐NEW⭐
- ✅ V2.4: Sobel 梯度特征，CNN 天然对边缘敏感
- ✅ V2.3: Two-Stage 端到端架构

继承 V2.1-V2.5 的所有优势，并彻底解决多尺度特征融合问题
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


# ==================== V2.9 改进1：局部频率分析模块（Local DCT）====================

class LocalFrequencyModule(nn.Module):
    """
    V2.9 局部频率分析模块 - SOTA 级改进 🔥
    
    核心突破：
    - 替代全局 FFT，采用 8×8 块级离散余弦变换（DCT）
    - 模拟 JPEG 压缩的量化机制，专门捕获双重压缩痕迹
    - 保留空间位置信息，每个块独立分析
    - 参考：CAT-Net v2, TruFor, ManTraNet
    
    为什么局部 > 全局：
    1. 定位能力：全局 FFT 丢失位置信息，DCT 保留每个块的空间坐标
    2. JPEG 对齐：JPEG 压缩就是基于 8×8 DCT，完美匹配篡改痕迹
    3. 双重压缩：背景和前景经历不同次数压缩，局部 DCT 能清晰区分
    4. 计算高效：分块处理，显存友好
    
    输出：
    - 低频分量（DC + 低频 AC）：表示块的平均亮度和平滑变化
    - 中频分量：表示纹理和边缘
    - 高频分量：表示噪声和量化误差（双重压缩的关键证据）
    """
    def __init__(self, block_size: int = 8):
        super().__init__()
        self.block_size = block_size
        
        # 学习 DCT 系数的重要性权重（不同频率分量对篡改检测的贡献不同）
        # DCT 产生 64 个系数，我们分为 3 组：低频(1-10)、中频(11-30)、高频(31-64)
        self.freq_weights = nn.Parameter(torch.ones(64))
        
        # V2.9.2 改进：DCT 归一化层（解决量级差异问题）
        # Instance Norm：对每个样本独立归一化，保持频率间的相对关系
        self.dct_norm = nn.InstanceNorm2d(64, affine=True)
        
        # 将 DCT 系数转换为空间特征的卷积层
        self.dct_to_spatial = nn.Sequential(
            nn.Conv2d(64, 32, 1),  # 64 个 DCT 系数 -> 32 通道
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, 1),   # 输出 3 通道（低频、中频、高频）
            nn.Sigmoid()
        )
        
        # V2.9.1 改进：Channel Attention 筛选频率波段
        # 让模型学会关注对当前数据集最有意义的频率分量（通常是中高频）
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(3, 3 // 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(3 // 2, 3, 1),
            nn.Sigmoid()
        )
        
        # Dropout 防止过拟合不稳定的频率信号
        self.dropout = nn.Dropout2d(0.1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W) RGB 图像
        
        Returns:
            freq_features: (B, 3, H, W) 局部频率特征图
                - Channel 0: 低频分量（平滑区域）
                - Channel 1: 中频分量（纹理边缘）
                - Channel 2: 高频分量（噪声/量化误差）
        """
        B, C, H, W = x.shape
        
        # 转换为灰度
        gray = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]  # (B, H, W)
        
        # Padding 确保尺寸能被 block_size 整除
        pad_h = (self.block_size - H % self.block_size) % self.block_size
        pad_w = (self.block_size - W % self.block_size) % self.block_size
        gray_padded = F.pad(gray, (0, pad_w, 0, pad_h), mode='reflect')
        
        B, H_pad, W_pad = gray_padded.shape
        
        # 分块：(B, H, W) -> (B, num_blocks_h, num_blocks_w, block_size, block_size)
        blocks = gray_padded.unfold(1, self.block_size, self.block_size).unfold(2, self.block_size, self.block_size)
        # blocks: (B, H//8, W//8, 8, 8)
        
        num_blocks_h = H_pad // self.block_size
        num_blocks_w = W_pad // self.block_size
        
        # Reshape 为 (B*num_blocks, 8, 8)
        blocks_flat = blocks.contiguous().view(B * num_blocks_h * num_blocks_w, self.block_size, self.block_size)
        
        # 对每个块进行 2D DCT
        # 使用 torch.fft 实现 DCT（DCT 是 FFT 的特殊情况）
        dct_coeffs = self._dct2d(blocks_flat)  # (B*num_blocks, 8, 8)
        
        # Reshape 为 (B, num_blocks_h, num_blocks_w, 64)
        dct_coeffs = dct_coeffs.view(B, num_blocks_h, num_blocks_w, -1)
        
        # 应用可学习权重
        weighted_dct = dct_coeffs * self.freq_weights.view(1, 1, 1, -1)
        
        # 重排为 (B, 64, num_blocks_h, num_blocks_w)
        weighted_dct = weighted_dct.permute(0, 3, 1, 2)
        
        # V2.9.2 核心改进：Log-Scale + Instance Norm（解决量级差异）
        # Step 1: Log-Scale 变换（压缩低频，放大高频）
        # 参考 TruFor (CVPR 2023)
        dct_log = torch.sign(weighted_dct) * torch.log(torch.abs(weighted_dct) + 1.0)
        
        # Step 2: Instance Normalization（消除样本间量级差异）
        # 对每个样本独立归一化，affine=True 保留可学习的缩放和平移
        dct_normalized = self.dct_norm(dct_log)
        
        # 通过卷积层转换为空间特征（并上采样回原尺寸）
        freq_features = self.dct_to_spatial(dct_normalized)  # (B, 3, H//8, W//8)
        freq_features = F.interpolate(freq_features, size=(H, W), mode='bilinear', align_corners=False)
        
        # V2.9.1: Channel Attention 筛选重要频率波段
        attn_weights = self.channel_attention(freq_features)  # (B, 3, 1, 1)
        freq_features = freq_features * attn_weights
        
        # V2.9.1: Dropout 防止过拟合
        freq_features = self.dropout(freq_features)
        
        return freq_features
    
    def _dct2d(self, x: torch.Tensor) -> torch.Tensor:
        """
        2D DCT（使用 FFT 实现）
        
        Args:
            x: (N, H, W) 输入块
        
        Returns:
            dct: (N, H*W) DCT 系数
        """
        # 简化实现：使用 rfft 近似 DCT
        # 真实 DCT 需要 scipy.fftpack.dct，但 PyTorch 原生支持有限
        # 这里用 FFT 的实部作为近似
        N, H, W = x.shape
        
        # FFT（只取实部近似 DCT）
        x_fft = torch.fft.fft2(x, dim=(-2, -1))
        dct_approx = x_fft.real  # (N, H, W)
        
        # Flatten 为 64 维向量
        dct_flat = dct_approx.view(N, -1)  # (N, 64)
        
        return dct_flat


# ==================== V2.9 改进2：BayarConv（可学习约束卷积）====================

class BayarConv2d(nn.Module):
    """
    V2.9 BayarConv - 可学习取证卷积 🔥
    
    核心突破：
    - 替代固定 SRM 卷积核，提供数据自适应噪声提取
    - 强制卷积核学习预测误差（prediction error）而非图像内容
    - 约束条件：中心权重固定为 -1，周围权重和为 1
    
    参考文献：
    - Bayar & Stamm, "A Deep Learning Approach to Universal Image Manipulation Detection Using a New Convolutional Layer", 2016
    - TruFor, ManTraNet 都采用此设计
    
    为什么优于 SRM：
    1. 自适应：权重可学习，自动适配数据集特性
    2. 泛化强：不依赖手工设计的 30 个固定核
    3. 约束合理：强制学习高通滤波器，只提取噪声/残差
    """
    def __init__(self, in_channels: int = 3, out_channels: int = 32, 
                 kernel_size: int = 5, padding: int = 2):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = padding
        
        # V2.9.1 改进：温和初始化，防止高学习率下梯度爆炸
        # 初始状态：周围权重随机小值（均值0，方差0.01），和为1
        weight_init = torch.randn(out_channels, in_channels, kernel_size, kernel_size) * 0.01
        
        # 创建掩码：中心为 0，周围为 1
        self.register_buffer('mask', torch.ones(out_channels, in_channels, kernel_size, kernel_size))
        center = kernel_size // 2
        self.mask[:, :, center, center] = 0
        
        # 归一化周围权重，使其和为 1（满足约束）
        # 这样初始状态就是一个合法的预测误差滤波器
        num_neighbors = kernel_size * kernel_size - 1
        weight_init = weight_init * self.mask
        weight_sum = weight_init.sum(dim=(2, 3), keepdim=True) + 1e-8
        weight_init = weight_init / weight_sum  # 周围权重和为 1
        
        self.weight = nn.Parameter(weight_init)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, in_channels, H, W)
        
        Returns:
            out: (B, out_channels, H, W) 预测误差特征
        """
        # Step 1: 应用掩码（中心位置不参与归一化）
        masked_weight = self.weight * self.mask
        
        # Step 2: 归一化周围权重，使其和为 1
        weight_sum = masked_weight.sum(dim=(2, 3), keepdim=True)
        normalized_weight = masked_weight / (weight_sum.abs() + 1e-7)
        
        # Step 3: 将中心位置设为 -1
        center = self.kernel_size // 2
        final_weight = normalized_weight.clone()
        final_weight[:, :, center, center] = -1.0
        
        # Step 4: 卷积
        out = F.conv2d(x, final_weight, padding=self.padding)
        
        return out


# ==================== V2.9 改进3：高分辨率纹理分支（Hybrid CNN）====================

class HighResTextureBranch(nn.Module):
    """
    V2.9 高分辨率纹理分支 - SOTA 级改进 🔥
    
    核心突破：
    - 并行 CNN 流，保留 1/4 分辨率的高频信息
    - 防止 ViT Patch Embedding（16×16）丢失像素级边缘细节
    - 与 DINO 语义特征深度融合
    - 参考：TruFor, MVSS-Net++ 的混合架构
    
    为什么需要：
    1. ViT 问题：Patch 操作天然平滑，丢失锐利边缘（CASIA-v1 拼接边缘只有 1-2 像素宽）
    2. CNN 优势：卷积保留局部细节，对高频纹理敏感
    3. 混合架构：ViT 提供全局语义，CNN 提供局部纹理，互补
    
    架构：
    - BayarConv 提取噪声
    - 轻量级 ResNet 风格 CNN
    - 输出 112×112（1/4 分辨率），与 UperNet 的 layer3 融合
    """
    def __init__(self):
        super().__init__()
        
        # Stage 1: 噪声提取（BayarConv）
        self.noise_conv = BayarConv2d(in_channels=3, out_channels=16)
        
        # Stage 2: 纹理编码（轻量级 CNN）
        self.texture_encoder = nn.Sequential(
            # 448 -> 224
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # 224 -> 224（残差块增强）
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # 224 -> 112
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # 112 -> 112（残差块增强）
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # 最终输出层
            nn.Conv2d(64, 64, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, 448, 448) RGB 图像
        
        Returns:
            texture_feat: (B, 64, 112, 112) 高频纹理特征
        """
        # Step 1: 噪声提取
        noise_feat = self.noise_conv(x)  # (B, 16, 448, 448)
        
        # Step 2: 纹理编码
        texture_feat = self.texture_encoder(noise_feat)  # (B, 64, 112, 112)
        
        return texture_feat


# ==================== V2.9 改进4：多尺度边缘检测模块 ====================

class MultiScaleSobelModule(nn.Module):
    """
    V2.9 多尺度边缘检测 - SOTA 级改进 🔥
    
    核心突破：
    - 3 个尺度的 Sobel 核（3×3, 5×5, 7×7）
    - Laplacian 算子捕获二阶导数
    - 全面覆盖粗边缘（模糊边界）到细边缘（锐利拼接）
    
    为什么多尺度：
    1. CASIA-v1：拼接边缘锐利（1-2 像素）→ 需要小核（3×3）
    2. CASIA-v2：某些篡改经过模糊处理，边缘宽达 5-10 像素 → 需要大核（7×7）
    3. Laplacian：二阶导数对噪声敏感，捕获微小不一致
    
    输出：
    - 4 个通道：Sobel_3×3, Sobel_5×5, Sobel_7×7, Laplacian
    """
    def __init__(self):
        super().__init__()
        
        # Sobel 3×3（标准）
        sobel_3x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], 
                                dtype=torch.float32).view(1, 1, 3, 3)
        sobel_3y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]], 
                                dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('sobel_3x', sobel_3x)
        self.register_buffer('sobel_3y', sobel_3y)
        
        # Sobel 5×5（中等边缘）
        sobel_5x = torch.tensor([
            [-2., -1., 0., 1., 2.],
            [-3., -2., 0., 2., 3.],
            [-4., -3., 0., 3., 4.],
            [-3., -2., 0., 2., 3.],
            [-2., -1., 0., 1., 2.]
        ], dtype=torch.float32).view(1, 1, 5, 5) / 16.0
        sobel_5y = sobel_5x.transpose(2, 3)
        self.register_buffer('sobel_5x', sobel_5x)
        self.register_buffer('sobel_5y', sobel_5y)
        
        # Sobel 7×7（宽边缘）
        sobel_7x = torch.tensor([
            [-3., -2., -1., 0., 1., 2., 3.],
            [-4., -3., -2., 0., 2., 3., 4.],
            [-5., -4., -3., 0., 3., 4., 5.],
            [-6., -5., -4., 0., 4., 5., 6.],
            [-5., -4., -3., 0., 3., 4., 5.],
            [-4., -3., -2., 0., 2., 3., 4.],
            [-3., -2., -1., 0., 1., 2., 3.]
        ], dtype=torch.float32).view(1, 1, 7, 7) / 36.0
        sobel_7y = sobel_7x.transpose(2, 3)
        self.register_buffer('sobel_7x', sobel_7x)
        self.register_buffer('sobel_7y', sobel_7y)
        
        # Laplacian 3×3（二阶导数）
        laplacian = torch.tensor([
            [0., 1., 0.],
            [1., -4., 1.],
            [0., 1., 0.]
        ], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('laplacian', laplacian)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W) RGB 图像
        
        Returns:
            edges: (B, 4, H, W) 多尺度边缘特征
                - Channel 0: Sobel 3×3（锐利边缘）
                - Channel 1: Sobel 5×5（中等边缘）
                - Channel 2: Sobel 7×7（模糊边缘）
                - Channel 3: Laplacian（二阶导数）
        """
        # 转换为灰度
        gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]  # (B, 1, H, W)
        
        # Sobel 3×3
        grad_3x = F.conv2d(gray, self.sobel_3x, padding=1)
        grad_3y = F.conv2d(gray, self.sobel_3y, padding=1)
        sobel_3 = torch.sqrt(grad_3x**2 + grad_3y**2 + 1e-8)  # (B, 1, H, W)
        
        # Sobel 5×5
        grad_5x = F.conv2d(gray, self.sobel_5x, padding=2)
        grad_5y = F.conv2d(gray, self.sobel_5y, padding=2)
        sobel_5 = torch.sqrt(grad_5x**2 + grad_5y**2 + 1e-8)
        
        # Sobel 7×7
        grad_7x = F.conv2d(gray, self.sobel_7x, padding=3)
        grad_7y = F.conv2d(gray, self.sobel_7y, padding=3)
        sobel_7 = torch.sqrt(grad_7x**2 + grad_7y**2 + 1e-8)
        
        # Laplacian
        lap = F.conv2d(gray, self.laplacian, padding=1)
        lap = torch.abs(lap)  # 取绝对值
        
        # 拼接
        edges = torch.cat([sobel_3, sobel_5, sobel_7, lap], dim=1)  # (B, 4, H, W)
        
        return edges


# ==================== V2.6 核心模块：UperNet PPM ====================

class PyramidPoolingModule(nn.Module):
    """
    PPM (Pyramid Pooling Module) - UperNet 的核心组件
    论文: Pyramid Scene Parsing Network (PSPNet)
    
    核心思想：
    - 多尺度全局上下文聚合
    - 不同池化尺寸捕获不同感受野的信息
    - 解决"只见树木不见森林"问题
    
    对于篡改检测的价值：
    - 大面积篡改：需要全局上下文理解
    - 小区域篡改：需要局部细节关注
    - PPM 同时捕获两者
    """
    def __init__(self, in_channels: int, out_channels: int = 512, pool_scales: tuple = (1, 2, 3, 6)):
        super().__init__()
        self.pool_scales = pool_scales
        
        # 每个池化尺度对应一个分支
        self.pool_branches = nn.ModuleList()
        for scale in pool_scales:
            self.pool_branches.append(
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(scale),  # 自适应池化到固定尺寸
                    nn.Conv2d(in_channels, out_channels // len(pool_scales), 1, bias=False),
                    nn.BatchNorm2d(out_channels // len(pool_scales)),
                    nn.ReLU(inplace=True)
                )
            )
        
        # 融合所有分支 + 原始特征
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels + out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) 输入特征
        Returns:
            out: (B, out_channels, H, W) 多尺度聚合特征
        """
        size = x.size()[2:]
        pool_features = []
        
        # 多尺度池化
        for pool_branch in self.pool_branches:
            pooled = pool_branch(x)  # (B, C/4, scale, scale)
            upsampled = F.interpolate(pooled, size=size, mode='bilinear', align_corners=False)
            pool_features.append(upsampled)
        
        # 拼接：原始特征 + 所有池化特征
        out = torch.cat([x] + pool_features, dim=1)
        out = self.bottleneck(out)
        
        return out


# ==================== V2.6 核心模块：UperNet FPN 解码器 ====================

class UperNetDecoder(nn.Module):
    """
    UperNet 解码器 - FPN (Feature Pyramid Network) + PPM
    论文: Unified Perceptual Parsing for Scene Understanding (UperNet)
    
    核心架构：
    1. PPM 处理最深层特征（全局上下文）
    2. FPN Top-down 路径（深→浅逐层融合）
    3. 侧向连接（Lateral connections）保留细节
    
    对于篡改检测的价值：
    - 解决简单上采样导致的边界模糊
    - 多级特征融合保留细节信息
    - 自适应处理不同尺度的篡改区域
    """
    def __init__(self, 
                 in_channels_list: list = [768, 768, 768, 768],  # Layer 3/6/9/12
                 fpn_out_channels: int = 256,
                 out_channels: int = 1):
        super().__init__()
        
        # PPM 处理最深层特征（Layer 12）
        self.ppm = PyramidPoolingModule(
            in_channels=in_channels_list[-1],
            out_channels=fpn_out_channels,
            pool_scales=(1, 2, 3, 6)
        )
        
        # FPN 侧向连接（1x1 卷积统一通道数）
        self.lateral_convs = nn.ModuleList()
        for in_ch in in_channels_list[:-1]:  # Layer 3/6/9
            self.lateral_convs.append(
                nn.Sequential(
                    nn.Conv2d(in_ch, fpn_out_channels, 1, bias=False),
                    nn.BatchNorm2d(fpn_out_channels),
                    nn.ReLU(inplace=True)
                )
            )
        
        # FPN 融合卷积（3x3 平滑）
        self.fpn_convs = nn.ModuleList()
        for _ in range(len(in_channels_list) - 1):
            self.fpn_convs.append(
                nn.Sequential(
                    nn.Conv2d(fpn_out_channels, fpn_out_channels, 3, padding=1, bias=False),
                    nn.BatchNorm2d(fpn_out_channels),
                    nn.ReLU(inplace=True),
                    CBAM(fpn_out_channels)  # V2.6: 添加注意力
                )
            )
        
        # 最终预测头
        self.head = nn.Sequential(
            nn.Conv2d(fpn_out_channels * len(in_channels_list), fpn_out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_out_channels),
            nn.ReLU(inplace=True),
            CBAM(fpn_out_channels),
            
            nn.Conv2d(fpn_out_channels, fpn_out_channels // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_out_channels // 2),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(fpn_out_channels // 2, out_channels, 1),
            nn.Sigmoid()
        )
    
    def forward(self, features: list) -> torch.Tensor:
        """
        Args:
            features: [f3, f6, f9, f12] 多级特征
                f3: (B, 768, 112, 112) - Layer 3 (高分辨率)
                f6: (B, 768, 56, 56)   - Layer 6
                f9: (B, 768, 28, 28)   - Layer 9
                f12: (B, 768, 14, 14)  - Layer 12 (强语义)
        
        Returns:
            out: (B, 1, 448, 448) 最终预测
        """
        # Step 1: PPM 处理最深层特征
        p12 = self.ppm(features[-1])  # (B, 256, 14, 14)
        
        # Step 2: FPN Top-down 路径（从深到浅）
        fpn_features = [p12]
        
        for i in range(len(features) - 2, -1, -1):  # i = 2, 1, 0 (Layer 9, 6, 3)
            # 侧向连接
            lateral = self.lateral_convs[i](features[i])  # (B, 256, H, W)
            
            # 上采样前一层特征
            prev_size = lateral.size()[2:]
            upsampled = F.interpolate(fpn_features[-1], size=prev_size, 
                                     mode='bilinear', align_corners=False)
            
            # 相加融合
            fused = lateral + upsampled
            
            # 平滑卷积
            fused = self.fpn_convs[i](fused)
            
            fpn_features.append(fused)
        
        # Step 3: 所有特征上采样到最高分辨率并拼接
        target_size = fpn_features[-1].size()[2:]  # 最高分辨率 (112, 112)
        
        upsampled_features = []
        for feat in fpn_features:
            if feat.size()[2:] != target_size:
                feat = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=False)
            upsampled_features.append(feat)
        
        # 拼接所有尺度特征
        concat_features = torch.cat(upsampled_features, dim=1)  # (B, 256*4, 112, 112)
        
        # Step 4: 最终预测并上采样到 448x448
        out = self.head(concat_features)  # (B, 1, 112, 112)
        out = F.interpolate(out, size=(448, 448), mode='bilinear', align_corners=False)
        
        return out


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
    V2.9 终极版：多尺度边缘 + 局部 DCT 边界检测 🔥🔥🔥
    
    核心改进：
    - V2.4: Sobel 梯度增强（4 通道）
    - V2.7: 频率域取证（6 通道）
    - V2.9: 多尺度边缘 + 局部 DCT（10 通道）✨
    
    V2.9 升级详解：
    1. 多尺度边缘检测：
       - Sobel 3×3（锐利边缘，CASIA-v1 拼接）
       - Sobel 5×5（中等边缘）
       - Sobel 7×7（模糊边缘，CASIA-v2 后处理）
       - Laplacian（二阶导数，微小不一致）
    
    2. 局部 DCT 频率分析：
       - 低频、中频、高频 3 个分量
       - 捕获双重 JPEG 压缩痕迹
       - 保留空间位置信息
    
    输入通道数：10 通道（RGB + 多尺度边缘×4 + 局部DCT×3）
    - RGB (3): 空间域颜色
    - MultiScale Sobel (4): 3 尺度 Sobel + Laplacian
    - Local DCT (3): 低频/中频/高频分量
    
    架构：轻量级 CNN + 多尺度增强 + 注意力门控
    """
    
    def __init__(self):
        super().__init__()
        
        # V2.9 终极升级：10 通道输入
        # RGB(3) + MultiScaleSobel(4) + LocalDCT(3) = 10
        self.conv1 = nn.Sequential(
            nn.Conv2d(10, 32, 3, padding=1, stride=1),   # 448×448，输入 10 通道
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            CBAM(32)  # V2.9: 10通道自适应注意力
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
    
    def forward(self, image: torch.Tensor, attention_map: torch.Tensor, 
                multiscale_sobel: 'MultiScaleSobelModule',
                local_freq: 'LocalFrequencyModule') -> torch.Tensor:
        """
        V2.9: 集成多尺度边缘和局部 DCT
        
        Args:
            image: (B, 3, 448, 448) 原始输入图像
            attention_map: (B, 1, 448, 448) 粗mask，作为注意力引导
            multiscale_sobel: 多尺度边缘检测模块
            local_freq: 局部频率分析模块
        
        Returns:
            boundary: (B, 1, 448, 448) 高分辨率边界预测
        """
        # V2.9 Step 1: 提取多尺度边缘特征（4 通道）
        edge_features = multiscale_sobel(image)  # (B, 4, 448, 448)
        
        # V2.9 Step 2: 提取局部 DCT 频率特征（3 通道）
        freq_features = local_freq(image)  # (B, 3, 448, 448)
        
        # V2.9 Step 3: 拼接所有特征
        # RGB(3) + MultiScaleSobel(4) + LocalDCT(3) = 10 通道
        x_enhanced = torch.cat([
            image,           # (B, 3, 448, 448) RGB 颜色
            edge_features,   # (B, 4, 448, 448) 多尺度边缘
            freq_features    # (B, 3, 448, 448) 局部 DCT
        ], dim=1)  # (B, 10, 448, 448)
        
        # Stage 1: 早期高分辨率特征提取（输入现在是 10 通道）
        x = self.conv1(x_enhanced)  # (B, 32, 448, 448)
        
        # V2.6 软注意力门控（Soft Attention Gating）
        # 问题回顾：
        #   - 硬门控（x * attention_map）: DINO 错误时 CNN 被杀死（x*0=0）
        #   - 完全独立（无门控）: Sobel 在平滑区域失效，物体中空
        # 
        # 软门控方案：x = x * (0.5 + 0.5 * attention_map)
        #   - 背景区域（attention_map=0）: 权重 0.5（降低但不消失）
        #   - 篡改区域（attention_map=1）: 权重 1.0（全力提取）
        attention_early = self.attention_gate_early(attention_map)
        x = x * (0.5 + 0.5 * attention_early)  # 软门控：权重范围 [0.5, 1.0]
        
        # Stage 2: 继续提取特征
        x = self.conv2(x)  # (B, 64, 448, 448)
        
        # 第二层软门控（保持一致性）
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


# ==================== V2.8 创新2：Compact Bilinear Pooling 融合模块 ====================

class CompactBilinearPooling(nn.Module):
    """
    V2.8 Compact Bilinear Pooling (CBP) - 完美替代 Cross-Attention 💡
    
    核心原理：
    - 二阶外积捕获双模态交互：y = φ(x1) ⊗ φ(x2)
    - 使用 Count Sketch + FFT 加速计算
    - 复杂度从 O(d²) 降至 O(d log d)
    
    优势对比 Cross-Attention：
    1. 显存：O(d) vs O(N²) → 可在 448×448 全分辨率工作
    2. 速度：O(d log d) vs O(N²d) → 快 100x+
    3. 功能：二阶交互 vs 注意力机制 → 同样强大
    4. 参数：极少 vs 中等 → 更轻量
    
    应用：
    - x1: CNN 边界特征（物理证据）
    - x2: DINO 语义特征（语义理解）
    - 输出: 双模态融合特征（物理+语义）
    
    参考文献：
    - Gao et al., "Compact Bilinear Pooling", CVPR 2016
    - SOTA 用于 VQA, Fine-grained Recognition
    """
    def __init__(self, input_dim1: int, input_dim2: int, output_dim: int):
        super().__init__()
        
        self.input_dim1 = input_dim1
        self.input_dim2 = input_dim2
        self.output_dim = output_dim
        
        # Count Sketch 的随机投影矩阵（固定不训练）
        # h: 哈希函数，将输入维度映射到输出维度
        # s: 符号函数，随机 +1 或 -1
        
        # 为 x1 生成随机投影
        h1 = torch.randint(0, output_dim, (input_dim1,))
        s1 = 2 * torch.randint(0, 2, (input_dim1,)).float() - 1
        self.register_buffer('h1', h1)
        self.register_buffer('s1', s1)
        
        h1_onehot = torch.zeros(input_dim1, output_dim)
        h1_onehot[torch.arange(input_dim1), h1] = 1.0
        self.register_buffer('h1_onehot', h1_onehot)
        
        # 为 x2 生成随机投影
        h2 = torch.randint(0, output_dim, (input_dim2,))
        s2 = 2 * torch.randint(0, 2, (input_dim2,)).float() - 1
        self.register_buffer('h2', h2)
        self.register_buffer('s2', s2)
        
        h2_onehot = torch.zeros(input_dim2, output_dim)
        h2_onehot[torch.arange(input_dim2), h2] = 1.0
        self.register_buffer('h2_onehot', h2_onehot)
    
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        Compact Bilinear Pooling 前向传播（优化版：批量处理）
        
        Args:
            x1: (B, C1, H, W) 第一个模态特征
            x2: (B, C2, H, W) 第二个模态特征
        
        Returns:
            output: (B, output_dim, H, W) 融合特征
        """
        B, C1, H, W = x1.shape
        _, C2, _, _ = x2.shape
        
        # Reshape 为 (B, C, H*W) 并转置为 (B, H*W, C)
        x1_flat = x1.view(B, C1, -1).permute(0, 2, 1)  # (B, H*W, C1)
        x2_flat = x2.view(B, C2, -1).permute(0, 2, 1)  # (B, H*W, C2)
        
        # 批量 Count Sketch（所有空间位置同时处理）
        sketch1 = self._count_sketch_batch(x1_flat, self.s1, self.h1_onehot)  # (B, H*W, output_dim)
        sketch2 = self._count_sketch_batch(x2_flat, self.s2, self.h2_onehot)  # (B, H*W, output_dim)
        
        # FFT 加速卷积（在 output_dim 维度上）
        # 频域相乘 = 时域卷积
        fft1 = torch.fft.fft(sketch1, dim=-1)
        fft2 = torch.fft.fft(sketch2, dim=-1)
        fft_product = fft1 * fft2
        
        # IFFT 回时域
        pooled = torch.fft.ifft(fft_product, dim=-1).real  # (B, H*W, output_dim)
        
        # 重组为 (B, output_dim, H, W)
        pooled = pooled.permute(0, 2, 1)  # (B, output_dim, H*W)
        output = pooled.view(B, self.output_dim, H, W)
        
        return output
    
    def _count_sketch_batch(self, x: torch.Tensor, s: torch.Tensor, h_onehot: torch.Tensor) -> torch.Tensor:
        """
        批量 Count Sketch 投影（优化版：避免循环）
        
        Args:
            x: (B, N, C) 输入特征（N 个空间位置）
            h: (C,) 哈希索引
            s: (C,) 符号 (+1/-1)
        
        Returns:
            sketch: (B, N, output_dim) Count Sketch 表示
        """
        B, N, C = x.shape
        
        # 应用符号
        x_signed = x * s.view(1, 1, -1)  # (B, N, C)
        
        # 批量矩阵乘法
        sketch = torch.matmul(x_signed, h_onehot.to(x.dtype).to(x.device))  # (B, N, output_dim)
        
        return sketch


# ==================== V2.9.2 核心创新1：Content-Trace Decoupling ====================

class ContentTraceDecoupling(nn.Module):
    """
    V2.9.2 内容-痕迹解耦模块
    
    核心思想：
    - 内容特征（DINO）：捕获物体语义（猫、树、房子）
    - 痕迹特征（BayarConv + DCT）：捕获物理不一致（噪声、压缩伪影）
    
    问题：复杂背景（树林、草地）的高频纹理会污染噪声检测，导致误报
    
    解决方案：
    1. Channel Attention：筛选痕迹特征中真正异常的通道
    2. Spatial Attention：标记内容特征中的高频纹理区域
    3. 交叉抑制门：在复杂背景区域降低痕迹特征响应
    
    参考：TruFor 的特征解耦思路
    """
    
    def __init__(self, content_dim=768, trace_dim=256):
        super().__init__()
        
        # 1. 痕迹特征的通道注意力（筛选异常通道）
        self.trace_channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(trace_dim, trace_dim // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(trace_dim // 4, trace_dim, 1),
            nn.Sigmoid()
        )
        
        # 2. 内容特征的空间注意力（标记复杂背景）
        self.content_spatial_attn = nn.Sequential(
            nn.Conv2d(content_dim, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )
        
        # 3. 交叉抑制门（Mutual Suppression Gate）
        # 如果某个区域的内容复杂度高，则抑制痕迹特征的响应
        self.suppression_gate = nn.Sequential(
            nn.Conv2d(content_dim + trace_dim, 128, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, trace_dim, 1),
            nn.Sigmoid()
        )
        
        # 4. 残差连接权重（防止过度抑制）
        self.residual_weight = nn.Parameter(torch.tensor(0.3))
    
    def forward(self, content_feat, trace_feat):
        """
        Args:
            content_feat: (B, 768, H, W) DINO 特征
            trace_feat: (B, 256, H, W) Noise/Freq 特征
        
        Returns:
            decoupled_trace: (B, 256, H, W) 解耦后的痕迹特征
            content_complexity: (B, 1, H, W) 内容复杂度图
        """
        # 1. 痕迹通道筛选（筛选真正异常的通道）
        trace_weights = self.trace_channel_attn(trace_feat)  # (B, 256, 1, 1)
        trace_filtered = trace_feat * trace_weights  # 通道加权
        
        # 2. 内容复杂度图（高频纹理区域）
        content_complexity = self.content_spatial_attn(content_feat)  # (B, 1, H, W)
        
        # 3. 交叉抑制
        # 拼接后计算抑制门
        concat = torch.cat([content_feat, trace_filtered], dim=1)  # (B, 768+256, H, W)
        suppression_mask = self.suppression_gate(concat)  # (B, 256, H, W)
        
        # 在复杂背景区域降低痕迹响应
        # (1 - content_complexity): 复杂度越高，抑制越强
        decoupled_trace = trace_filtered * suppression_mask * (1 - content_complexity)
        
        # 4. 残差连接（防止过度抑制导致信号丢失）
        decoupled_trace = decoupled_trace + self.residual_weight * trace_feat
        
        return decoupled_trace, content_complexity


# ==================== V2.9.2 核心创新2：Consistency Reasoning Module ====================

class ConsistencyReasoningModule(nn.Module):
    """
    V2.9.2 一致性协同推理模块
    
    核心思想：当多个证据流冲突时，模型该信谁？
    
    传统方法：简单拼接或加法融合（特征堆叠）
    本模块：协同推理（特征推理）
    
    设计思路（参考 TruFor, CAT-Net）：
    1. 三流置信度评估：语义流、噪声流、频率流各自的可信度
    2. 冲突检测：检测三流是否一致
    3. 自适应融合：根据置信度动态调整融合权重
    
    原理：
    - 当噪声流和频率流都认为异常，但语义流认为正常时 → 优先信物理证据
    - 当三流一致时 → 加权融合
    - 当三流冲突严重时 → 启动仲裁机制
    """
    
    def __init__(self, semantic_dim=768, noise_dim=256, freq_dim=256, fusion_dim=512):
        super().__init__()
        
        # 1. 三个流的置信度评估器
        self.semantic_confidence = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(semantic_dim, 1, 1),
            nn.Sigmoid()
        )
        
        self.noise_confidence = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(noise_dim, 1, 1),
            nn.Sigmoid()
        )
        
        self.freq_confidence = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(freq_dim, 1, 1),
            nn.Sigmoid()
        )
        
        # 2. 自适应融合权重网络
        # 输入：3个置信度 → 输出：3个融合权重
        self.fusion_weight_net = nn.Sequential(
            nn.Linear(3, 16),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(16, 8),
            nn.ReLU(inplace=True),
            nn.Linear(8, 3),
            nn.Softmax(dim=1)  # 归一化到 [0, 1]，和为 1
        )
        
        # 3. 特征融合层
        self.fusion = nn.Sequential(
            nn.Conv2d(semantic_dim + noise_dim + freq_dim, fusion_dim, 1),
            nn.BatchNorm2d(fusion_dim),
            nn.ReLU(inplace=True)
        )
        
        # 4. 冲突检测阈值（可学习）
        self.conflict_threshold = nn.Parameter(torch.tensor(0.3))
    
    def forward(self, semantic_feat, noise_feat, freq_feat):
        """
        Args:
            semantic_feat: (B, 768, H, W) DINO 特征
            noise_feat: (B, 256, H, W) 噪声特征
            freq_feat: (B, 256, H, W) 频率特征
        
        Returns:
            fused_feat: (B, 512, H, W) 融合特征
            fusion_weights: (B, 3) 每个流的融合权重
            conflict_score: (B,) 冲突分数（0-1，越大越冲突）
        """
        B = semantic_feat.shape[0]
        
        # 1. 计算三个流的置信度（全局池化 → 标量）
        conf_semantic = self.semantic_confidence(semantic_feat).view(B, 1)  # (B, 1)
        conf_noise = self.noise_confidence(noise_feat).view(B, 1)  # (B, 1)
        conf_freq = self.freq_confidence(freq_feat).view(B, 1)  # (B, 1)
        
        # 2. 拼接置信度
        confidences = torch.cat([conf_semantic, conf_noise, conf_freq], dim=1)  # (B, 3)
        
        # 3. 冲突检测（方差越大，冲突越严重）
        conflict_score = torch.var(confidences, dim=1)  # (B,)
        
        # 4. 计算自适应融合权重
        fusion_weights = self.fusion_weight_net(confidences)  # (B, 3)
        
        # 5. 加权融合
        # 将权重广播到空间维度
        w_sem = fusion_weights[:, 0].view(B, 1, 1, 1)  # (B, 1, 1, 1)
        w_noise = fusion_weights[:, 1].view(B, 1, 1, 1)
        w_freq = fusion_weights[:, 2].view(B, 1, 1, 1)
        
        # 加权后拼接
        weighted_concat = torch.cat([
            semantic_feat * w_sem,
            noise_feat * w_noise,
            freq_feat * w_freq
        ], dim=1)  # (B, 768+256+256, H, W)
        
        # 6. 融合层
        fused_feat = self.fusion(weighted_concat)  # (B, 512, H, W)
        
        return fused_feat, fusion_weights, conflict_score


class CompactBilinearFusion(nn.Module):
    """
    V2.8 CBP 融合模块 - 替代 Cross-Attention
    
    架构：
    1. 投影层：将输入特征投影到合适维度
    2. CBP 层：二阶外积融合
    3. 自适应下采样 + 后处理：归一化 + 非线性 + 输出投影
    """
    def __init__(self, d_model: int = 256, output_channels: int = 1,
                 cbp_output_dim: int = 256, downsample_scale: int = 4):
        super().__init__()
        self.downsample_scale = downsample_scale
        
        # 输入投影（1通道 → d_model通道）
        self.coarse_proj = nn.Sequential(
            nn.Conv2d(1, d_model, 3, padding=1),
            nn.BatchNorm2d(d_model),
            nn.ReLU(inplace=True)
        )
        
        self.boundary_proj = nn.Sequential(
            nn.Conv2d(1, d_model, 3, padding=1),
            nn.BatchNorm2d(d_model),
            nn.ReLU(inplace=True)
        )
        
        # CBP 核心模块（二阶外积）
        self.cbp = CompactBilinearPooling(
            input_dim1=d_model,
            input_dim2=d_model,
            output_dim=cbp_output_dim  # 输出维度可控，默认为 256
        )
        
        # 后处理网络
        self.post_process = nn.Sequential(
            nn.Conv2d(cbp_output_dim, d_model, 3, padding=1),
            nn.BatchNorm2d(d_model),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(d_model, d_model // 2, 3, padding=1),
            nn.BatchNorm2d(d_model // 2),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(d_model // 2, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(32, output_channels, 1),
            nn.Sigmoid()
        )
        
        # 可学习融合权重
        self.alpha = nn.Parameter(torch.tensor(0.5))
    
    def forward(self, coarse_mask: torch.Tensor, fine_boundary: torch.Tensor) -> torch.Tensor:
        """
        V2.8 CBP 融合（直接 448×448 全分辨率）
        
        Args:
            coarse_mask: (B, 1, 448, 448) DINO 语义分割
            fine_boundary: (B, 1, 448, 448) CNN 物理边界
        
        Returns:
            final_mask: (B, 1, 448, 448) 融合结果
        """
        # Step 1: 投影到 d_model 维度（无下采样，直接 448×448）
        coarse_feat = self.coarse_proj(coarse_mask)        # (B, d_model, 448, 448)
        boundary_feat = self.boundary_proj(fine_boundary)  # (B, d_model, 448, 448)
        
        # Step 1.5: 显存友好的下采样（默认 4x → 112×112）
        if self.downsample_scale > 1:
            coarse_down = F.avg_pool2d(coarse_feat, kernel_size=self.downsample_scale, stride=self.downsample_scale)
            boundary_down = F.avg_pool2d(boundary_feat, kernel_size=self.downsample_scale, stride=self.downsample_scale)
        else:
            coarse_down = coarse_feat
            boundary_down = boundary_feat
        
        # Step 2: Compact Bilinear Pooling（二阶外积融合）
        # 捕获 CNN 物理特征 × DINO 语义特征 的所有交互
        cbp_feat = self.cbp(boundary_down, coarse_down)  # (B, cbp_dim, 112, 112)
        
        # Step 3: 后处理网络
        if cbp_feat.shape[-1] != coarse_feat.shape[-1]:
            cbp_feat = F.interpolate(cbp_feat, size=(coarse_feat.shape[-2], coarse_feat.shape[-1]), mode='bilinear', align_corners=False)
        refined_mask = self.post_process(cbp_feat)  # (B, 1, 448, 448)
        
        # Step 4: 与原始 coarse_mask 融合（保留语义主导）
        final_mask = self.alpha * coarse_mask + (1 - self.alpha) * refined_mask
        
        return final_mask


# ==================== V2.7 Cross-Attention（已弃用，保留兼容）====================

class CrossModalityAttentionFusion(nn.Module):
    """
    V2.7 Cross-Attention 融合模块 - 革命性突破 💡
    
    核心创新：
    - 放弃简单拼接，使用 Transformer 交叉注意力机制
    - CNN 边界特征作为 Query："我这里该激活吗？"
    - DINO 语义特征作为 Key/Value："是物体边缘，激活！"
    
    优势：
    1. 每个物理像素询问全局上下文 → 消除上采样错位
    2. 自适应抑制假边界（纹理噪声）→ 增强真边界
    3. 语义引导物理 → 高层理解指导低层细节
    
    架构改进：
    - 先下采样到 56×56 避免显存爆炸（448² = 200K 序列太长）
    - Multi-Head Attention (8 heads)
    - Residual Connection + LayerNorm
    - FFN (Feed-Forward Network)
    - 上采样回 448×448
    """
    def __init__(self, d_model: int = 64, nhead: int = 8, dim_feedforward: int = 256, 
                 dropout: float = 0.1, attn_size: int = 56):
        super().__init__()
        
        self.attn_size = attn_size  # 注意力计算的分辨率（56×56 = 3136，可控）
        
        # 下采样层（448 → 56，降低 8 倍）
        self.downsample = nn.Sequential(
            nn.Conv2d(1, d_model, 3, stride=2, padding=1),  # 448→224
            nn.BatchNorm2d(d_model),
            nn.ReLU(inplace=True),
            nn.Conv2d(d_model, d_model, 3, stride=2, padding=1),  # 224→112
            nn.BatchNorm2d(d_model),
            nn.ReLU(inplace=True),
            nn.Conv2d(d_model, d_model, 3, stride=2, padding=1),  # 112→56
            nn.BatchNorm2d(d_model),
            nn.ReLU(inplace=True)
        )
        
        # 输入投影（已在 downsample 中完成通道变换）
        self.coarse_proj = self.downsample
        self.boundary_proj = self.downsample
        
        # Multi-Head Cross-Attention
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True
        )
        
        # Layer Normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # Feed-Forward Network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout)
        )
        
        # 上采样层（56 → 448，恢复原始分辨率）
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 56→112
            nn.Conv2d(d_model, d_model, 3, padding=1),
            nn.BatchNorm2d(d_model),
            nn.ReLU(inplace=True),
            
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 112→224
            nn.Conv2d(d_model, d_model, 3, padding=1),
            nn.BatchNorm2d(d_model),
            nn.ReLU(inplace=True),
            
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # 224→448
            nn.Conv2d(d_model, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        # 输出投影（32 → 1通道）
        self.output_proj = nn.Sequential(
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid()
        )
        
        # 可学习融合权重
        self.alpha = nn.Parameter(torch.tensor(0.5))
    
    def forward(self, coarse_mask: torch.Tensor, fine_boundary: torch.Tensor) -> torch.Tensor:
        """
        V2.7 Cross-Attention 融合（修复版：避免显存爆炸）
        
        Args:
            coarse_mask: (B, 1, 448, 448) DINO 语义分割
            fine_boundary: (B, 1, 448, 448) CNN 物理边界
        
        Returns:
            final_mask: (B, 1, 448, 448) 融合结果
        """
        B, _, H, W = coarse_mask.shape
        
        # Step 1: 下采样到 56×56（避免 448×448 的巨大序列长度）
        # 原问题：448×448 = 200,704 序列长度 → Attention 矩阵 1290 GB/样本
        # 修复后：56×56 = 3,136 序列长度 → Attention 矩阵 ~6 MB/样本 ✅
        coarse_feat = self.coarse_proj(coarse_mask)        # (B, d_model, 56, 56)
        boundary_feat = self.boundary_proj(fine_boundary)  # (B, d_model, 56, 56)
        
        # Step 2: 重塑为序列格式 (B, 56*56, d_model)
        coarse_seq = coarse_feat.flatten(2).permute(0, 2, 1)    # (B, 3136, d_model)
        boundary_seq = boundary_feat.flatten(2).permute(0, 2, 1)  # (B, 3136, d_model)
        
        # Step 3: Cross-Attention（现在序列长度可控）
        # Query: boundary (CNN 问："我该激活吗？")
        # Key/Value: coarse (DINO 答："这是边缘，激活！")
        attn_output, _ = self.cross_attn(
            query=boundary_seq,      # CNN 边界特征询问
            key=coarse_seq,          # DINO 语义特征提供上下文
            value=coarse_seq
        )  # (B, 3136, d_model)
        
        # Step 4: Residual + Norm
        boundary_seq = self.norm1(boundary_seq + attn_output)
        
        # Step 5: Feed-Forward Network
        ffn_output = self.ffn(boundary_seq)
        boundary_seq = self.norm2(boundary_seq + ffn_output)
        
        # Step 6: 重塑回空间格式 (56×56)
        boundary_feat_refined = boundary_seq.permute(0, 2, 1).view(B, -1, 56, 56)  # (B, d_model, 56, 56)
        
        # Step 7: 上采样回 448×448
        boundary_feat_upsampled = self.upsample(boundary_feat_refined)  # (B, 32, 448, 448)
        
        # Step 8: 输出投影
        refined_mask = self.output_proj(boundary_feat_upsampled)  # (B, 1, 448, 448)
        
        # Step 9: 与原始 coarse_mask 融合（保留语义主导）
        final_mask = self.alpha * coarse_mask + (1 - self.alpha) * refined_mask
        
        return final_mask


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
        
        # V2.9 改进1：局部频率分析（8×8 DCT）
        self.local_freq_module = LocalFrequencyModule(block_size=8)
        
        # V2.9 改进2：多尺度边缘检测（3 尺度 Sobel + Laplacian）
        self.multiscale_sobel = MultiScaleSobelModule()
        
        # V2.9 改进3：高分辨率纹理分支（Hybrid CNN+ViT）
        self.texture_branch = HighResTextureBranch()
        
        # V2.7 核心：轻量级对比学习投影头
        self.proj_head = ProjectionHead(self.embed_dim, proj_dim=128)
        
        # V2.9 改进：纹理特征融合投影层（832→768）
        self.texture_fusion_proj = nn.Conv2d(768 + 64, 768, 1)
        
        # V2.7 核心：UperNet 解码器（主语义分割）
        self.upernet_decoder = UperNetDecoder(
            in_channels_list=[768, 768, 768, 768],  # Layer 3/6/9/12
            fpn_out_channels=256,
            out_channels=1
        )
        
        # V2.9 核心：高分辨率边界分支（10通道：RGB + 多尺度边缘×4 + 局部DCT×3）
        self.high_res_boundary = HighResBoundaryBranch()
        
        # V2.9.2 革命性改进1：内容-痕迹解耦模块
        # 分离 DINO 语义特征和 Noise/Freq 痕迹特征，抑制复杂背景干扰
        self.content_trace_decoupling = ContentTraceDecoupling(
            content_dim=768,  # DINO 特征维度
            trace_dim=256     # Noise/Freq 特征维度
        )
        
        # V2.9.2 革命性改进2：一致性协同推理模块
        # 三流（语义、噪声、频率）置信度评估 + 自适应融合
        self.consistency_reasoning = ConsistencyReasoningModule(
            semantic_dim=768,
            noise_dim=256,
            freq_dim=256,
            fusion_dim=512    # 融合后特征维度
        )
        
        # V2.9.2: 独立的 BayarConv 层（用于提取噪声特征）
        self.bayar_conv = BayarConv2d(3, 32)  # RGB → 噪声特征
        
        # V2.9.2: 特征投影层（噪声和频率特征扩展到 256 维）
        self.noise_proj = nn.Conv2d(32, 256, 1)  # BayarConv 32→256
        self.freq_proj = nn.Conv2d(3, 256, 1)    # LocalFreq 3→256
        
        # V2.8 创新2：Compact Bilinear Pooling 融合模块（显存友好）
        self.attention_fusion = CompactBilinearFusion(
            d_model=256,          # 特征维度
            output_channels=1,    # 输出通道数
            cbp_output_dim=256,   # CBP 输出维度
            downsample_scale=4    # 下采样倍数（448→112）
        )
        
        self.patch_size = self.backbone.patch_embed.patch_size[0]
        self.num_patches = (img_size // self.patch_size) ** 2
        self.feature_size = img_size // self.patch_size
        
        self.features = {}
        self._register_hooks()
    
    def _register_hooks(self):
        """V2.6: 注册多层特征提取钩子（Layer 3/6/9/12）"""
        blocks = self.backbone.blocks
        num_blocks = len(blocks)
        
        # V2.6 UperNet: 提取 4 个层次的特征
        # Layer 3/6/9/12 对应不同的分辨率和语义层次
        if num_blocks >= 12:
            # 标准 ViT-Base: 12 blocks (0-11)
            self.layer_indices = {
                'layer3': 2,   # Block 2 (Layer 3): 高分辨率，细节丰富
                'layer6': 5,   # Block 5 (Layer 6): 中高分辨率
                'layer9': 8,   # Block 8 (Layer 9): 中低分辨率
                'layer12': 11  # Block 11 (Layer 12): 最深层，强语义
            }
        else:
            # 降级为均匀分布
            self.layer_indices = {
                'layer3': max(0, num_blocks // 4 - 1),
                'layer6': max(0, num_blocks // 2 - 1),
                'layer9': max(0, 3 * num_blocks // 4 - 1),
                'layer12': num_blocks - 1
            }
        
        def get_hook(name):
            def hook(module, input, output):
                self.features[name] = output
            return hook
        
        # 注册 4 个层次的钩子
        for name, idx in self.layer_indices.items():
            blocks[idx].register_forward_hook(get_hook(name))
    
    def extract_multi_scale_features(self, x: torch.Tensor) -> dict:
        """
        V2.6: 提取 4 个层次的特征 (Layer 3/6/9/12) 用于 UperNet
        
        ViT 架构所有层输出相同 token 数量，通过 Reshape 和上采样创建多尺度
        
        Returns:
            feat_dict: {
                'layer3': (B, 768, 112, 112),  # Layer 3: 高分辨率
                'layer6': (B, 768, 56, 56),    # Layer 6: 中高分辨率
                'layer9': (B, 768, 28, 28),    # Layer 9: 中低分辨率
                'layer12': (B, 768, 14, 14),   # Layer 12: 强语义
                'upernet_features': [f3, f6, f9, f12],  # 用于 UperNet
                'coarse_mask': coarse_mask     # 用于 HighResBoundaryBranch
            }
        """
        B = x.shape[0]
        self.features = {}
        _ = self.backbone.forward_features(x)
        
        feat_dict = {}
        expected_patches = self.feature_size * self.feature_size  # 28*28 = 784
        
        # 辅助函数：处理 ViT 特征
        def process_vit_feature(feat, target_size):
            if feat.dim() == 3:
                # 移除 class token
                if feat.shape[1] == expected_patches + 1:
                    feat = feat[:, 1:, :]
                elif feat.shape[1] != expected_patches:
                    feat = feat[:, -expected_patches:, :]
                
                # Reshape 到 28x28
                feat = feat.transpose(1, 2).reshape(B, self.embed_dim, 28, 28)
            
            # 上采样到目标尺寸
            if target_size != 28:
                feat = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=False)
            
            return feat
        
        # V2.6: 提取 4 个层次特征并上采样到不同分辨率
        # Layer 3 -> 112x112 (高分辨率，细节丰富)
        feat3 = process_vit_feature(self.features['layer3'], target_size=112)
        feat_dict['layer3'] = feat3
        
        # Layer 6 -> 56x56 (中高分辨率)
        feat6 = process_vit_feature(self.features['layer6'], target_size=56)
        feat_dict['layer6'] = feat6
        
        # Layer 9 -> 28x28 (中低分辨率)
        feat9 = process_vit_feature(self.features['layer9'], target_size=28)
        feat_dict['layer9'] = feat9
        
        # Layer 12 -> 14x14 (最深层，下采样以增强语义）
        feat12 = process_vit_feature(self.features['layer12'], target_size=14)
        feat_dict['layer12'] = feat12
        
        # 用于 UperNet 的特征列表
        feat_dict['upernet_features'] = [feat3, feat6, feat9, feat12]
        
        # V2.2 兼容：提供多尺度特征给旧 decoder / boundary 分支
        feat_dict['layer_early_112'] = feat3
        feat_dict['layer_mid_56'] = feat6
        feat_dict['layer_deep'] = feat9
        
        # 兼容旧字段命名
        feat_dict['layer_early'] = feat3
        feat_dict['layer_mid'] = feat6
        feat_dict['layer_deep_28'] = feat9
        
        # 为旧 decoder 提供 28x28 三层特征
        feat3_28 = F.interpolate(feat3, size=28, mode='bilinear', align_corners=False)
        feat6_28 = F.interpolate(feat6, size=28, mode='bilinear', align_corners=False)
        
        feat_dict['deep_for_decoder'] = [feat3_28, feat6_28, feat9]
        
        return feat_dict
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        V2.9 前向传播 - SOTA 级取证特征提取 🚀
        
        Args:
            x: 输入图像 (B, 3, 448, 448)
        
        Returns:
            final_mask: 最终融合预测 (B, 1, 448, 448)
            coarse_mask: Stage 1 粗定位 (B, 1, 448, 448)
            fine_boundary: Stage 2 精细边界 (B, 1, 448, 448)
            proj_feat: 对比学习特征 (B, 128)
        """
        # V2.9 流程（四大 SOTA 改进集成）：
        
        # Stage 0: 高分辨率纹理特征提取（Hybrid CNN 分支）
        # 防止 ViT Patch 丢失像素级边缘细节
        texture_feat = self.texture_branch(x)  # (B, 64, 112, 112)
        
        # Stage 1: UperNet 多尺度特征金字塔（ViT 语义分支）
        feat_dict = self.extract_multi_scale_features(x)
        
        # V2.9 创新：将纹理特征融合到 layer3（112×112）
        # layer3: (B, 768, 112, 112) + texture: (B, 64, 112, 112) → (B, 832, 112, 112)
        feat_dict['upernet_features'][0] = torch.cat([
            feat_dict['upernet_features'][0],  # layer3 语义特征
            texture_feat                        # CNN 纹理特征
        ], dim=1)  # (B, 768+64, 112, 112)
        
        # 更新 UperNet 输入通道列表（第一层从 768 → 832）
        upernet_features_enhanced = [
            feat_dict['upernet_features'][0],  # (B, 832, 112, 112) - 融合纹理
            feat_dict['upernet_features'][1],  # (B, 768, 56, 56)
            feat_dict['upernet_features'][2],  # (B, 768, 28, 28)
            feat_dict['upernet_features'][3]   # (B, 768, 14, 14)
        ]
        
        # Stage 2: UperNet 解码（PPM + FPN）→ 主语义分割
        # 使用可学习投影层将 832 降回 768
        upernet_features_enhanced[0] = self.texture_fusion_proj(upernet_features_enhanced[0])
        coarse_mask = self.upernet_decoder(upernet_features_enhanced)
        # coarse_mask: (B, 1, 448, 448) 高质量粗定位结果
        
        # Stage 3: 轻量级对比学习（直接从最深层特征提取）
        proj_feat = self.proj_head(feat_dict['layer12'])  # (B, 128)
        
        # ==================== V2.9.2 革命性改进：特征解耦 + 协同推理 ====================
        
        # Stage 3.1: 提取三流特征
        # 1. 语义特征：来自 DINO layer9（28×28，强语义）
        semantic_feat = feat_dict['layer9']  # (B, 768, 28, 28)
        
        # 2. 噪声特征：从独立的 BayarConv 提取
        noise_input = self.bayar_conv(x)  # (B, 32, 448, 448)
        # 下采样到 28×28 与语义特征对齐
        noise_feat = F.adaptive_avg_pool2d(noise_input, (28, 28))  # (B, 32, 28, 28)
        # 通道扩展到 256
        noise_feat = self.noise_proj(noise_feat)  # (B, 256, 28, 28)
        
        # 3. 频率特征：来自 LocalFrequencyModule
        freq_feat_raw = self.local_freq_module(x)  # (B, 3, 56, 56) - 低/中/高频
        # 下采样到 28×28
        freq_feat = F.adaptive_avg_pool2d(freq_feat_raw, (28, 28))  # (B, 3, 28, 28)
        # 通道扩展到 256
        freq_feat = self.freq_proj(freq_feat)  # (B, 256, 28, 28)
        
        # Stage 3.2: 内容-痕迹解耦（分别应用到噪声和频率特征）
        # 解耦噪声特征
        decoupled_noise, content_complexity_noise = self.content_trace_decoupling(
            semantic_feat, noise_feat
        )  # (B, 256, 28, 28), (B, 1, 28, 28)
        
        # 解耦频率特征
        decoupled_freq, content_complexity_freq = self.content_trace_decoupling(
            semantic_feat, freq_feat
        )  # (B, 256, 28, 28), (B, 1, 28, 28)
        
        # Stage 3.3: 一致性协同推理（三流融合）
        fused_feat, fusion_weights, conflict_score = self.consistency_reasoning(
            semantic_feat,    # (B, 768, 28, 28) 语义流
            decoupled_noise,  # (B, 256, 28, 28) 解耦后的噪声流
            decoupled_freq    # (B, 256, 28, 28) 解耦后的频率流
        )
        # fused_feat: (B, 512, 28, 28) 协同推理后的融合特征
        # fusion_weights: (B, 3) 三流的融合权重
        # conflict_score: (B,) 冲突分数
        
        # ==================== 继续原有流程 ====================
        
        # Stage 4: 精细边界检测（V2.9: 10通道输入）
        # RGB(3) + MultiScaleSobel(4) + LocalDCT(3) → 空间域+频域+多尺度
        fine_boundary = self.high_res_boundary(
            image=x,                          # 原始 448×448 图像
            attention_map=coarse_mask,        # UperNet 输出作为软注意力
            multiscale_sobel=self.multiscale_sobel,  # V2.9: 多尺度边缘
            local_freq=self.local_freq_module        # V2.9: 局部 DCT
        )
        # fine_boundary: (B, 1, 448, 448) 高分辨率精细边界
        
        # Stage 5: CBP 融合（双模态交互，显存友好）
        final_mask = self.attention_fusion(coarse_mask, fine_boundary)
        # final_mask: (B, 1, 448, 448) 最终融合结果
        
        # V2.9.2: 返回额外的诊断信息（包括特征向量用于去相关损失）
        return final_mask, coarse_mask, fine_boundary, proj_feat, semantic_feat, decoupled_noise


# ==================== 损失函数 ====================

def dice_loss(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum()
    dice = (2. * intersection + smooth) / (union + smooth)
    return 1 - dice


def extract_boundary_from_mask(mask: torch.Tensor, thickness: int = 3) -> torch.Tensor:
    """
    V2.7 改进：从 mask 中提取边界（支持可调厚度）
    使用形态学膨胀-腐蚀操作
    
    Args:
        mask: (B, 1, H, W) 二值mask
        thickness: 边界厚度（kernel_size），默认 3
    
    Returns:
        boundary: (B, 1, H, W) 边界mask
    """
    kernel_size = thickness
    padding = kernel_size // 2
    
    # 膨胀
    dilated = F.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=padding)
    
    # 腐蚀（使用负的max_pool实现）
    eroded = -F.max_pool2d(-mask, kernel_size=kernel_size, stride=1, padding=padding)
    
    # 边界 = 膨胀 - 腐蚀
    boundary = dilated - eroded
    
    return boundary


# ==================== V2.9.2 创新3：特征去相关损失（防止特征纠缠）====================

class DecorrelationLoss(nn.Module):
    """
    V2.9.2 特征去相关损失（温和版正交约束）
    
    核心思想：
    - 防止 DINOv3 语义特征"带歪"噪声/频率特征
    - 强制语义流（物体轮廓）和痕迹流（物理证据）学习不同的东西
    - 提升跨数据集泛化能力
    
    设计原则：
    - 温和约束：允许一定相关性（|cos| < 0.5），只惩罚过高相关
    - 投影对齐：处理维度不匹配（768 vs 256）
    - 小权重：λ = 0.01-0.02（主损失的 1-2%）
    
    参考：
    - Barlow Twins (ICML 2021): 特征去相关思想
    - TruFor (CVPR 2023): 多流独立性设计
    """
    
    def __init__(self, semantic_dim=768, trace_dim=256, threshold=0.5):
        super().__init__()
        self.threshold = threshold
        
        # 投影层：将语义特征投影到与痕迹特征相同的维度
        self.semantic_proj = nn.Linear(semantic_dim, trace_dim)
    
    def forward(self, semantic_feat, trace_feat):
        """
        Args:
            semantic_feat: (B, 768, H, W) DINO 语义特征
            trace_feat: (B, 256, H, W) Noise/Freq 痕迹特征
        
        Returns:
            decorr_loss: 去相关损失（越小越好）
        """
        B = semantic_feat.shape[0]
        
        # Global Average Pooling → 向量
        semantic_vec = F.adaptive_avg_pool2d(semantic_feat, 1).view(B, -1)  # (B, 768)
        trace_vec = F.adaptive_avg_pool2d(trace_feat, 1).view(B, -1)  # (B, 256)
        
        # 投影到相同维度
        semantic_proj = self.semantic_proj(semantic_vec)  # (B, 256)
        
        # L2 归一化（计算余弦相似度的前提）
        semantic_norm = F.normalize(semantic_proj, p=2, dim=1)
        trace_norm = F.normalize(trace_vec, p=2, dim=1)
        
        # 余弦相似度
        cos_sim = (semantic_norm * trace_norm).sum(dim=1)  # (B,)
        
        # 温和惩罚：只惩罚 |cos| > threshold 的情况
        # 使用 ReLU 确保非负
        decorr_loss = torch.relu(torch.abs(cos_sim) - self.threshold).mean()
        
        return decorr_loss


# ==================== V2.7 创新3：Boundary IoU Loss ====================

def boundary_iou_loss(pred: torch.Tensor, target: torch.Tensor, 
                      thickness: int = 5, smooth: float = 1.0) -> torch.Tensor:
    """
    V2.7 Boundary IoU Loss - 革命性边界损失 🎯
    
    核心思想：
    - 传统 IoU/Dice 只关心区域重叠，忽略边界拓扑
    - Boundary IoU 专门计算边界带的交并比
    - 强制模型预测连续、细腻、无断裂的边界
    
    优势：
    1. 解决"勺把断裂"问题 → 边界必须连续
    2. 解决"两腿空隙"问题 → 拓扑结构必须正确
    3. 解决"毛刺噪声"问题 → 边界必须平滑
    
    Args:
        pred: (B, 1, H, W) 预测概率
        target: (B, 1, H, W) 真值 mask
        thickness: 边界厚度（像素），默认 5
        smooth: 平滑系数，避免除零
    
    Returns:
        loss: Boundary IoU Loss (越小越好)
    """
    # Step 1: 提取边界带
    # 厚度越大，对边界要求越严格
    pred_boundary = extract_boundary_from_mask(pred, thickness=thickness)
    target_boundary = extract_boundary_from_mask(target, thickness=thickness)
    
    # Step 2: 计算边界区域的 IoU
    # 只关注边界像素，而非整个区域
    intersection = (pred_boundary * target_boundary).sum(dim=(1, 2, 3))
    union = pred_boundary.sum(dim=(1, 2, 3)) + target_boundary.sum(dim=(1, 2, 3)) - intersection
    
    # Step 3: Boundary IoU
    boundary_iou = (intersection + smooth) / (union + smooth)
    
    # Step 4: 转换为损失（1 - IoU）
    loss = 1 - boundary_iou.mean()
    
    return loss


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
                 use_hausdorff: bool = True, two_stage: bool = True, 
                 use_decorrelation: bool = True):  # V2.9.2: 去相关损失
        super().__init__()
        self.adaptive = adaptive
        self.use_adaptive_focal = use_adaptive_focal  # V2.1: 自适应Focal Loss
        self.use_hausdorff = use_hausdorff            # V2.1: Hausdorff边界Loss
        self.two_stage = two_stage                    # V2.3: Two-Stage训练
        self.use_decorrelation = use_decorrelation    # V2.9.2: 去相关损失
        
        # V2.9.2: 去相关损失模块（防止特征纠缠）
        if use_decorrelation:
            self.decorr_loss = DecorrelationLoss(
                semantic_dim=768,
                trace_dim=256,
                threshold=0.5
            )
            self.decorr_weight = 0.02  # 温和权重（主损失的 2%）
        
        if adaptive:
            if two_stage:
                # V2.9.2: 7个损失（Final, Coarse, Fine, Boundary, Contrastive, Consistency, Decorr）
                num_losses = 7 if use_decorrelation else 6
                self.adaptive_weights = AdaptiveLossWeights(num_losses=num_losses)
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
        fine_boundary: Optional[torch.Tensor] = None,
        semantic_feat: Optional[torch.Tensor] = None,  # V2.9.2: 语义特征
        trace_feat: Optional[torch.Tensor] = None      # V2.9.2: 痕迹特征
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
            
            # V2.7 创新3: Boundary IoU Loss（强制边界连续性）
            loss_boundary_iou_fine = boundary_iou_loss(fine_boundary, target, thickness=5)
            
            # Loss 4: 一致性loss（确保coarse和fine在篡改区域一致）
            loss_consistency = F.mse_loss(coarse_mask * fine_boundary, mask_pred)
            
            # Loss 5: 对比学习loss
            con_loss = contrastive_loss(proj_feat, target)
            
            # Loss 6: 主要边界loss + V2.7 Boundary IoU
            b_loss = boundary_loss(mask_pred, target, use_hausdorff=self.use_hausdorff)
            loss_boundary_iou_final = boundary_iou_loss(mask_pred, target, thickness=5)
            
            # V2.9.2 Loss 7: 去相关损失（防止特征纠缠）
            if self.use_decorrelation and semantic_feat is not None and trace_feat is not None:
                decorr_loss_value = self.decorr_loss(semantic_feat, trace_feat)
            else:
                decorr_loss_value = torch.tensor(0.0, device=mask_pred.device)
            
            if self.adaptive:
                # V2.9.2: 自适应加权 7 个loss（新增去相关损失）
                losses = [
                    loss_final_focal + loss_final_dice,  # 主要loss
                    loss_coarse,                         # 粗定位辅助
                    loss_fine + loss_boundary_iou_fine,  # 精细边界 + Boundary IoU
                    b_loss + loss_boundary_iou_final,    # 边界 + Boundary IoU
                    con_loss,                            # 对比学习
                    loss_consistency                     # 一致性
                ]
                
                # V2.9.2: 添加去相关损失
                if self.use_decorrelation:
                    losses.append(decorr_loss_value)
                
                total_loss, weights = self.adaptive_weights(losses)
                
                loss_dict = {
                    'final': (loss_final_focal + loss_final_dice).item(),
                    'coarse': loss_coarse.item(),
                    'fine': loss_fine.item(),
                    'boundary': b_loss.item(),
                    'boundary_iou_fine': loss_boundary_iou_fine.item(),  # V2.7
                    'boundary_iou_final': loss_boundary_iou_final.item(),  # V2.7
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
                
                # V2.9.2: 添加去相关损失到字典
                if self.use_decorrelation:
                    loss_dict['decorrelation'] = decorr_loss_value.item()
                    loss_dict['w_decorrelation'] = weights[6]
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
