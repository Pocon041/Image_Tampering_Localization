"""
多分支图像篡改定位模型
- RGB分支：学习语义与结构线索
- 频域分支：DCT频谱特征，捕捉JPEG压缩伪影
- 纹理分支：SRM高通滤波，捕捉噪声不一致性
- 门控融合：自适应学习各分支权重
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Optional


# ==================== SRM滤波器（固定权重） ====================

def get_srm_kernels() -> torch.Tensor:
    """
    获取SRM（Steganalysis Rich Model）高通滤波器核
    用于提取图像噪声残差，对篡改边界和噪声不一致性敏感
    """
    # 3个经典SRM核
    srm_kernels = []
    
    # 核1: 一阶边缘检测
    k1 = np.array([
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 1, -1, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0]
    ], dtype=np.float32)
    srm_kernels.append(k1)
    
    # 核2: 二阶边缘检测
    k2 = np.array([
        [0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, -2, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0]
    ], dtype=np.float32)
    srm_kernels.append(k2)
    
    # 核3: 三阶SQUARE
    k3 = np.array([
        [0, 0, 0, 0, 0],
        [0, -1, 2, -1, 0],
        [0, 2, -4, 2, 0],
        [0, -1, 2, -1, 0],
        [0, 0, 0, 0, 0]
    ], dtype=np.float32) / 4.0
    srm_kernels.append(k3)
    
    # 核4: Laplacian
    k4 = np.array([
        [0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 1, -4, 1, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0]
    ], dtype=np.float32)
    srm_kernels.append(k4)
    
    # 核5: 高阶边缘
    k5 = np.array([
        [-1, 2, -2, 2, -1],
        [2, -6, 8, -6, 2],
        [-2, 8, -12, 8, -2],
        [2, -6, 8, -6, 2],
        [-1, 2, -2, 2, -1]
    ], dtype=np.float32) / 12.0
    srm_kernels.append(k5)
    
    # 堆叠并扩展为3通道输入
    kernels = np.stack(srm_kernels, axis=0)  # (5, 5, 5)
    kernels = np.expand_dims(kernels, axis=1)  # (5, 1, 5, 5)
    kernels = np.tile(kernels, (1, 3, 1, 1))  # (5, 3, 5, 5) 对RGB三通道求和
    
    return torch.from_numpy(kernels).float()


# ==================== DCT变换模块 ====================

class DCTLayer(nn.Module):
    """
    可微分的DCT变换层
    将图像转换到频域，提取DCT系数图
    """
    
    def __init__(self, block_size: int = 8):
        super().__init__()
        self.block_size = block_size
        
        # 预计算DCT基矩阵
        dct_matrix = self._create_dct_matrix(block_size)
        self.register_buffer('dct_matrix', dct_matrix)
    
    def _create_dct_matrix(self, n: int) -> torch.Tensor:
        """创建DCT变换矩阵"""
        dct_m = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            for j in range(n):
                if i == 0:
                    dct_m[i, j] = 1.0 / np.sqrt(n)
                else:
                    dct_m[i, j] = np.sqrt(2.0 / n) * np.cos((2*j + 1) * i * np.pi / (2*n))
        return torch.from_numpy(dct_m)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        对输入图像进行分块DCT变换
        Args:
            x: (B, C, H, W) 输入图像
        Returns:
            (B, C*64, H//8, W//8) DCT系数图（每个8x8块展开为64维）
        """
        B, C, H, W = x.shape
        bs = self.block_size
        
        # 确保尺寸是block_size的倍数
        pad_h = (bs - H % bs) % bs
        pad_w = (bs - W % bs) % bs
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
        
        _, _, H_pad, W_pad = x.shape
        
        # 分块: (B, C, H/8, 8, W/8, 8)
        x = x.view(B, C, H_pad // bs, bs, W_pad // bs, bs)
        x = x.permute(0, 1, 2, 4, 3, 5).contiguous()  # (B, C, H/8, W/8, 8, 8)
        
        # DCT变换: D * x * D^T
        dct_coeffs = torch.matmul(self.dct_matrix, x)
        dct_coeffs = torch.matmul(dct_coeffs, self.dct_matrix.t())
        
        # 展开每个块: (B, C, H/8, W/8, 64)
        dct_coeffs = dct_coeffs.view(B, C, H_pad // bs, W_pad // bs, bs * bs)
        
        # 重排为特征图: (B, C*64, H/8, W/8)
        dct_coeffs = dct_coeffs.permute(0, 1, 4, 2, 3).contiguous()
        dct_coeffs = dct_coeffs.view(B, C * bs * bs, H_pad // bs, W_pad // bs)
        
        return dct_coeffs


# ==================== 基础卷积模块 ====================

class ConvBNReLU(nn.Module):
    """卷积 + BatchNorm + ReLU"""
    
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, 
                 stride: int = 1, padding: int = 1, groups: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, 
                              groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class ResidualBlock(nn.Module):
    """残差块"""
    
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = ConvBNReLU(channels, channels)
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(channels)
        )
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.conv1(x)
        out = self.conv2(out)
        out = out + identity
        return self.relu(out)


# ==================== 各分支编码器 ====================

class RGBEncoder(nn.Module):
    """
    RGB分支编码器
    使用轻量CNN提取语义特征
    """
    
    def __init__(self, out_channels: int = 256):
        super().__init__()
        
        self.stem = nn.Sequential(
            ConvBNReLU(3, 64, 7, 2, 3),      # /2
            ConvBNReLU(64, 64)
        )
        
        self.stage1 = nn.Sequential(
            nn.MaxPool2d(2),                  # /4
            ConvBNReLU(64, 128),
            ResidualBlock(128)
        )
        
        self.stage2 = nn.Sequential(
            nn.MaxPool2d(2),                  # /8
            ConvBNReLU(128, 256),
            ResidualBlock(256)
        )
        
        self.stage3 = nn.Sequential(
            nn.MaxPool2d(2),                  # /16
            ConvBNReLU(256, out_channels),
            ResidualBlock(out_channels)
        )
        
        # 多尺度特征输出
        self.out_channels = out_channels
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            f1: 1/4尺度特征
            f2: 1/8尺度特征  
            f3: 1/16尺度特征
        """
        x = self.stem(x)        # 1/2
        f1 = self.stage1(x)     # 1/4, 128ch
        f2 = self.stage2(f1)    # 1/8, 256ch
        f3 = self.stage3(f2)    # 1/16, 256ch
        return f1, f2, f3


class SRMEncoder(nn.Module):
    """
    SRM纹理分支编码器
    使用固定SRM滤波器提取噪声残差，再用CNN编码
    """
    
    def __init__(self, out_channels: int = 256):
        super().__init__()
        
        # 固定SRM滤波器（不可训练）
        srm_kernels = get_srm_kernels()
        self.register_buffer('srm_kernels', srm_kernels)
        
        # 从SRM特征开始编码
        self.stem = nn.Sequential(
            ConvBNReLU(5, 64, 3, 1, 1),      # 5个SRM核输出
            ConvBNReLU(64, 64)
        )
        
        self.stage1 = nn.Sequential(
            nn.MaxPool2d(2),                  # /2
            ConvBNReLU(64, 128),
            ResidualBlock(128)
        )
        
        self.stage2 = nn.Sequential(
            nn.MaxPool2d(2),                  # /4
            ConvBNReLU(128, 192),
            ResidualBlock(192)
        )
        
        self.stage3 = nn.Sequential(
            nn.MaxPool2d(2),                  # /8
            ConvBNReLU(192, out_channels),
            ResidualBlock(out_channels)
        )
        
        self.out_channels = out_channels
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W) RGB输入
        Returns:
            (B, out_channels, H/8, W/8) 纹理特征
        """
        # SRM滤波（固定权重）
        srm_out = F.conv2d(x, self.srm_kernels, padding=2)  # (B, 5, H, W)
        
        # 编码
        x = self.stem(srm_out)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        
        return x


class DCTEncoder(nn.Module):
    """
    DCT频域分支编码器
    提取DCT系数并编码
    """
    
    def __init__(self, out_channels: int = 256):
        super().__init__()
        
        self.dct = DCTLayer(block_size=8)
        
        # DCT系数编码器（输入: 3*64=192通道）
        self.stem = nn.Sequential(
            ConvBNReLU(192, 128, 1, 1, 0),   # 1x1降维
            ConvBNReLU(128, 128)
        )
        
        self.stage1 = nn.Sequential(
            nn.MaxPool2d(2),                  # /2 (相对于DCT输出)
            ConvBNReLU(128, 192),
            ResidualBlock(192)
        )
        
        self.stage2 = nn.Sequential(
            ConvBNReLU(192, out_channels),
            ResidualBlock(out_channels)
        )
        
        self.out_channels = out_channels
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W) RGB输入
        Returns:
            (B, out_channels, H/16, W/16) 频域特征
        """
        # DCT变换: (B, 192, H/8, W/8)
        dct_coeffs = self.dct(x)
        
        # 编码
        x = self.stem(dct_coeffs)
        x = self.stage1(x)      # /16相对于原图
        x = self.stage2(x)
        
        return x


# ==================== 门控融合模块 ====================

class GatedFusion(nn.Module):
    """
    门控融合模块
    自适应学习各分支特征的融合权重
    """
    
    def __init__(self, channels: int, num_branches: int = 3):
        super().__init__()
        
        self.num_branches = num_branches
        
        # 为每个分支学习门控权重
        self.gate_convs = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(channels, channels // 4, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(channels // 4, 1, 1)
            ) for _ in range(num_branches)
        ])
        
        # 融合后的精炼
        self.refine = nn.Sequential(
            ConvBNReLU(channels, channels),
            ResidualBlock(channels)
        )
    
    def forward(self, features: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            features: 各分支特征列表，每个形状为 (B, C, H, W)
        Returns:
            fused: 融合后的特征 (B, C, H, W)
            gates: 门控权重 (B, num_branches)，用于可解释性分析
        """
        assert len(features) == self.num_branches
        
        # 计算各分支门控权重
        gate_logits = []
        for i, feat in enumerate(features):
            g = self.gate_convs[i](feat)  # (B, 1, 1, 1)
            gate_logits.append(g)
        
        # Softmax归一化
        gate_logits = torch.cat(gate_logits, dim=1)  # (B, num_branches, 1, 1)
        gates = F.softmax(gate_logits, dim=1)        # (B, num_branches, 1, 1)
        
        # 加权融合
        fused = torch.zeros_like(features[0])
        for i, feat in enumerate(features):
            fused = fused + gates[:, i:i+1, :, :] * feat
        
        # 精炼
        fused = self.refine(fused)
        
        # 返回门控权重用于分析
        gates_flat = gates.squeeze(-1).squeeze(-1)  # (B, num_branches)
        
        return fused, gates_flat


# ==================== 解码器 ====================

class UpsampleBlock(nn.Module):
    """上采样模块"""
    
    def __init__(self, in_ch: int, out_ch: int, skip_ch: int = 0):
        super().__init__()
        
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        
        total_ch = in_ch + skip_ch
        self.conv = nn.Sequential(
            ConvBNReLU(total_ch, out_ch),
            ConvBNReLU(out_ch, out_ch),
            ResidualBlock(out_ch)
        )
    
    def forward(self, x: torch.Tensor, skip: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.up(x)
        if skip is not None:
            # 确保尺寸匹配
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class SegmentationDecoder(nn.Module):
    """
    分割解码器
    渐进式上采样 + 跳跃连接
    """
    
    def __init__(self, in_channels: int = 256):
        super().__init__()
        
        # 从1/16上采样到原图
        self.up1 = UpsampleBlock(in_channels, 192)        # 1/16 -> 1/8
        self.up2 = UpsampleBlock(192, 128)                # 1/8 -> 1/4
        self.up3 = UpsampleBlock(128, 64)                 # 1/4 -> 1/2
        self.up4 = UpsampleBlock(64, 32)                  # 1/2 -> 1/1
        
        # 边界增强头
        self.boundary_head = nn.Sequential(
            ConvBNReLU(32, 16),
            nn.Conv2d(16, 1, 1),
            nn.Sigmoid()
        )
        
        # 主分割头
        self.seg_head = nn.Sequential(
            ConvBNReLU(32, 32),
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor, target_size: Tuple[int, int]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, C, H/16, W/16) 融合特征
            target_size: (H, W) 目标输出尺寸
        Returns:
            mask: (B, 1, H, W) 篡改区域概率图
            boundary: (B, 1, H, W) 边界概率图
        """
        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        x = self.up4(x)
        
        # 确保输出尺寸匹配
        if x.shape[2:] != target_size:
            x = F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)
        
        mask = self.seg_head(x)
        boundary = self.boundary_head(x)
        
        return mask, boundary


# ==================== 完整模型 ====================

class MultiModalForgeryDetector(nn.Module):
    """
    多模态篡改检测网络
    
    创新点:
    1. 显式频域先验注入 - DCT分支直接提取频谱特征
    2. 纹理残差分支 - SRM滤波器提取噪声不一致性
    3. 门控融合 - 自适应学习各分支重要性
    4. 双任务学习 - 同时预测mask和boundary
    """
    
    def __init__(self, base_channels: int = 256):
        super().__init__()
        
        # 三个分支编码器
        self.rgb_encoder = RGBEncoder(out_channels=base_channels)
        self.srm_encoder = SRMEncoder(out_channels=base_channels)
        self.dct_encoder = DCTEncoder(out_channels=base_channels)
        
        # 特征对齐（将不同尺度对齐到1/16）
        self.rgb_align = nn.Sequential(
            nn.MaxPool2d(2),  # RGB的1/8 -> 1/16
            ConvBNReLU(base_channels, base_channels, 1, 1, 0)
        )
        self.srm_align = nn.Sequential(
            nn.MaxPool2d(2),  # SRM的1/8 -> 1/16
            ConvBNReLU(base_channels, base_channels, 1, 1, 0)
        )
        # DCT已经是1/16，只做通道对齐
        self.dct_align = ConvBNReLU(base_channels, base_channels, 1, 1, 0)
        
        # 门控融合
        self.gated_fusion = GatedFusion(base_channels, num_branches=3)
        
        # 解码器
        self.decoder = SegmentationDecoder(in_channels=base_channels)
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> dict:
        """
        前向传播
        
        Args:
            x: (B, 3, H, W) 输入图像
        
        Returns:
            dict包含:
                - mask: (B, 1, H, W) 篡改区域概率图
                - boundary: (B, 1, H, W) 边界概率图
                - gates: (B, 3) 各分支门控权重 [RGB, SRM, DCT]
        """
        B, C, H, W = x.shape
        
        # RGB分支
        _, _, rgb_feat = self.rgb_encoder(x)  # 1/16
        
        # SRM纹理分支
        srm_feat = self.srm_encoder(x)  # 1/8
        
        # DCT频域分支
        dct_feat = self.dct_encoder(x)  # 1/16
        
        # 特征对齐到相同尺度
        rgb_aligned = self.rgb_align(rgb_feat)
        srm_aligned = self.srm_align(srm_feat)
        dct_aligned = self.dct_align(dct_feat)
        
        # 确保尺寸完全一致
        target_h, target_w = rgb_aligned.shape[2:]
        if srm_aligned.shape[2:] != (target_h, target_w):
            srm_aligned = F.interpolate(srm_aligned, size=(target_h, target_w), 
                                        mode='bilinear', align_corners=False)
        if dct_aligned.shape[2:] != (target_h, target_w):
            dct_aligned = F.interpolate(dct_aligned, size=(target_h, target_w),
                                        mode='bilinear', align_corners=False)
        
        # 门控融合
        fused, gates = self.gated_fusion([rgb_aligned, srm_aligned, dct_aligned])
        
        # 解码
        mask, boundary = self.decoder(fused, (H, W))
        
        return {
            'mask': mask,
            'boundary': boundary,
            'gates': gates
        }


# ==================== 损失函数 ====================

def dice_loss(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """Dice损失"""
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum()
    
    dice = (2. * intersection + smooth) / (union + smooth)
    return 1 - dice


def boundary_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """边界损失 - 使用形态学梯度提取边界"""
    # 从mask生成边界GT
    kernel = torch.ones(1, 1, 3, 3, device=target.device)
    dilated = F.conv2d(target, kernel, padding=1)
    eroded = -F.conv2d(-target, kernel, padding=1)
    boundary_gt = (dilated > 0).float() * (eroded < target.shape[2] * target.shape[3]).float()
    boundary_gt = (boundary_gt > 0).float() - target
    boundary_gt = boundary_gt.clamp(0, 1)
    
    # BCE损失
    return F.binary_cross_entropy(pred, boundary_gt)


class CombinedLoss(nn.Module):
    """
    组合损失函数
    BCE + Dice + Boundary
    """
    
    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.3, 
                 boundary_weight: float = 0.2):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.boundary_weight = boundary_weight
        self.bce = nn.BCELoss()
    
    def forward(self, outputs: dict, target: torch.Tensor, 
                boundary_target: Optional[torch.Tensor] = None) -> dict:
        """
        计算损失
        
        Args:
            outputs: 模型输出字典
            target: (B, 1, H, W) mask真值
            boundary_target: (B, 1, H, W) 边界真值（可选，会自动从mask生成）
        
        Returns:
            dict包含各项损失和总损失
        """
        mask_pred = outputs['mask']
        boundary_pred = outputs['boundary']
        
        # Mask损失
        bce = self.bce(mask_pred, target)
        dice = dice_loss(mask_pred, target)
        
        # 边界损失
        if boundary_target is None:
            # 从mask生成边界GT（使用Sobel算子）
            sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                                   dtype=torch.float32, device=target.device).view(1, 1, 3, 3)
            sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                                   dtype=torch.float32, device=target.device).view(1, 1, 3, 3)
            
            grad_x = F.conv2d(target, sobel_x, padding=1)
            grad_y = F.conv2d(target, sobel_y, padding=1)
            boundary_target = torch.sqrt(grad_x**2 + grad_y**2)
            boundary_target = (boundary_target > 0.1).float()
        
        boundary = self.bce(boundary_pred, boundary_target)
        
        # 总损失
        total = self.bce_weight * bce + self.dice_weight * dice + self.boundary_weight * boundary
        
        return {
            'total': total,
            'bce': bce,
            'dice': dice,
            'boundary': boundary
        }


# ==================== 一致性损失（用于域泛化） ====================

class ConsistencyLoss(nn.Module):
    """
    一致性损失
    同一图像在不同增强下的预测应该一致
    """
    
    def __init__(self, weight: float = 0.1):
        super().__init__()
        self.weight = weight
    
    def forward(self, pred1: torch.Tensor, pred2: torch.Tensor) -> torch.Tensor:
        """
        计算两个预测之间的一致性损失
        
        Args:
            pred1: 原图预测 (B, 1, H, W)
            pred2: 增强图预测 (B, 1, H, W)
        
        Returns:
            一致性损失
        """
        # L2距离
        return self.weight * F.mse_loss(pred1, pred2)


if __name__ == '__main__':
    # 测试模型
    model = MultiModalForgeryDetector(base_channels=256)
    
    # 测试输入
    x = torch.randn(2, 3, 512, 512)
    
    # 前向传播
    with torch.no_grad():
        outputs = model(x)
    
    print(f"输入形状: {x.shape}")
    print(f"Mask输出形状: {outputs['mask'].shape}")
    print(f"Boundary输出形状: {outputs['boundary'].shape}")
    print(f"门控权重: {outputs['gates']}")
    print(f"Mask范围: [{outputs['mask'].min():.4f}, {outputs['mask'].max():.4f}]")
    
    # 统计参数
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    
    # 测试损失
    target = torch.randint(0, 2, (2, 1, 512, 512)).float()
    criterion = CombinedLoss()
    losses = criterion(outputs, target)
    print(f"总损失: {losses['total']:.4f}")
