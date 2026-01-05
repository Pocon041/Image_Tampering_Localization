"""
模型模块 V1.3 - SOTA级图像篡改定位模型
新增特性：
- ELA (Error Level Analysis) 分支 - 检测JPEG压缩痕迹
- ASPP (Atrous Spatial Pyramid Pooling) - 多尺度特征提取
- 深度监督 (Deep Supervision) - 多层级损失
- 4层特征金字塔 (更丰富的多尺度信息)
- 改进的特征融合机制
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Dict
import timm
import numpy as np
import io
from PIL import Image


# ==================== ELA分支 ====================

class ELABranch(nn.Module):
    """Error Level Analysis分支 - 检测JPEG压缩不一致"""
    
    def __init__(self, out_channels: int = 64):
        super().__init__()
        # ELA特征编码器
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        # 下采样到特征图尺寸
        self.downsample = nn.Sequential(
            nn.Conv2d(out_channels, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 192, 3, stride=2, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.Conv2d(192, 192, 3, stride=2, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, ela_img: torch.Tensor) -> torch.Tensor:
        """
        Args:
            ela_img: ELA图像 (B, 3, H, W)
        Returns:
            ela_feat: ELA特征 (B, 192, H/16, W/16)
        """
        feat = self.encoder(ela_img)
        feat = self.downsample(feat)
        return feat


# ==================== SRM噪声分支 ====================

class SRMConv(nn.Module):
    """SRM滤波器 - 提取图像噪声特征"""
    
    def __init__(self):
        super().__init__()
        self.srm_kernels = self._get_srm_kernels()
        self.srm_conv = nn.Conv2d(3, 30, kernel_size=5, padding=2, bias=False)
        self.srm_conv.weight.data = self.srm_kernels
        self.srm_conv.weight.requires_grad = False
        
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
        filter1 = np.array([
            [0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0],
            [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]
        ], dtype=np.float32) / 4.0
        
        filter2 = np.array([
            [-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2],
            [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]
        ], dtype=np.float32) / 12.0
        
        filter3 = np.array([
            [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, -2, 1, 0],
            [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]
        ], dtype=np.float32)
        
        kernels = []
        for f in [filter1, filter2, filter3]:
            for _ in range(10):
                k = np.rot90(f, k=np.random.randint(4))
                if np.random.rand() > 0.5:
                    k = np.fliplr(k)
                kernel = np.stack([k, k, k], axis=0)
                kernels.append(kernel)
        
        return torch.from_numpy(np.stack(kernels, axis=0)).float()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        noise = self.srm_conv(x)
        return self.noise_encoder(noise)


class NoiseBranch(nn.Module):
    """噪声分支"""
    
    def __init__(self, out_channels: int = 192):
        super().__init__()
        self.srm = SRMConv()
        self.downsample = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, out_channels, 3, stride=2, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, stride=2, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        noise_feat = self.srm(x)
        return self.downsample(noise_feat)


# ==================== ASPP模块 ====================

class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling - 多尺度特征提取"""
    
    def __init__(self, in_channels: int, out_channels: int = 256, rates: List[int] = [6, 12, 18]):
        super().__init__()
        
        # 1x1卷积
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # 空洞卷积
        self.atrous_convs = nn.ModuleList()
        for rate in rates:
            self.atrous_convs.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=rate, dilation=rate, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ))
        
        # 全局平均池化
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # 融合层
        self.fusion = nn.Sequential(
            nn.Conv2d(out_channels * (2 + len(rates)), out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[2:]
        
        feat1 = self.conv1(x)
        feats = [feat1]
        
        for atrous_conv in self.atrous_convs:
            feats.append(atrous_conv(x))
        
        global_feat = self.global_pool(x)
        global_feat = F.interpolate(global_feat, size=size, mode='bilinear', align_corners=False)
        feats.append(global_feat)
        
        return self.fusion(torch.cat(feats, dim=1))


# ==================== 注意力模块 ====================

class ChannelAttention(nn.Module):
    """通道注意力"""
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return x * self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    """空间注意力"""
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn = self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * attn


class CBAM(nn.Module):
    """CBAM注意力模块"""
    def __init__(self, channels: int):
        super().__init__()
        self.ca = ChannelAttention(channels)
        self.sa = SpatialAttention()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ca(x)
        x = self.sa(x)
        return x


class CrossModalFusion(nn.Module):
    """跨模态特征融合 - 融合RGB、噪声、ELA特征"""
    
    def __init__(self, channels: int):
        super().__init__()
        self.query = nn.Conv2d(channels, channels // 4, 1)
        self.key = nn.Conv2d(channels, channels // 4, 1)
        self.value = nn.Conv2d(channels, channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.fusion = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, rgb: torch.Tensor, noise: torch.Tensor, ela: torch.Tensor) -> torch.Tensor:
        B, C, H, W = rgb.shape
        
        # 注意力融合
        q = self.query(rgb).view(B, -1, H * W).permute(0, 2, 1)
        k = self.key(noise).view(B, -1, H * W)
        v = self.value(ela).view(B, -1, H * W)
        
        attn = torch.bmm(q, k)
        attn = F.softmax(attn / (C // 4) ** 0.5, dim=-1)
        
        out = torch.bmm(v, attn.permute(0, 2, 1)).view(B, C, H, W)
        rgb_enhanced = rgb + self.gamma * out
        
        # 拼接融合
        fused = self.fusion(torch.cat([rgb_enhanced, noise, ela], dim=1))
        return fused


# ==================== 边界检测分支 ====================

class BoundaryBranch(nn.Module):
    """边界检测分支"""
    
    def __init__(self, in_channels: int = 768):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),
            nn.Sigmoid()
        )
        self.proj = nn.Conv2d(128, in_channels // 4, 1)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.encoder(x)
        boundary = self.head(feat)
        proj = self.proj(feat)
        return boundary, proj


# ==================== 深度监督解码器 ====================

class DeepSupervisionDecoder(nn.Module):
    """带深度监督的解码器"""
    
    def __init__(self, in_channels: int = 768, dropout: float = 0.1):
        super().__init__()
        
        # ASPP多尺度特征
        self.aspp = ASPP(in_channels, 512, rates=[6, 12, 18])
        
        # 边界分支
        self.boundary_branch = BoundaryBranch(512)
        
        # 边界特征融合
        self.boundary_fusion = nn.Conv2d(512 + 512 // 4, 512, 1)
        
        # 解码器层 (28 -> 56 -> 112 -> 224 -> 448)
        self.up1 = self._make_up_block(512, 256, dropout)
        self.up2 = self._make_up_block(256, 128, dropout)
        self.up3 = self._make_up_block(128, 64, dropout)
        self.up4 = self._make_up_block(64, 32, dropout)
        
        # CBAM注意力
        self.cbam1 = CBAM(256)
        self.cbam2 = CBAM(128)
        self.cbam3 = CBAM(64)
        
        # 深度监督头
        self.ds_head1 = nn.Conv2d(256, 1, 1)  # 56x56
        self.ds_head2 = nn.Conv2d(128, 1, 1)  # 112x112
        self.ds_head3 = nn.Conv2d(64, 1, 1)   # 224x224
        
        # 主输出头
        self.output_head = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(16, 1, 1),
            nn.Sigmoid()
        )
        
        # 对比学习投影头
        self.proj_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128)
        )

    def _make_up_block(self, in_ch: int, out_ch: int, dropout: float) -> nn.Module:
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
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Returns:
            dict with keys: mask, boundary, proj, ds1, ds2, ds3
        """
        # ASPP
        x = self.aspp(x)  # (B, 512, 28, 28)
        
        # 对比学习特征
        proj_feat = F.normalize(self.proj_head(x), dim=-1)
        
        # 边界分支
        boundary_small, boundary_proj = self.boundary_branch(x)
        x = torch.cat([x, boundary_proj], dim=1)
        x = self.boundary_fusion(x)
        
        # 解码 + 深度监督
        x = self.up1(x)  # 56x56
        x = self.cbam1(x)
        ds1 = torch.sigmoid(self.ds_head1(x))
        
        x = self.up2(x)  # 112x112
        x = self.cbam2(x)
        ds2 = torch.sigmoid(self.ds_head2(x))
        
        x = self.up3(x)  # 224x224
        x = self.cbam3(x)
        ds3 = torch.sigmoid(self.ds_head3(x))
        
        x = self.up4(x)  # 448x448
        mask = self.output_head(x)
        
        # 上采样边界
        boundary = F.interpolate(boundary_small, size=(448, 448), mode='bilinear', align_corners=False)
        
        return {
            'mask': mask,
            'boundary': boundary,
            'proj': proj_feat,
            'ds1': ds1,
            'ds2': ds2,
            'ds3': ds3
        }


# ==================== 主模型 ====================

class DINOv3ForgeryDetectorV3(nn.Module):
    """V1.3 SOTA级篡改定位模型
    
    特性：
    - DINOv3骨干 (features_only模式)
    - ELA分支 (JPEG压缩痕迹)
    - SRM噪声分支
    - ASPP多尺度特征
    - 跨模态融合
    - 深度监督
    - CBAM注意力
    """
    
    def __init__(
        self,
        backbone_name: str = 'timm/vit_base_patch16_dinov3.lvd1689m',
        img_size: int = 448,
        freeze_backbone: bool = True
    ):
        super().__init__()
        
        self.img_size = img_size
        
        # DINOv3骨干 - 使用features_only获取多尺度特征
        try:
            self.backbone = timm.create_model(
                backbone_name, pretrained=True, features_only=True, img_size=img_size
            )
        except:
            self.backbone = timm.create_model(
                'timm/vit_base_patch16_dinov3.lvd1689m', pretrained=True, features_only=True, img_size=img_size
            )
        
        self.embed_dim = 768  # DINOv3 base的embed_dim
        
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # 多模态分支
        self.noise_branch = NoiseBranch(out_channels=self.embed_dim)
        self.ela_branch = ELABranch(out_channels=64)
        
        # ELA特征投影
        self.ela_proj = nn.Sequential(
            nn.Conv2d(192, self.embed_dim, 1),
            nn.BatchNorm2d(self.embed_dim),
            nn.ReLU(inplace=True)
        )
        
        # 跨模态融合
        self.cross_fusion = CrossModalFusion(self.embed_dim)
        
        # 解码器
        self.decoder = DeepSupervisionDecoder(in_channels=self.embed_dim, dropout=0.1)
        
        # 特征提取设置
        self.patch_size = 16
        self.feature_size = img_size // self.patch_size

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """使用features_only模式提取特征"""
        # features_only=True返回多尺度特征列表
        feats = self.backbone(x)
        
        # 取最后一层特征，或融合多层
        if isinstance(feats, (list, tuple)):
            # 融合多层特征（加权平均）
            if len(feats) >= 4:
                weights = [0.1, 0.2, 0.3, 0.4]
                fused = sum(w * f for w, f in zip(weights, feats[-4:]))
            else:
                fused = feats[-1]
        else:
            fused = feats
        
        # 确保是4D张量 (B, C, H, W)
        if fused.dim() == 3:
            B, N, C = fused.shape
            H = W = int(N ** 0.5)
            fused = fused.transpose(1, 2).reshape(B, C, H, W)
        
        return fused
    
    def forward(self, x: torch.Tensor, ela: torch.Tensor = None) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: 输入图像 (B, 3, 448, 448)
            ela: ELA图像 (B, 3, 448, 448)，如果为None则使用x
        
        Returns:
            dict: mask, boundary, proj, ds1, ds2, ds3
        """
        if ela is None:
            ela = x
        
        # 提取各分支特征
        rgb_feat = self.extract_features(x)
        noise_feat = self.noise_branch(x)
        ela_feat = self.ela_proj(self.ela_branch(ela))
        
        # 跨模态融合
        fused = self.cross_fusion(rgb_feat, noise_feat, ela_feat)
        
        # 解码
        outputs = self.decoder(fused)
        return outputs


# 兼容接口
DINOv3ForgeryDetector = DINOv3ForgeryDetectorV3


# ==================== 损失函数 ====================

def dice_loss(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    intersection = (pred_flat * target_flat).sum()
    return 1 - (2. * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)


def focal_loss(pred: torch.Tensor, target: torch.Tensor, alpha: float = 0.75, gamma: float = 2.0) -> torch.Tensor:
    eps = 1e-7
    pred = torch.clamp(pred, eps, 1 - eps)
    pt = pred * target + (1 - pred) * (1 - target)
    focal_weight = (1 - pt) ** gamma
    alpha_weight = alpha * target + (1 - alpha) * (1 - target)
    bce = -target * torch.log(pred) - (1 - target) * torch.log(1 - pred)
    return (alpha_weight * focal_weight * bce).mean()


def boundary_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                           dtype=torch.float32, device=target.device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                           dtype=torch.float32, device=target.device).view(1, 1, 3, 3)
    
    edge_x = F.conv2d(target, sobel_x, padding=1)
    edge_y = F.conv2d(target, sobel_y, padding=1)
    target_boundary = (torch.sqrt(edge_x ** 2 + edge_y ** 2) > 0.1).float()
    
    return 0.5 * F.binary_cross_entropy(pred, target_boundary) + 0.5 * dice_loss(pred, target_boundary)


def contrastive_loss(proj_feat: torch.Tensor, target: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    B = proj_feat.shape[0]
    if B < 2:
        return torch.tensor(0.0, device=proj_feat.device)
    
    forgery_ratio = target.view(B, -1).mean(dim=1)
    labels = (forgery_ratio > 0.1).float().unsqueeze(1)
    
    sim_matrix = torch.mm(proj_feat, proj_feat.t()) / temperature
    pos_mask = (labels == labels.t()).float()
    eye = torch.eye(B, device=proj_feat.device)
    pos_mask = pos_mask * (1 - eye)
    
    if pos_mask.sum() == 0:
        return torch.tensor(0.0, device=proj_feat.device)
    
    exp_sim = torch.exp(sim_matrix)
    pos_sim = (exp_sim * pos_mask).sum(dim=1)
    all_sim = (exp_sim * (1 - eye)).sum(dim=1)
    
    loss = -torch.log(pos_sim / (all_sim + 1e-8) + 1e-8)
    loss = loss[pos_mask.sum(dim=1) > 0].mean()
    
    return loss if not torch.isnan(loss) else torch.tensor(0.0, device=proj_feat.device)


class AdaptiveLossWeights(nn.Module):
    """自适应损失权重"""
    
    def __init__(self, num_losses: int = 7):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(num_losses))
    
    def forward(self, losses: List[torch.Tensor]) -> Tuple[torch.Tensor, List[float]]:
        total_loss = 0
        weights = []
        for i, loss in enumerate(losses):
            precision = torch.exp(-self.log_vars[i])
            total_loss += precision * loss + self.log_vars[i] * 0.5
            weights.append(precision.item())
        return total_loss, weights


class CombinedLossV3(nn.Module):
    """V1.3组合损失 (Focal + Dice + Boundary + Contrastive + DeepSupervision)"""
    
    def __init__(self, adaptive: bool = True):
        super().__init__()
        self.adaptive = adaptive
        if adaptive:
            # 7个损失: focal, dice, boundary, contrastive, ds1, ds2, ds3
            self.adaptive_weights = AdaptiveLossWeights(num_losses=7)
    
    def forward(self, outputs: Dict[str, torch.Tensor], target: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        mask = outputs['mask']
        boundary = outputs['boundary']
        proj = outputs['proj']
        ds1, ds2, ds3 = outputs['ds1'], outputs['ds2'], outputs['ds3']
        
        # 主损失
        f_loss = focal_loss(mask, target)
        d_loss = dice_loss(mask, target)
        b_loss = boundary_loss(boundary, target)
        c_loss = contrastive_loss(proj, target)
        
        # 深度监督损失
        target_56 = F.interpolate(target, size=(56, 56), mode='bilinear', align_corners=False)
        target_112 = F.interpolate(target, size=(112, 112), mode='bilinear', align_corners=False)
        target_224 = F.interpolate(target, size=(224, 224), mode='bilinear', align_corners=False)
        
        ds1_loss = focal_loss(ds1, target_56) + dice_loss(ds1, target_56)
        ds2_loss = focal_loss(ds2, target_112) + dice_loss(ds2, target_112)
        ds3_loss = focal_loss(ds3, target_224) + dice_loss(ds3, target_224)
        
        if self.adaptive:
            losses = [f_loss, d_loss, b_loss, c_loss, ds1_loss, ds2_loss, ds3_loss]
            total_loss, weights = self.adaptive_weights(losses)
            
            loss_dict = {
                'focal': f_loss.item(), 'dice': d_loss.item(),
                'boundary': b_loss.item(), 'contrastive': c_loss.item(),
                'ds1': ds1_loss.item(), 'ds2': ds2_loss.item(), 'ds3': ds3_loss.item(),
                'total': total_loss.item(),
                'w_focal': weights[0], 'w_dice': weights[1], 'w_boundary': weights[2],
                'w_contrastive': weights[3], 'w_ds1': weights[4], 'w_ds2': weights[5], 'w_ds3': weights[6]
            }
        else:
            total_loss = 0.3*f_loss + 0.3*d_loss + 0.15*b_loss + 0.05*c_loss + 0.1*ds1_loss + 0.05*ds2_loss + 0.05*ds3_loss
            loss_dict = {
                'focal': f_loss.item(), 'dice': d_loss.item(),
                'boundary': b_loss.item(), 'contrastive': c_loss.item(),
                'ds1': ds1_loss.item(), 'ds2': ds2_loss.item(), 'ds3': ds3_loss.item(),
                'total': total_loss.item()
            }
        
        return total_loss, loss_dict


# 兼容接口
CombinedLoss = CombinedLossV3


if __name__ == '__main__':
    model = DINOv3ForgeryDetectorV3(img_size=448, freeze_backbone=True)
    x = torch.randn(2, 3, 448, 448)
    
    with torch.no_grad():
        outputs = model(x)
    
    print(f"输入: {x.shape}")
    print(f"掩码: {outputs['mask'].shape}")
    print(f"边界: {outputs['boundary'].shape}")
    print(f"对比特征: {outputs['proj'].shape}")
    print(f"DS1: {outputs['ds1'].shape}, DS2: {outputs['ds2'].shape}, DS3: {outputs['ds3'].shape}")
    
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数: {total:,}, 可训练: {trainable:,}")
