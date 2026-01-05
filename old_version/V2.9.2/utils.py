"""
工具模块 V1.2.2 - 数据加载、预处理、配置管理、评估指标 + 自适应阈值
"""

import os
import io
import json
import logging
import numpy as np
from PIL import Image
from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass, asdict

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from sklearn.metrics import roc_auc_score, precision_recall_curve

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ==================== 配置类 ====================

@dataclass
class ModelConfig:
    """模型配置"""
    backbone_name: str = 'timm/vit_base_patch16_dinov3.lvd1689m'
    img_size: int = 448
    freeze_backbone: bool = True


@dataclass
class TrainingConfig:
    """训练配置"""
    batch_size: int = 8
    learning_rate: float = 1e-4
    num_epochs: int = 50
    early_stopping_patience: int = 10
    bce_weight: float = 0.5
    dice_weight: float = 0.5


def save_config(config: dict, path: str):
    """保存配置到JSON"""
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=4, ensure_ascii=False)


def load_config(path: str) -> dict:
    """从JSON加载配置"""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_results(results: dict, path: str):
    """保存评估结果到JSON"""
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)


def load_results(path: str) -> dict:
    """从JSON加载评估结果"""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


# ==================== 数据集类 ====================

class CASIADataset(Dataset):
    """CASIA数据集加载器"""
    
    def __init__(self, root_dir: str, split: str = 'train', transform=None):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.image_mask_pairs = []
        
        self._load_dataset()
    
    def _load_dataset(self):
        tp_dir = os.path.join(self.root_dir, 'Tp')
        gt_dir = os.path.join(self.root_dir, 'Gt')
        
        if not os.path.exists(tp_dir):
            logger.warning(f"Tp目录不存在: {tp_dir}")
            return
        
        if not os.path.exists(gt_dir):
            logger.warning(f"Gt目录不存在: {gt_dir}")
            return
        
        tp_files = [f for f in os.listdir(tp_dir) if f.lower().endswith(('.jpg', '.png', '.tif', '.bmp'))]
        
        for tp_file in tp_files:
            tp_path = os.path.join(tp_dir, tp_file)
            gt_file = self._find_matching_mask(tp_file, gt_dir)
            
            if gt_file:
                gt_path = os.path.join(gt_dir, gt_file)
                self.image_mask_pairs.append((tp_path, gt_path))
            else:
                logger.warning(f"未找到掩码文件: {tp_file}")
        
        logger.info(f"加载了 {len(self.image_mask_pairs)} 对图像-掩码")
    
    def _find_matching_mask(self, tp_file: str, gt_dir: str) -> Optional[str]:
        base_name = os.path.splitext(tp_file)[0]
        
        possible_patterns = [
            f"{base_name}_gt.png",
            f"{base_name}_gt.jpg",
            f"{base_name}.png",
            f"{base_name}.jpg",
        ]
        
        for pattern in possible_patterns:
            if os.path.exists(os.path.join(gt_dir, pattern)):
                return pattern
        
        gt_files = os.listdir(gt_dir)
        for gt_file in gt_files:
            if base_name in gt_file or gt_file.startswith(base_name[:20]):
                return gt_file
        
        return None
    
    def __len__(self) -> int:
        return len(self.image_mask_pairs)
    
    def __getitem__(self, idx: int) -> Dict:
        img_path, mask_path = self.image_mask_pairs[idx]
        
        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')
        
        if self.transform:
            image, mask = self.transform(image, mask)
        
        return {
            'image': image,
            'mask': mask,
            'path': img_path
        }


# ==================== 数据变换 ====================

class RandomJPEGCompression:
    """随机 JPEG 压缩模拟，构造不同质量因子的压缩伪影"""
    
    def __init__(self, quality_range: Tuple[int, int] = (30, 95), p: float = 0.5):
        self.quality_min, self.quality_max = quality_range
        self.p = p
    
    def __call__(self, image: Image.Image) -> Image.Image:
        if torch.rand(1) > self.p:
            return image
        
        quality = torch.randint(self.quality_min, self.quality_max + 1, (1,)).item()
        buffer = io.BytesIO()
        image.save(buffer, format='JPEG', quality=quality, subsampling=0)
        buffer.seek(0)
        compressed = Image.open(buffer).convert('RGB')
        buffer.close()
        return compressed


class DoubleJPEGCompression:
    """
    V2.9 双重 JPEG 压缩模拟 - SOTA 数据增强 🔥
    
    核心思想：
    - CASIA-v1 的伪造图通常经历两次压缩：
      1. 背景图保存为 JPEG（第一次压缩，质量 Q1）
      2. 嵌入前景物体后再保存（第二次压缩，质量 Q2）
    - 双重压缩留下特殊的 DCT 量化痕迹，是检测的关键证据
    
    策略：
    - 50% 概率：单次压缩（基准）
    - 30% 概率：双重压缩（Q1 > Q2，模拟质量下降）
    - 20% 概率：双重压缩（Q1 < Q2，模拟重新编辑）
    
    参考：TruFor, CAT-Net v2 的数据增强策略
    """
    def __init__(self, p: float = 0.5):
        self.p = p
    
    def __call__(self, image: Image.Image) -> Image.Image:
        if torch.rand(1) > self.p:
            return image
        
        strategy = torch.rand(1).item()
        
        if strategy < 0.5:
            # 单次压缩（基准）
            q = torch.randint(50, 95, (1,)).item()
            buffer = io.BytesIO()
            image.save(buffer, format='JPEG', quality=q, subsampling=0)
            buffer.seek(0)
            image = Image.open(buffer).convert('RGB')
            buffer.close()
        
        elif strategy < 0.8:
            # 双重压缩（Q1 > Q2，质量下降）
            q1 = torch.randint(70, 95, (1,)).item()
            q2 = torch.randint(50, q1, (1,)).item()
            
            # 第一次压缩
            buffer1 = io.BytesIO()
            image.save(buffer1, format='JPEG', quality=q1, subsampling=0)
            buffer1.seek(0)
            image = Image.open(buffer1).convert('RGB')
            buffer1.close()
            
            # 第二次压缩
            buffer2 = io.BytesIO()
            image.save(buffer2, format='JPEG', quality=q2, subsampling=0)
            buffer2.seek(0)
            image = Image.open(buffer2).convert('RGB')
            buffer2.close()
        
        else:
            # 双重压缩（Q1 < Q2，重新编辑）
            q1 = torch.randint(50, 70, (1,)).item()
            q2 = torch.randint(q1, 95, (1,)).item()
            
            buffer1 = io.BytesIO()
            image.save(buffer1, format='JPEG', quality=q1, subsampling=0)
            buffer1.seek(0)
            image = Image.open(buffer1).convert('RGB')
            buffer1.close()
            
            buffer2 = io.BytesIO()
            image.save(buffer2, format='JPEG', quality=q2, subsampling=0)
            buffer2.seek(0)
            image = Image.open(buffer2).convert('RGB')
            buffer2.close()
        
        return image


class PairTransform:
    """
    V2.9.1 图像-掩码对的同步变换 - 增强数据增强
    
    改进：
    - V2.8: 添加 GaussianBlur + 单次 JPEG 压缩
    - V2.9: 添加 Double JPEG 压缩，模拟 CASIA-v1 的真实场景
    - V2.9.1: 支持 padding 模式（验证/测试时保留小图原始像素）
    """
    
    def __init__(self, img_size: int = 448, split: str = 'train', use_padding: bool = False):
        self.img_size = img_size
        self.split = split
        self.use_padding = use_padding  # V2.9.1: 是否使用 padding（测试时推荐）
        self.blur_aug = T.RandomApply([T.GaussianBlur(kernel_size=3)], p=0.3)
        self.jpeg_aug = DoubleJPEGCompression(p=0.6)  # V2.9: 使用双重压缩
    
    def __call__(self, image: Image.Image, mask: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        # 训练时的数据增强（先在 PIL Image 上操作）
        if self.split == 'train':
            # 几何变换
            if torch.rand(1) > 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)
            
            if torch.rand(1) > 0.5:
                image = TF.vflip(image)
                mask = TF.vflip(mask)
            
            if torch.rand(1) > 0.5:
                angle = torch.randint(-30, 30, (1,)).item()
                image = TF.rotate(image, angle)
                mask = TF.rotate(mask, angle)
            
            # 图像域增强：模拟模糊与压缩伪影（只作用于图像）
            image = self.blur_aug(image)
            image = self.jpeg_aug(image)
        
        # V2.9.1 核心改进：训练用 resize，测试用 padding
        W, H = image.size  # PIL Image 的 size 是 (width, height)
        
        if self.use_padding and (H < self.img_size or W < self.img_size):
            # 测试时：小图使用 padding（保留原始像素，避免重采样伪影）
            # 先 resize 到 img_size，再转 tensor
            # 这样避免直接在 tensor 上 padding 导致的不连续问题
            
            # 计算需要 padding 的尺寸
            pad_h = max(0, self.img_size - H)
            pad_w = max(0, self.img_size - W)
            
            # 均匀 padding
            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top
            pad_left = pad_w // 2
            pad_right = pad_w - pad_left
            
            # 使用 PIL Image 的 padding（更稳定）
            from PIL import ImageOps
            # ImageOps.expand 需要 (left, top, right, bottom)
            image = ImageOps.expand(image, border=(pad_left, pad_top, pad_right, pad_bottom), fill=0)
            mask = ImageOps.expand(mask, border=(pad_left, pad_top, pad_right, pad_bottom), fill=0)
            
            # 如果 padding 后还不够（边缘情况），再 resize
            if image.size[0] != self.img_size or image.size[1] != self.img_size:
                image = TF.resize(image, (self.img_size, self.img_size))
                mask = TF.resize(mask, (self.img_size, self.img_size), interpolation=T.InterpolationMode.NEAREST)
        else:
            # 训练时或大图：统一使用 resize
            image = TF.resize(image, (self.img_size, self.img_size))
            mask = TF.resize(mask, (self.img_size, self.img_size), interpolation=T.InterpolationMode.NEAREST)
        
        # 转为 tensor（PIL Image 转换后天然连续）
        image = TF.to_tensor(image)
        mask = TF.to_tensor(mask)
        mask = (mask > 0.5).float()
        
        return image, mask


def create_dataloaders(
    train_dir: str,
    test_dir: str,
    batch_size: int = 8,
    img_size: int = 448,
    num_workers: int = 4,
    use_padding_for_test: bool = True  # V2.9.1: 测试时使用 padding
) -> Tuple[DataLoader, DataLoader]:
    
    # V2.9.1: 训练用 resize（稳定性），测试用 padding（保留原始像素）
    train_transform = PairTransform(img_size=img_size, split='train', use_padding=False)
    test_transform = PairTransform(img_size=img_size, split='test', use_padding=use_padding_for_test)
    
    train_dataset = CASIADataset(train_dir, split='train', transform=train_transform)
    test_dataset = CASIADataset(test_dir, split='test', transform=test_transform)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, test_loader


# ==================== 评估指标 ====================

def compute_f1_score(
    pred: np.ndarray,
    target: np.ndarray,
    threshold: float = 0.5
) -> Tuple[float, float, float]:
    pred_binary = (pred > threshold).astype(np.float32).flatten()
    target_binary = target.astype(np.float32).flatten()
    
    tp = np.sum(pred_binary * target_binary)
    fp = np.sum(pred_binary * (1 - target_binary))
    fn = np.sum((1 - pred_binary) * target_binary)
    
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    
    return float(f1), float(precision), float(recall)


def compute_auc_score(pred: np.ndarray, target: np.ndarray) -> float:
    pred_flat = pred.flatten()
    target_flat = target.flatten()
    
    if len(np.unique(target_flat)) < 2:
        return 0.5
    
    return float(roc_auc_score(target_flat, pred_flat))


def find_optimal_threshold(pred: np.ndarray, target: np.ndarray) -> float:
    """
    基于F1分数找最优阈值（全局）
    
    Args:
        pred: 预测概率 (H, W) 或 (N, H, W)
        target: 真值掩码 (H, W) 或 (N, H, W)
    
    Returns:
        optimal_threshold: 最优阈值
    """
    pred_flat = pred.flatten()
    target_flat = target.flatten()
    
    precision, recall, thresholds = precision_recall_curve(target_flat, pred_flat)
    f1_scores = 2 * precision * recall / (precision + recall + 1e-8)
    best_idx = np.argmax(f1_scores)
    
    if best_idx < len(thresholds):
        return float(thresholds[best_idx])
    return 0.5


def find_optimal_threshold_grid_search(
    pred: np.ndarray, 
    target: np.ndarray,
    search_range: Tuple[float, float] = (0.3, 0.7),
    num_steps: int = 41
) -> Tuple[float, float]:
    """
    网格搜索找最优阈值
    
    Args:
        pred: 预测概率 (H, W) 或 (N, H, W)
        target: 真值掩码 (H, W) 或 (N, H, W)
        search_range: 搜索范围 (min, max)
        num_steps: 搜索步数
    
    Returns:
        optimal_threshold: 最优阈值
        best_f1: 对应的F1分数
    """
    pred_flat = pred.flatten()
    target_flat = target.flatten()
    
    thresholds = np.linspace(search_range[0], search_range[1], num_steps)
    best_f1 = 0.0
    best_threshold = 0.5
    
    for thresh in thresholds:
        f1, _, _ = compute_f1_score(pred, target, threshold=thresh)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = thresh
    
    return float(best_threshold), float(best_f1)


def find_optimal_threshold_per_image(
    preds: List[np.ndarray],
    targets: List[np.ndarray],
    search_range: Tuple[float, float] = (0.3, 0.7),
    num_steps: int = 21
) -> Tuple[List[float], float]:
    """
    为每张图像找最优阈值（自适应阈值）
    
    Args:
        preds: 预测概率列表，每个元素为 (H, W)
        targets: 真值掩码列表，每个元素为 (H, W)
        search_range: 搜索范围
        num_steps: 搜索步数
    
    Returns:
        optimal_thresholds: 每张图像的最优阈值列表
        mean_f1: 平均F1分数
    """
    optimal_thresholds = []
    f1_scores = []
    
    for pred, target in zip(preds, targets):
        thresh, f1 = find_optimal_threshold_grid_search(
            pred, target, search_range, num_steps
        )
        optimal_thresholds.append(thresh)
        f1_scores.append(f1)
    
    mean_f1 = float(np.mean(f1_scores))
    
    return optimal_thresholds, mean_f1


class AdaptiveThresholdFinder:
    """
    自适应阈值查找器
    支持全局阈值和局部阈值策略
    """
    
    def __init__(self, strategy: str = 'global'):
        """
        Args:
            strategy: 阈值策略
                - 'global': 全局最优阈值
                - 'grid': 网格搜索全局阈值
                - 'per_image': 每张图像自适应阈值
        """
        self.strategy = strategy
        self.global_threshold = 0.5
    
    def fit(
        self,
        preds: List[np.ndarray],
        targets: List[np.ndarray]
    ) -> float:
        """
        在验证集上找最优阈值
        
        Args:
            preds: 预测概率列表
            targets: 真值掩码列表
        
        Returns:
            best_f1: 最佳F1分数
        """
        if self.strategy == 'global':
            # 全局阈值（基于PR曲线）
            all_preds = np.concatenate([p.flatten() for p in preds])
            all_targets = np.concatenate([t.flatten() for t in targets])
            self.global_threshold = find_optimal_threshold(all_preds, all_targets)
            
            # 计算F1
            f1, _, _ = compute_f1_score(all_preds, all_targets, self.global_threshold)
            return float(f1)
        
        elif self.strategy == 'grid':
            # 网格搜索全局阈值
            all_preds = np.concatenate([p.flatten() for p in preds])
            all_targets = np.concatenate([t.flatten() for t in targets])
            self.global_threshold, best_f1 = find_optimal_threshold_grid_search(
                all_preds, all_targets
            )
            return best_f1
        
        elif self.strategy == 'per_image':
            # 每张图像自适应（返回平均F1）
            _, mean_f1 = find_optimal_threshold_per_image(preds, targets)
            logger.info(f"每图像自适应阈值策略，平均F1: {mean_f1:.4f}")
            return mean_f1
        
        else:
            raise ValueError(f"未知策略: {self.strategy}")
    
    def predict(
        self,
        pred: np.ndarray,
        threshold: Optional[float] = None
    ) -> np.ndarray:
        """
        使用阈值进行预测
        
        Args:
            pred: 预测概率 (H, W)
            threshold: 指定阈值（如果为None，使用全局阈值）
        
        Returns:
            binary_mask: 二值掩码 (H, W)
        """
        if threshold is None:
            threshold = self.global_threshold
        
        return (pred > threshold).astype(np.uint8)
    
    def get_threshold(self) -> float:
        """获取当前全局阈值"""
        return self.global_threshold
