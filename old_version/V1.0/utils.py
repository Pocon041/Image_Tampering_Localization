"""
工具模块 - 数据加载、预处理、配置管理、评估指标
"""

import os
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
        """
        Args:
            root_dir: 数据集根目录 (casia1 或 casia2)
            split: 'train' 或 'test'
            transform: 数据变换
        """
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.image_mask_pairs = []
        
        self._load_dataset()
    
    def _load_dataset(self):
        """加载数据集，匹配图像和掩码"""
        tp_dir = os.path.join(self.root_dir, 'Tp')
        gt_dir = os.path.join(self.root_dir, 'Gt')
        
        if not os.path.exists(tp_dir):
            logger.warning(f"Tp目录不存在: {tp_dir}")
            return
        
        if not os.path.exists(gt_dir):
            logger.warning(f"Gt目录不存在: {gt_dir}")
            return
        
        # 获取所有篡改图像
        tp_files = [f for f in os.listdir(tp_dir) if f.lower().endswith(('.jpg', '.png', '.tif', '.bmp'))]
        
        for tp_file in tp_files:
            tp_path = os.path.join(tp_dir, tp_file)
            
            # 尝试匹配对应的掩码文件
            gt_file = self._find_matching_mask(tp_file, gt_dir)
            
            if gt_file:
                gt_path = os.path.join(gt_dir, gt_file)
                self.image_mask_pairs.append((tp_path, gt_path))
            else:
                logger.warning(f"未找到掩码文件: {tp_file}")
        
        logger.info(f"加载了 {len(self.image_mask_pairs)} 对图像-掩码")
    
    def _find_matching_mask(self, tp_file: str, gt_dir: str) -> Optional[str]:
        """查找匹配的掩码文件"""
        # 获取文件名（不含扩展名）
        base_name = os.path.splitext(tp_file)[0]
        
        # 尝试不同的掩码命名模式
        possible_patterns = [
            f"{base_name}_gt.png",
            f"{base_name}_gt.jpg",
            f"{base_name}.png",
            f"{base_name}.jpg",
        ]
        
        for pattern in possible_patterns:
            if os.path.exists(os.path.join(gt_dir, pattern)):
                return pattern
        
        # 尝试模糊匹配
        gt_files = os.listdir(gt_dir)
        for gt_file in gt_files:
            # CASIA数据集的命名规则：Sp_D_xxx_xxx_xxxx_gt.png
            if base_name in gt_file or gt_file.startswith(base_name[:20]):
                return gt_file
        
        return None
    
    def __len__(self) -> int:
        return len(self.image_mask_pairs)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, mask_path = self.image_mask_pairs[idx]
        
        # 加载图像
        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')
        
        # 应用变换
        if self.transform:
            image, mask = self.transform(image, mask)
        
        return image, mask


# ==================== 数据变换 ====================

class PairTransform:
    """图像-掩码对的同步变换"""
    
    def __init__(self, img_size: int = 448, split: str = 'train'):
        self.img_size = img_size
        self.split = split
    
    def __call__(self, image: Image.Image, mask: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        # 调整大小
        image = TF.resize(image, (self.img_size, self.img_size))
        mask = TF.resize(mask, (self.img_size, self.img_size), interpolation=T.InterpolationMode.NEAREST)
        
        # 数据增强（仅训练时）
        if self.split == 'train':
            # 随机水平翻转
            if torch.rand(1) > 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)
            
            # 随机垂直翻转
            if torch.rand(1) > 0.5:
                image = TF.vflip(image)
                mask = TF.vflip(mask)
            
            # 随机旋转
            if torch.rand(1) > 0.5:
                angle = torch.randint(-30, 30, (1,)).item()
                image = TF.rotate(image, angle)
                mask = TF.rotate(mask, angle)
        
        # 转换为张量
        image = TF.to_tensor(image)  # [0, 1]
        mask = TF.to_tensor(mask)    # [0, 1]
        
        # 二值化掩码
        mask = (mask > 0.5).float()
        
        return image, mask


def create_dataloaders(
    train_dir: str,
    test_dir: str,
    batch_size: int = 8,
    img_size: int = 448,
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader]:
    """创建训练和测试数据加载器"""
    
    train_transform = PairTransform(img_size=img_size, split='train')
    test_transform = PairTransform(img_size=img_size, split='test')
    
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
    """
    计算F1分数、精确率、召回率
    
    Args:
        pred: 预测概率图 (N, H, W) 或 (H, W)
        target: 真值掩码 (N, H, W) 或 (H, W)
        threshold: 二值化阈值
    
    Returns:
        (f1, precision, recall)
    """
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
    """
    计算AUC分数
    
    Args:
        pred: 预测概率图
        target: 真值掩码
    
    Returns:
        AUC分数
    """
    pred_flat = pred.flatten()
    target_flat = target.flatten()
    
    # 确保有正负样本
    if len(np.unique(target_flat)) < 2:
        return 0.5
    
    return float(roc_auc_score(target_flat, pred_flat))


def find_optimal_threshold(pred: np.ndarray, target: np.ndarray) -> float:
    """
    找到最优阈值（最大化F1分数）
    
    Args:
        pred: 预测概率图
        target: 真值掩码
    
    Returns:
        最优阈值
    """
    pred_flat = pred.flatten()
    target_flat = target.flatten()
    
    precision, recall, thresholds = precision_recall_curve(target_flat, pred_flat)
    
    # 计算F1分数
    f1_scores = 2 * precision * recall / (precision + recall + 1e-8)
    
    # 找到最大F1对应的阈值
    best_idx = np.argmax(f1_scores)
    
    if best_idx < len(thresholds):
        return float(thresholds[best_idx])
    return 0.5
