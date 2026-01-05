"""
工具模块 - 优化版
包含数据加载、配置管理、评估指标
"""

import os
import io
import json
import yaml
import logging
import numpy as np
from PIL import Image
from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from sklearn.metrics import roc_auc_score, precision_recall_curve

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ==================== 配置管理 ====================

def load_config(config_path: str) -> dict:
    """从 YAML 文件加载配置"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def save_config(config: dict, path: str):
    """保存配置到 YAML"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, indent=2, allow_unicode=True)


def save_results(results: dict, path: str):
    """保存评估结果到 JSON"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)


def load_results(path: str) -> dict:
    """从 JSON 加载评估结果"""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


# ==================== 数据集类 ====================

class CASIADataset(Dataset):
    """CASIA 数据集加载器"""
    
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


# ==================== 数据增强 ====================

class DoubleJPEGCompression:
    """
    双重 JPEG 压缩模拟
    
    策略：
    - 50% 概率：单次压缩
    - 30% 概率：双重压缩（Q1 > Q2）
    - 20% 概率：双重压缩（Q1 < Q2）
    """
    def __init__(self, p: float = 0.5):
        self.p = p
    
    def __call__(self, image: Image.Image) -> Image.Image:
        if torch.rand(1) > self.p:
            return image
        
        strategy = torch.rand(1).item()
        
        if strategy < 0.5:
            # 单次压缩
            q = torch.randint(50, 95, (1,)).item()
            buffer = io.BytesIO()
            image.save(buffer, format='JPEG', quality=q, subsampling=0)
            buffer.seek(0)
            image = Image.open(buffer).convert('RGB')
            buffer.close()
        
        elif strategy < 0.8:
            # 双重压缩（Q1 > Q2）
            q1 = torch.randint(70, 95, (1,)).item()
            q2 = torch.randint(50, q1, (1,)).item()
            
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
        
        else:
            # 双重压缩（Q1 < Q2）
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
    """图像-掩码对的同步变换"""
    
    def __init__(self, img_size: int = 448, split: str = 'train'):
        self.img_size = img_size
        self.split = split
        self.blur_aug = T.RandomApply([T.GaussianBlur(kernel_size=3)], p=0.3)
        self.jpeg_aug = DoubleJPEGCompression(p=0.2)  # 降到0.2，避免与BayarConv冲突
        # ImageNet 归一化（DINOv3 预训练标准）
        self.normalize = T.Normalize(mean=[0.485, 0.456, 0.406], 
                                     std=[0.229, 0.224, 0.225])
    
    def __call__(self, image: Image.Image, mask: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        image = TF.resize(image, (self.img_size, self.img_size))
        mask = TF.resize(mask, (self.img_size, self.img_size), interpolation=T.InterpolationMode.NEAREST)
        
        if self.split == 'train':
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
            
            # 图像域增强
            image = self.blur_aug(image)
            image = self.jpeg_aug(image)
        
        image = TF.to_tensor(image)
        image = self.normalize(image)  # 应用 ImageNet 归一化
        
        mask = TF.to_tensor(mask)
        mask = (mask > 0.5).float()
        
        return image, mask


def create_dataloaders(
    train_dir: str,
    test_dir: str,
    batch_size: int = 8,
    img_size: int = 448,
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader]:
    """创建数据加载器"""
    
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
    """计算 F1 分数"""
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
    """计算 AUC 分数"""
    pred_flat = pred.flatten()
    target_flat = target.flatten()
    
    if len(np.unique(target_flat)) < 2:
        return 0.5
    
    try:
        return float(roc_auc_score(target_flat, pred_flat))
    except:
        return 0.5


def find_optimal_threshold(pred: np.ndarray, target: np.ndarray) -> float:
    """基于 F1 分数找最优阈值"""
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
    """网格搜索找最优阈值"""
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


class AdaptiveThresholdFinder:
    """自适应阈值查找器"""
    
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
        """在验证集上找最优阈值"""
        if self.strategy == 'global':
            all_preds = np.concatenate([p.flatten() for p in preds])
            all_targets = np.concatenate([t.flatten() for t in targets])
            self.global_threshold = find_optimal_threshold(all_preds, all_targets)
            
            f1, _, _ = compute_f1_score(all_preds, all_targets, self.global_threshold)
            return float(f1)
        
        elif self.strategy == 'grid':
            all_preds = np.concatenate([p.flatten() for p in preds])
            all_targets = np.concatenate([t.flatten() for t in targets])
            self.global_threshold, best_f1 = find_optimal_threshold_grid_search(
                all_preds, all_targets
            )
            return best_f1
        
        else:
            raise ValueError(f"未知策略: {self.strategy}")
    
    def predict(
        self,
        pred: np.ndarray,
        threshold: Optional[float] = None
    ) -> np.ndarray:
        """使用阈值进行预测"""
        if threshold is None:
            threshold = self.global_threshold
        
        return (pred > threshold).astype(np.uint8)
    
    def get_threshold(self) -> float:
        """获取当前全局阈值"""
        return self.global_threshold
