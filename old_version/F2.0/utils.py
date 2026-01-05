"""
F2.0 工具模块
- 数据加载与预处理
- 域随机化增强（更强的跨库泛化）
- 评估指标
- EMA
"""

import os
import io
import json
import random
import logging
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
from typing import Tuple, List, Dict, Optional, Callable
from dataclasses import dataclass, asdict

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from sklearn.metrics import roc_auc_score, precision_recall_curve

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ==================== 配置 ====================

@dataclass
class ModelConfig:
    """模型配置"""
    backbone_name: str = 'vit_base_patch14_dinov2.lvd142m'
    img_size: int = 518  # DINOv2推荐尺寸
    freeze_backbone: bool = True
    feature_channels: int = 256


@dataclass
class TrainingConfig:
    """训练配置"""
    batch_size: int = 4  # DINOv2较大，batch小一些
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    num_epochs: int = 100
    warmup_epochs: int = 5
    early_stopping_patience: int = 15
    
    # 损失权重
    bce_weight: float = 0.3
    dice_weight: float = 0.3
    focal_weight: float = 0.2
    boundary_weight: float = 0.1
    ds_weight: float = 0.1
    
    # EMA
    ema_decay: float = 0.9999
    
    # 增强
    aug_strength: str = 'strong'


def save_config(config: dict, path: str):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=4, ensure_ascii=False)


def load_config(path: str) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


# ==================== 增强版域随机化 ====================

class AdvancedDomainRandomization:
    """
    增强版域随机化
    针对跨库泛化优化
    """
    
    def __init__(self, strength: str = 'strong'):
        self.strength = strength
        
        if strength == 'weak':
            self.jpeg_range = (70, 100)
            self.noise_std_range = (0.0, 0.01)
            self.blur_prob = 0.1
            self.color_jitter = 0.1
        elif strength == 'medium':
            self.jpeg_range = (50, 100)
            self.noise_std_range = (0.0, 0.02)
            self.blur_prob = 0.2
            self.color_jitter = 0.2
        else:  # strong
            self.jpeg_range = (30, 100)
            self.noise_std_range = (0.0, 0.03)
            self.blur_prob = 0.3
            self.color_jitter = 0.3
    
    def jpeg_compression(self, image: Image.Image) -> Image.Image:
        """随机JPEG压缩 - 最重要的增强"""
        quality = random.randint(*self.jpeg_range)
        buffer = io.BytesIO()
        image.save(buffer, format='JPEG', quality=quality)
        buffer.seek(0)
        return Image.open(buffer).convert('RGB')
    
    def double_jpeg(self, image: Image.Image) -> Image.Image:
        """双重JPEG压缩 - 模拟二次保存"""
        if random.random() < 0.3:
            q1 = random.randint(60, 95)
            q2 = random.randint(60, 95)
            
            buffer = io.BytesIO()
            image.save(buffer, format='JPEG', quality=q1)
            buffer.seek(0)
            image = Image.open(buffer).convert('RGB')
            
            buffer = io.BytesIO()
            image.save(buffer, format='JPEG', quality=q2)
            buffer.seek(0)
            image = Image.open(buffer).convert('RGB')
        
        return image
    
    def random_resize(self, image: Image.Image, mask: Image.Image,
                      target_size: int) -> Tuple[Image.Image, Image.Image]:
        """随机缩放与重采样"""
        interp_methods = [Image.BILINEAR, Image.BICUBIC, Image.LANCZOS]
        interp = random.choice(interp_methods)
        
        # 随机先缩小再放大（模拟低质量来源）
        if random.random() < 0.3:
            scale = random.uniform(0.5, 0.8)
            small_size = int(target_size * scale)
            image = image.resize((small_size, small_size), interp)
            image = image.resize((target_size, target_size), interp)
            mask = mask.resize((small_size, small_size), Image.NEAREST)
            mask = mask.resize((target_size, target_size), Image.NEAREST)
        else:
            image = image.resize((target_size, target_size), interp)
            mask = mask.resize((target_size, target_size), Image.NEAREST)
        
        return image, mask
    
    def add_noise(self, image: torch.Tensor) -> torch.Tensor:
        """添加噪声"""
        if random.random() < 0.5:
            std = random.uniform(*self.noise_std_range)
            noise = torch.randn_like(image) * std
            image = (image + noise).clamp(0, 1)
        return image
    
    def random_blur(self, image: Image.Image) -> Image.Image:
        """随机模糊"""
        if random.random() < self.blur_prob:
            blur_type = random.choice(['gaussian', 'box', 'motion'])
            if blur_type == 'gaussian':
                radius = random.uniform(0.5, 2.0)
                image = image.filter(ImageFilter.GaussianBlur(radius))
            elif blur_type == 'box':
                radius = random.randint(1, 2)
                image = image.filter(ImageFilter.BoxBlur(radius))
            else:  # motion-like
                image = image.filter(ImageFilter.GaussianBlur(random.uniform(0.5, 1.5)))
        return image
    
    def random_sharpen(self, image: Image.Image) -> Image.Image:
        """随机锐化"""
        if random.random() < 0.2:
            image = image.filter(ImageFilter.SHARPEN)
        return image
    
    def color_augment(self, image: Image.Image) -> Image.Image:
        """颜色增强"""
        # 亮度
        if random.random() < 0.5:
            factor = random.uniform(1 - self.color_jitter, 1 + self.color_jitter)
            image = ImageEnhance.Brightness(image).enhance(factor)
        
        # 对比度
        if random.random() < 0.5:
            factor = random.uniform(1 - self.color_jitter, 1 + self.color_jitter)
            image = ImageEnhance.Contrast(image).enhance(factor)
        
        # 饱和度
        if random.random() < 0.5:
            factor = random.uniform(1 - self.color_jitter, 1 + self.color_jitter)
            image = ImageEnhance.Color(image).enhance(factor)
        
        return image
    
    def random_gamma(self, image: torch.Tensor) -> torch.Tensor:
        """随机Gamma校正"""
        if random.random() < 0.3:
            gamma = random.uniform(0.8, 1.2)
            image = image.pow(gamma)
        return image
    
    def random_grayscale(self, image: Image.Image) -> Image.Image:
        """随机灰度化（减少语义依赖）"""
        if random.random() < 0.1:
            gray = image.convert('L')
            image = Image.merge('RGB', (gray, gray, gray))
        return image
    
    def random_flip_rotate(self, image: Image.Image, mask: Image.Image
                           ) -> Tuple[Image.Image, Image.Image]:
        """随机翻转和旋转"""
        # 水平翻转
        if random.random() < 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)
        
        # 垂直翻转
        if random.random() < 0.5:
            image = TF.vflip(image)
            mask = TF.vflip(mask)
        
        # 90度旋转
        if random.random() < 0.3:
            angle = random.choice([90, 180, 270])
            image = TF.rotate(image, angle)
            mask = TF.rotate(mask, angle)
        
        return image, mask
    
    def __call__(self, image: Image.Image, mask: Image.Image,
                 target_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """应用完整增强流水线"""
        
        # 1. 缩放
        image, mask = self.random_resize(image, mask, target_size)
        
        # 2. JPEG压缩（关键）
        if random.random() < 0.8:
            image = self.jpeg_compression(image)
        
        # 3. 双重JPEG（模拟多次保存）
        image = self.double_jpeg(image)
        
        # 4. 颜色增强
        image = self.color_augment(image)
        
        # 5. 模糊/锐化
        image = self.random_blur(image)
        image = self.random_sharpen(image)
        
        # 6. 灰度化（小概率）
        image = self.random_grayscale(image)
        
        # 7. 翻转旋转
        image, mask = self.random_flip_rotate(image, mask)
        
        # 转Tensor
        image_tensor = TF.to_tensor(image)
        mask_tensor = TF.to_tensor(mask)
        
        # 8. 噪声
        image_tensor = self.add_noise(image_tensor)
        
        # 9. Gamma
        image_tensor = self.random_gamma(image_tensor)
        
        # 二值化mask
        mask_tensor = (mask_tensor > 0.5).float()
        
        return image_tensor, mask_tensor


class TestTransform:
    """测试变换"""
    
    def __init__(self, img_size: int = 448):
        self.img_size = img_size
    
    def __call__(self, image: Image.Image, mask: Image.Image
                 ) -> Tuple[torch.Tensor, torch.Tensor]:
        image = image.resize((self.img_size, self.img_size), Image.BILINEAR)
        mask = mask.resize((self.img_size, self.img_size), Image.NEAREST)
        
        image_tensor = TF.to_tensor(image)
        mask_tensor = TF.to_tensor(mask)
        mask_tensor = (mask_tensor > 0.5).float()
        
        return image_tensor, mask_tensor


# ==================== 数据集 ====================

class CASIADataset(Dataset):
    """CASIA数据集"""
    
    def __init__(self, root_dir: str, split: str = 'train',
                 transform: Optional[Callable] = None, img_size: int = 518):
        self.root_dir = root_dir
        self.split = split
        self.img_size = img_size
        
        if transform is None:
            if split == 'train':
                self.transform = AdvancedDomainRandomization(strength='strong')
            else:
                self.transform = TestTransform(img_size=img_size)
        else:
            self.transform = transform
        
        self.samples = []
        self._load_dataset()
    
    def _load_dataset(self):
        """加载数据集"""
        # 篡改图像
        tp_dir = os.path.join(self.root_dir, 'Tp')
        gt_dir = os.path.join(self.root_dir, 'Gt')
        
        if os.path.exists(tp_dir) and os.path.exists(gt_dir):
            self._load_tampered(tp_dir, gt_dir)
        
        if len(self.samples) == 0:
            logger.warning(f"未在 {self.root_dir} 找到数据")
        else:
            logger.info(f"[{self.split}] 加载 {len(self.samples)} 样本")
    
    def _load_tampered(self, tp_dir: str, gt_dir: str):
        """加载篡改图像"""
        valid_exts = {'.jpg', '.jpeg', '.png', '.tif', '.bmp'}
        tp_files = [f for f in os.listdir(tp_dir) 
                    if os.path.splitext(f.lower())[1] in valid_exts]
        
        for tp_file in tp_files:
            tp_path = os.path.join(tp_dir, tp_file)
            gt_file = self._find_mask(tp_file, gt_dir)
            
            if gt_file:
                self.samples.append({
                    'image': tp_path,
                    'mask': os.path.join(gt_dir, gt_file)
                })
    
    def _find_mask(self, tp_file: str, gt_dir: str) -> Optional[str]:
        """查找匹配mask"""
        base = os.path.splitext(tp_file)[0]
        
        patterns = [
            f"{base}_gt.png", f"{base}_gt.jpg",
            f"{base}.png", f"{base}.jpg",
            f"{base}_mask.png"
        ]
        
        for p in patterns:
            if os.path.exists(os.path.join(gt_dir, p)):
                return p
        
        # 模糊匹配
        for f in os.listdir(gt_dir):
            if base[:15] in f:
                return f
        
        return None
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        
        image = Image.open(sample['image']).convert('RGB')
        mask = Image.open(sample['mask']).convert('L')
        
        if self.split == 'train' and isinstance(self.transform, AdvancedDomainRandomization):
            image_tensor, mask_tensor = self.transform(image, mask, self.img_size)
        else:
            image_tensor, mask_tensor = self.transform(image, mask)
        
        return {
            'image': image_tensor,
            'mask': mask_tensor,
            'path': sample['image']
        }


def create_dataloaders(
    train_dir: str, test_dir: str,
    batch_size: int = 4, img_size: int = 448,
    num_workers: int = 4, aug_strength: str = 'strong'
) -> Tuple[DataLoader, DataLoader]:
    """创建数据加载器"""
    
    train_transform = AdvancedDomainRandomization(strength=aug_strength)
    test_transform = TestTransform(img_size=img_size)
    
    train_dataset = CASIADataset(train_dir, 'train', train_transform, img_size)
    test_dataset = CASIADataset(test_dir, 'test', test_transform, img_size)
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    return train_loader, test_loader


# ==================== 评估指标 ====================

def compute_metrics(pred: np.ndarray, target: np.ndarray,
                    threshold: float = 0.5) -> Dict[str, float]:
    """计算评估指标"""
    pred_bin = (pred > threshold).astype(np.float32).flatten()
    target_bin = target.astype(np.float32).flatten()
    
    tp = np.sum(pred_bin * target_bin)
    fp = np.sum(pred_bin * (1 - target_bin))
    fn = np.sum((1 - pred_bin) * target_bin)
    tn = np.sum((1 - pred_bin) * (1 - target_bin))
    
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)
    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-8)
    
    return {
        'f1': float(f1),
        'precision': float(precision),
        'recall': float(recall),
        'iou': float(iou),
        'accuracy': float(accuracy)
    }


def compute_auc(pred: np.ndarray, target: np.ndarray, max_samples: int = None) -> float:
    """计算AUC"""
    pred_flat = pred.flatten()
    target_flat = target.flatten()
    
    if max_samples and len(pred_flat) > max_samples:
        indices = np.random.choice(len(pred_flat), max_samples, replace=False)
        pred_flat = pred_flat[indices]
        target_flat = target_flat[indices]
    
    try:
        return float(roc_auc_score(target_flat, pred_flat))
    except:
        return 0.5


def find_optimal_threshold(pred: np.ndarray, target: np.ndarray, max_samples: int = None) -> float:
    """找最优阈值"""
    pred_flat = pred.flatten()
    target_flat = target.flatten()
    
    if max_samples and len(pred_flat) > max_samples:
        indices = np.random.choice(len(pred_flat), max_samples, replace=False)
        pred_flat = pred_flat[indices]
        target_flat = target_flat[indices]
    
    best_f1 = 0
    best_threshold = 0.5
    
    for threshold in np.arange(0.1, 0.9, 0.05):
        pred_binary = (pred_flat > threshold).astype(np.float32)
        tp = np.sum(pred_binary * target_flat)
        fp = np.sum(pred_binary * (1 - target_flat))
        fn = np.sum((1 - pred_binary) * target_flat)
        
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    return float(best_threshold)


# ==================== EMA ====================

class EMA:
    """指数滑动平均"""
    
    def __init__(self, model: torch.nn.Module, decay: float = 0.9999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = (
                    self.decay * self.shadow[name] + 
                    (1 - self.decay) * param.data
                )
    
    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]
    
    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}


# ==================== 辅助函数 ====================

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def save_results(results: dict, path: str):
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(v) for v in obj]
        return obj
    
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(convert(results), f, indent=4, ensure_ascii=False)
