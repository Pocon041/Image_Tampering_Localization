"""
工具模块
- 数据加载与预处理
- 域随机化增强（JPEG压缩、缩放、噪声等）
- 评估指标计算
- 配置管理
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
from sklearn.metrics import roc_auc_score, precision_recall_curve, f1_score

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ==================== 配置类 ====================

@dataclass
class ModelConfig:
    """模型配置"""
    base_channels: int = 256
    img_size: int = 512


@dataclass 
class TrainingConfig:
    """训练配置"""
    batch_size: int = 8
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    num_epochs: int = 100
    early_stopping_patience: int = 15
    
    # 损失权重
    bce_weight: float = 0.5
    dice_weight: float = 0.3
    boundary_weight: float = 0.2
    consistency_weight: float = 0.1
    
    # EMA
    ema_decay: float = 0.999
    
    # 数据增强强度
    aug_strength: str = 'strong'  # 'weak', 'medium', 'strong'


def save_config(config: dict, path: str):
    """保存配置到JSON"""
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=4, ensure_ascii=False)


def load_config(path: str) -> dict:
    """从JSON加载配置"""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


# ==================== 域随机化增强 ====================

class DomainRandomization:
    """
    域随机化增强
    模拟不同相机、压缩、后处理链的差异
    这是跨库泛化的关键
    """
    
    def __init__(self, strength: str = 'strong'):
        """
        Args:
            strength: 增强强度 'weak', 'medium', 'strong'
        """
        self.strength = strength
        
        # 根据强度设置参数范围
        if strength == 'weak':
            self.jpeg_range = (70, 100)
            self.noise_std = 0.01
            self.blur_prob = 0.1
            self.color_jitter = 0.1
        elif strength == 'medium':
            self.jpeg_range = (50, 100)
            self.noise_std = 0.02
            self.blur_prob = 0.2
            self.color_jitter = 0.2
        else:  # strong
            self.jpeg_range = (30, 100)
            self.noise_std = 0.03
            self.blur_prob = 0.3
            self.color_jitter = 0.3
    
    def jpeg_compression(self, image: Image.Image) -> Image.Image:
        """随机JPEG压缩"""
        quality = random.randint(*self.jpeg_range)
        buffer = io.BytesIO()
        image.save(buffer, format='JPEG', quality=quality)
        buffer.seek(0)
        return Image.open(buffer).convert('RGB')
    
    def random_resize(self, image: Image.Image, mask: Image.Image, 
                      target_size: int) -> Tuple[Image.Image, Image.Image]:
        """随机缩放（模拟不同分辨率来源）"""
        # 随机选择插值方法
        interp_methods = [
            Image.BILINEAR,
            Image.BICUBIC,
            Image.LANCZOS
        ]
        interp = random.choice(interp_methods)
        
        # 随机决定是否先缩小再放大（模拟低质量来源）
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
        """添加高斯噪声"""
        if random.random() < 0.5:
            noise = torch.randn_like(image) * self.noise_std
            image = (image + noise).clamp(0, 1)
        return image
    
    def random_blur(self, image: Image.Image) -> Image.Image:
        """随机模糊"""
        if random.random() < self.blur_prob:
            radius = random.uniform(0.5, 1.5)
            image = image.filter(ImageFilter.GaussianBlur(radius))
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
    
    def __call__(self, image: Image.Image, mask: Image.Image, 
                 target_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        应用完整的域随机化增强
        
        Args:
            image: PIL Image
            mask: PIL Image (灰度)
            target_size: 目标尺寸
        
        Returns:
            image_tensor: (3, H, W) 增强后的图像
            mask_tensor: (1, H, W) 对应的mask
        """
        # 1. 随机缩放
        image, mask = self.random_resize(image, mask, target_size)
        
        # 2. JPEG压缩（关键增强）
        if random.random() < 0.7:
            image = self.jpeg_compression(image)
        
        # 3. 颜色增强
        image = self.color_augment(image)
        
        # 4. 随机模糊
        image = self.random_blur(image)
        
        # 5. 随机翻转
        if random.random() < 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)
        
        if random.random() < 0.5:
            image = TF.vflip(image)
            mask = TF.vflip(mask)
        
        # 6. 随机旋转
        if random.random() < 0.3:
            angle = random.choice([90, 180, 270])
            image = TF.rotate(image, angle)
            mask = TF.rotate(mask, angle)
        
        # 转换为Tensor
        image_tensor = TF.to_tensor(image)
        mask_tensor = TF.to_tensor(mask)
        
        # 7. 添加噪声
        image_tensor = self.add_noise(image_tensor)
        
        # 8. Gamma校正
        image_tensor = self.random_gamma(image_tensor)
        
        # 二值化mask
        mask_tensor = (mask_tensor > 0.5).float()
        
        return image_tensor, mask_tensor


class TestTransform:
    """测试时的变换（无增强）"""
    
    def __init__(self, img_size: int = 512):
        self.img_size = img_size
    
    def __call__(self, image: Image.Image, mask: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        # 调整大小
        image = image.resize((self.img_size, self.img_size), Image.BILINEAR)
        mask = mask.resize((self.img_size, self.img_size), Image.NEAREST)
        
        # 转换为Tensor
        image_tensor = TF.to_tensor(image)
        mask_tensor = TF.to_tensor(mask)
        
        # 二值化mask
        mask_tensor = (mask_tensor > 0.5).float()
        
        return image_tensor, mask_tensor


# ==================== 数据集类 ====================

class CASIADataset(Dataset):
    """
    CASIA数据集加载器
    支持CASIA v1和v2
    """
    
    def __init__(self, root_dir: str, split: str = 'train', 
                 transform: Optional[Callable] = None, img_size: int = 512):
        """
        Args:
            root_dir: 数据集根目录
            split: 'train' 或 'test'
            transform: 数据变换
            img_size: 图像尺寸
        """
        self.root_dir = root_dir
        self.split = split
        self.img_size = img_size
        
        if transform is None:
            if split == 'train':
                self.transform = DomainRandomization(strength='strong')
            else:
                self.transform = TestTransform(img_size=img_size)
        else:
            self.transform = transform
        
        self.samples = []
        self._load_dataset()
    
    def _load_dataset(self):
        """加载数据集"""
        # 尝试多种目录结构
        possible_structures = [
            # 结构1: Tp/ 和 Gt/
            {'tp': 'Tp', 'gt': 'Gt'},
            # 结构2: tp/ 和 gt/
            {'tp': 'tp', 'gt': 'gt'},
            # 结构3: tampered/ 和 mask/
            {'tp': 'tampered', 'gt': 'mask'},
            # 结构4: Au/ (真实图像，无mask)
            {'au': 'Au'},
        ]
        
        for struct in possible_structures:
            if 'tp' in struct:
                tp_dir = os.path.join(self.root_dir, struct['tp'])
                gt_dir = os.path.join(self.root_dir, struct['gt'])
                
                if os.path.exists(tp_dir) and os.path.exists(gt_dir):
                    self._load_tampered_images(tp_dir, gt_dir)
                    break
        
        if len(self.samples) == 0:
            logger.warning(f"未在 {self.root_dir} 找到有效数据")
        else:
            logger.info(f"[{self.split}] 加载了 {len(self.samples)} 个样本")
    
    def _load_tampered_images(self, tp_dir: str, gt_dir: str):
        """加载篡改图像和对应mask"""
        valid_exts = {'.jpg', '.jpeg', '.png', '.tif', '.bmp'}
        
        tp_files = [f for f in os.listdir(tp_dir) 
                    if os.path.splitext(f.lower())[1] in valid_exts]
        
        for tp_file in tp_files:
            tp_path = os.path.join(tp_dir, tp_file)
            gt_file = self._find_matching_mask(tp_file, gt_dir)
            
            if gt_file:
                gt_path = os.path.join(gt_dir, gt_file)
                self.samples.append({
                    'image': tp_path,
                    'mask': gt_path,
                    'label': 1  # 篡改
                })
    
    def _find_matching_mask(self, tp_file: str, gt_dir: str) -> Optional[str]:
        """查找匹配的mask文件"""
        base_name = os.path.splitext(tp_file)[0]
        
        # 尝试多种命名模式
        patterns = [
            f"{base_name}_gt.png",
            f"{base_name}_gt.jpg", 
            f"{base_name}.png",
            f"{base_name}.jpg",
            f"{base_name}_mask.png",
            f"{base_name}mask.png",
        ]
        
        for pattern in patterns:
            if os.path.exists(os.path.join(gt_dir, pattern)):
                return pattern
        
        # 模糊匹配
        gt_files = os.listdir(gt_dir)
        for gt_file in gt_files:
            gt_base = os.path.splitext(gt_file)[0]
            # 检查是否有足够的重叠
            if base_name[:15] in gt_base or gt_base[:15] in base_name:
                return gt_file
        
        return None
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        
        # 加载图像
        image = Image.open(sample['image']).convert('RGB')
        mask = Image.open(sample['mask']).convert('L')
        
        # 应用变换
        if self.split == 'train' and isinstance(self.transform, DomainRandomization):
            image_tensor, mask_tensor = self.transform(image, mask, self.img_size)
        else:
            image_tensor, mask_tensor = self.transform(image, mask)
        
        return {
            'image': image_tensor,
            'mask': mask_tensor,
            'path': sample['image']
        }


def create_dataloaders(
    train_dir: str,
    test_dir: str,
    batch_size: int = 8,
    img_size: int = 512,
    num_workers: int = 4,
    aug_strength: str = 'strong'
) -> Tuple[DataLoader, DataLoader]:
    """
    创建训练和测试数据加载器
    
    Args:
        train_dir: 训练数据目录 (CASIAv2)
        test_dir: 测试数据目录 (CASIAv1)
        batch_size: 批次大小
        img_size: 图像尺寸
        num_workers: 工作进程数
        aug_strength: 增强强度
    
    Returns:
        train_loader, test_loader
    """
    train_transform = DomainRandomization(strength=aug_strength)
    test_transform = TestTransform(img_size=img_size)
    
    train_dataset = CASIADataset(
        train_dir, split='train', 
        transform=train_transform, img_size=img_size
    )
    
    test_dataset = CASIADataset(
        test_dir, split='test',
        transform=test_transform, img_size=img_size
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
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

def compute_pixel_metrics(pred: np.ndarray, target: np.ndarray, 
                          threshold: float = 0.5) -> Dict[str, float]:
    """
    计算像素级评估指标
    
    Args:
        pred: 预测概率图 (N, H, W) 或 (H, W)
        target: 真值mask (N, H, W) 或 (H, W)
        threshold: 二值化阈值
    
    Returns:
        包含各指标的字典
    """
    pred_binary = (pred > threshold).astype(np.float32).flatten()
    target_binary = target.astype(np.float32).flatten()
    
    # 基础统计
    tp = np.sum(pred_binary * target_binary)
    fp = np.sum(pred_binary * (1 - target_binary))
    fn = np.sum((1 - pred_binary) * target_binary)
    tn = np.sum((1 - pred_binary) * (1 - target_binary))
    
    # 指标计算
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


def compute_auc(pred: np.ndarray, target: np.ndarray, max_samples: int = 100000) -> float:
    """计算AUC（带采样加速）"""
    pred_flat = pred.flatten()
    target_flat = target.flatten()
    
    # 采样加速
    if len(pred_flat) > max_samples:
        indices = np.random.choice(len(pred_flat), max_samples, replace=False)
        pred_flat = pred_flat[indices]
        target_flat = target_flat[indices]
    
    if len(np.unique(target_flat)) < 2:
        return 0.5
    
    try:
        return float(roc_auc_score(target_flat, pred_flat))
    except:
        return 0.5


def find_optimal_threshold(pred: np.ndarray, target: np.ndarray, max_samples: int = 100000) -> float:
    """找到最优阈值（带采样加速）"""
    pred_flat = pred.flatten()
    target_flat = target.flatten()
    
    # 采样加速 - 对大数据集采样
    if len(pred_flat) > max_samples:
        indices = np.random.choice(len(pred_flat), max_samples, replace=False)
        pred_flat = pred_flat[indices]
        target_flat = target_flat[indices]
    
    # 使用固定阈值网格搜索（更快）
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


# ==================== EMA（指数滑动平均） ====================

class EMA:
    """
    指数滑动平均
    用于稳定训练和提升泛化
    """
    
    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        # 初始化shadow参数
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self):
        """更新EMA参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()
    
    def apply_shadow(self):
        """应用EMA参数（用于评估）"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]
    
    def restore(self):
        """恢复原始参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}


# ==================== 辅助函数 ====================

def set_seed(seed: int = 42):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def count_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    """统计模型参数"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def save_results(results: dict, path: str):
    """保存结果到JSON"""
    # 转换numpy类型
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


if __name__ == '__main__':
    # 测试数据增强
    print("测试域随机化增强...")
    
    aug = DomainRandomization(strength='strong')
    
    # 创建测试图像
    test_image = Image.new('RGB', (256, 256), color='white')
    test_mask = Image.new('L', (256, 256), color='black')
    
    # 应用增强
    img_tensor, mask_tensor = aug(test_image, test_mask, 512)
    
    print(f"图像形状: {img_tensor.shape}")
    print(f"Mask形状: {mask_tensor.shape}")
    print(f"图像范围: [{img_tensor.min():.4f}, {img_tensor.max():.4f}]")
