"""
工具模块 V1.3.1 - 数据加载、ELA生成、增强数据增强
"""

import os
import io
import logging
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import random

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ==================== ELA生成 ====================

def generate_ela(image: Image.Image, quality: int = 90) -> Image.Image:
    """生成Error Level Analysis图像"""
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # 重新压缩
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', quality=quality)
    buffer.seek(0)
    recompressed = Image.open(buffer).convert('RGB')
    
    # 计算差异并放大
    original = np.array(image, dtype=np.float32)
    recomp = np.array(recompressed, dtype=np.float32)
    ela = np.abs(original - recomp)
    
    # 归一化并放大对比度
    ela = ela * 10  # 放大差异
    ela = np.clip(ela, 0, 255).astype(np.uint8)
    
    return Image.fromarray(ela)


# ==================== 增强数据增强 ====================

class AdvancedAugmentation:
    """高级数据增强"""
    
    def __init__(self, p: float = 0.5):
        self.p = p
    
    def jpeg_compression(self, img: Image.Image, quality_range: tuple = (30, 95)) -> Image.Image:
        """JPEG压缩增强"""
        if random.random() > self.p:
            return img
        quality = random.randint(*quality_range)
        buffer = io.BytesIO()
        img.save(buffer, format='JPEG', quality=quality)
        buffer.seek(0)
        return Image.open(buffer).convert('RGB')
    
    def gaussian_noise(self, img: np.ndarray, std_range: tuple = (5, 25)) -> np.ndarray:
        """高斯噪声"""
        if random.random() > self.p:
            return img
        std = random.uniform(*std_range)
        noise = np.random.normal(0, std, img.shape)
        return np.clip(img + noise, 0, 255).astype(np.uint8)
    
    def color_jitter(self, img: Image.Image) -> Image.Image:
        """颜色抖动"""
        if random.random() > self.p:
            return img
        from torchvision.transforms import ColorJitter
        jitter = ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)
        return jitter(img)
    
    def blur(self, img: Image.Image, radius_range: tuple = (0.5, 2.0)) -> Image.Image:
        """模糊"""
        if random.random() > self.p:
            return img
        from PIL import ImageFilter
        radius = random.uniform(*radius_range)
        return img.filter(ImageFilter.GaussianBlur(radius=radius))
    
    def __call__(self, img: Image.Image) -> Image.Image:
        img = self.jpeg_compression(img)
        img = self.color_jitter(img)
        img = self.blur(img)
        img_np = np.array(img)
        img_np = self.gaussian_noise(img_np)
        return Image.fromarray(img_np)


# ==================== 数据集 ====================

class CASIADatasetV3(Dataset):
    """CASIA数据集 V1.3 - 支持ELA"""
    
    def __init__(
        self,
        root_dir: str,
        img_size: int = 448,
        is_train: bool = True,
        use_ela: bool = True,
        ela_quality: int = 90,
        augment: bool = True
    ):
        self.root_dir = root_dir
        self.img_size = img_size
        self.is_train = is_train
        self.use_ela = use_ela
        self.ela_quality = ela_quality
        
        self.tp_dir = os.path.join(root_dir, 'Tp')
        self.gt_dir = os.path.join(root_dir, 'Gt')
        
        self.pairs = self._load_pairs()
        
        # 数据增强
        self.augment = augment and is_train
        self.advanced_aug = AdvancedAugmentation(p=0.3) if self.augment else None
        
        # 基础变换
        self.img_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.mask_transform = transforms.Compose([
            transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.NEAREST),
            transforms.ToTensor()
        ])
        
        logger.info(f"加载了 {len(self.pairs)} 对图像-掩码")

    def _load_pairs(self):
        pairs = []
        if not os.path.exists(self.tp_dir):
            return pairs
        
        for tp_file in os.listdir(self.tp_dir):
            if not tp_file.lower().endswith(('.jpg', '.png', '.tif', '.bmp')):
                continue
            
            tp_path = os.path.join(self.tp_dir, tp_file)
            base_name = os.path.splitext(tp_file)[0]
            
            # 查找对应掩码
            gt_candidates = [
                os.path.join(self.gt_dir, base_name + '_gt.png'),
                os.path.join(self.gt_dir, base_name + '.png'),
            ]
            
            gt_path = None
            for candidate in gt_candidates:
                if os.path.exists(candidate):
                    gt_path = candidate
                    break
            
            if gt_path:
                pairs.append((tp_path, gt_path))
        
        return pairs
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        tp_path, gt_path = self.pairs[idx]
        
        # 加载图像
        img = Image.open(tp_path).convert('RGB')
        mask = Image.open(gt_path).convert('L')
        
        # 高级数据增强
        if self.advanced_aug:
            img = self.advanced_aug(img)
        
        # 基础增强
        if self.augment:
            if random.random() > 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
            if random.random() > 0.5:
                img = img.transpose(Image.FLIP_TOP_BOTTOM)
                mask = mask.transpose(Image.FLIP_TOP_BOTTOM)
            if random.random() > 0.5:
                angle = random.choice([90, 180, 270])
                img = img.rotate(angle)
                mask = mask.rotate(angle)
        
        # 生成ELA
        if self.use_ela:
            ela = generate_ela(img, quality=self.ela_quality)
            ela_tensor = self.img_transform(ela)
        else:
            ela_tensor = torch.zeros(3, self.img_size, self.img_size)
        
        # 转换
        img_tensor = self.img_transform(img)
        mask_tensor = self.mask_transform(mask)
        mask_tensor = (mask_tensor > 0.5).float()
        
        return img_tensor, ela_tensor, mask_tensor


# ==================== 数据加载器 ====================

def get_dataloaders(
    train_dir: str,
    val_dir: str,
    img_size: int = 448,
    batch_size: int = 8,
    num_workers: int = 4,
    use_ela: bool = True
):
    train_dataset = CASIADatasetV3(
        train_dir, img_size=img_size, is_train=True, use_ela=use_ela, augment=True
    )
    val_dataset = CASIADatasetV3(
        val_dir, img_size=img_size, is_train=False, use_ela=use_ela, augment=False
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    return train_loader, val_loader


# ==================== 评估指标 ====================

def calculate_metrics(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5):
    """计算F1和AUC"""
    from sklearn.metrics import f1_score, roc_auc_score
    
    pred_np = pred.detach().cpu().numpy().flatten()
    target_np = target.detach().cpu().numpy().flatten()
    
    pred_binary = (pred_np > threshold).astype(np.float32)
    
    f1 = f1_score(target_np, pred_binary, zero_division=0)
    
    try:
        auc = roc_auc_score(target_np, pred_np)
    except:
        auc = 0.5
    
    return f1, auc


def calculate_iou(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5):
    """计算IoU"""
    pred_binary = (pred > threshold).float()
    intersection = (pred_binary * target).sum()
    union = pred_binary.sum() + target.sum() - intersection
    return (intersection / (union + 1e-8)).item()
