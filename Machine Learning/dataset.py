import os
import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, List
from tqdm import tqdm
import multiprocessing as mp
from feature_extractor import MultiModalFeatureExtractor


class PatchDataset:
    def __init__(self, data_dir: str, patch_size: int = 64, 
                 stride: int = 32, balance_ratio: float = 1.0):
        self.data_dir = Path(data_dir)
        self.patch_size = patch_size
        self.stride = stride
        self.balance_ratio = balance_ratio
        
        self.image_mask_pairs = []
        self._load_pairs()
    
    def _load_pairs(self):
        if (self.data_dir / 'Tp').exists():
            tp_dir = self.data_dir / 'Tp'
            gt_dir = self.data_dir / 'Gt'
            
            for img_path in tp_dir.glob('*.jpg'):
                mask_path = gt_dir / img_path.name.replace('.jpg', '_gt.png')
                if mask_path.exists():
                    self.image_mask_pairs.append((str(img_path), str(mask_path)))
        else:
            for img_path in self.data_dir.glob('**/*.jpg'):
                mask_path = img_path.parent / (img_path.stem + '_mask.png')
                if mask_path.exists():
                    self.image_mask_pairs.append((str(img_path), str(mask_path)))
    
    def extract_patches_from_image(self, image_path: str, mask_path: str,
                                   extractor: MultiModalFeatureExtractor) -> Tuple[List, List]:
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        if image is None or mask is None:
            return [], []
        
        h, w = image.shape[:2]
        
        patches_features = []
        patches_labels = []
        
        for y in range(0, h - self.patch_size + 1, self.stride):
            for x in range(0, w - self.patch_size + 1, self.stride):
                patch = image[y:y+self.patch_size, x:x+self.patch_size]
                mask_patch = mask[y:y+self.patch_size, x:x+self.patch_size]
                
                label = 1 if np.mean(mask_patch > 127) > 0.5 else 0
                
                try:
                    features = extractor.extract_all_features(patch)
                    patches_features.append(features)
                    patches_labels.append(label)
                except Exception as e:
                    continue
        
        return patches_features, patches_labels
    
    def build_dataset(self, extractor: MultiModalFeatureExtractor,
                     max_samples: int = None) -> Tuple[np.ndarray, np.ndarray]:
        
        if len(self.image_mask_pairs) == 0:
            raise ValueError(f"数据集为空！请检查路径: {self.data_dir}\n"
                           f"   期望目录结构: Tp/ (图像) 和 Gt/ (标注)")
        
        all_features = []
        all_labels = []
        
        pairs_to_process = self.image_mask_pairs[:max_samples] if max_samples else self.image_mask_pairs
        
        for img_path, mask_path in tqdm(pairs_to_process, desc='提取特征'):
            features, labels = self.extract_patches_from_image(img_path, mask_path, extractor)
            all_features.extend(features)
            all_labels.extend(labels)
        
        if len(all_features) == 0:
            raise ValueError(f"未提取到任何特征！\n")
        
        all_features = np.array(all_features, dtype=np.float32)
        all_labels = np.array(all_labels, dtype=np.int32)
        
        if self.balance_ratio != 1.0:
            all_features, all_labels = self._balance_dataset(all_features, all_labels)
        
        return all_features, all_labels
    
    def _balance_dataset(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        pos_idx = np.where(y == 1)[0]
        neg_idx = np.where(y == 0)[0]
        
        n_pos = len(pos_idx)
        n_neg = len(neg_idx)
        
        target_neg = int(n_pos / self.balance_ratio)
        
        if target_neg < n_neg:
            neg_idx_sampled = np.random.choice(neg_idx, target_neg, replace=False)
            selected_idx = np.concatenate([pos_idx, neg_idx_sampled])
        else:
            selected_idx = np.concatenate([pos_idx, neg_idx])
        
        np.random.shuffle(selected_idx)
        
        return X[selected_idx], y[selected_idx]


class ImageLevelDataset:
    def __init__(self, data_dir: str, resize: Tuple[int, int] = (256, 256)):
        self.data_dir = Path(data_dir)
        self.resize = resize
        self.image_mask_pairs = []
        self._load_pairs()
    
    def _load_pairs(self):
        if (self.data_dir / 'Tp').exists():
            tp_dir = self.data_dir / 'Tp'
            gt_dir = self.data_dir / 'Gt'
            
            for img_path in tp_dir.glob('*.jpg'):
                mask_path = gt_dir / img_path.name.replace('.jpg', '_gt.png')
                if mask_path.exists():
                    self.image_mask_pairs.append((str(img_path), str(mask_path)))
    
    def build_dataset(self, extractor: MultiModalFeatureExtractor,
                     max_samples: int = None) -> Tuple[np.ndarray, np.ndarray]:
        
        all_features = []
        all_labels = []
        
        pairs_to_process = self.image_mask_pairs[:max_samples] if max_samples else self.image_mask_pairs
        
        for img_path, mask_path in tqdm(pairs_to_process, desc='提取特征'):
            image = cv2.imread(img_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            if image is None or mask is None:
                continue
            
            if self.resize:
                image = cv2.resize(image, self.resize)
                mask = cv2.resize(mask, self.resize)
            
            label = 1 if np.max(mask) > 127 else 0
            
            try:
                features = extractor.extract_all_features(image)
                all_features.append(features)
                all_labels.append(label)
            except Exception as e:
                continue
        
        all_features = np.array(all_features, dtype=np.float32)
        all_labels = np.array(all_labels, dtype=np.int32)
        
        return all_features, all_labels


def split_dataset(X: np.ndarray, y: np.ndarray, 
                 train_ratio: float = 0.7, val_ratio: float = 0.15) -> Tuple:
    n_samples = len(X)
    indices = np.random.permutation(n_samples)
    
    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)
    
    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train+n_val]
    test_idx = indices[n_train+n_val:]
    
    return (X[train_idx], y[train_idx],
            X[val_idx], y[val_idx],
            X[test_idx], y[test_idx])


if __name__ == '__main__':
    from feature_extractor import MultiModalFeatureExtractor
    
    dataset = PatchDataset('d:/MMADF_Final/casia2', patch_size=64, stride=32)
    extractor = MultiModalFeatureExtractor()
    
    X, y = dataset.build_dataset(extractor, max_samples=5)
