import numpy as np
import pickle
from pathlib import Path
from typing import Dict, Tuple
from tqdm import tqdm

from feature_extractor import MultiModalFeatureExtractor
from dataset import PatchDataset


class FeatureManager:
    
    def __init__(self, cache_dir: str = 'feature_cache_all'):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        
        self.full_extractor = MultiModalFeatureExtractor(
            use_rgb=True,
            use_freq=True,
            use_texture=True,
            use_noise=True,
            use_edge=True
        )
        
        self.feature_dims = self._compute_feature_dims()
        self.total_dim = list(self.feature_dims.values())[-1][1]
    
    @staticmethod
    def _sanitize_matrix(X: np.ndarray) -> np.ndarray:
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    def _compute_feature_dims(self) -> Dict[str, Tuple[int, int]]:
        dummy_image = np.zeros((256, 256, 3), dtype=np.uint8)
        configs = [
            ('rgb', dict(use_rgb=True, use_freq=False, use_texture=False, use_noise=False, use_edge=False)),
            ('freq', dict(use_rgb=False, use_freq=True, use_texture=False, use_noise=False, use_edge=False)),
            ('texture', dict(use_rgb=False, use_freq=False, use_texture=True, use_noise=False, use_edge=False)),
            ('noise', dict(use_rgb=False, use_freq=False, use_texture=False, use_noise=True, use_edge=False)),
            ('edge', dict(use_rgb=False, use_freq=False, use_texture=False, use_noise=False, use_edge=True)),
        ]
        
        dims = {}
        start = 0
        for name, kwargs in configs:
            extractor = MultiModalFeatureExtractor(**kwargs)
            feat = extractor.extract_all_features(dummy_image)
            length = len(feat)
            dims[name] = (start, start + length)
            start += length
        
        return dims
    
    def _get_cache_path(self, data_dir: str, split: str) -> Path:
        cache_name = f"{Path(data_dir).name}_{split}_all_features.pkl"
        return self.cache_dir / cache_name
    
    def extract_all_features(self, data_dir: str, split: str = 'train',
                            patch_size: int = 64, stride: int = 32,
                            balance_ratio: float = 1.5) -> Dict:
        
        cache_path = self._get_cache_path(data_dir, split)
        
        if cache_path.exists():
            with open(cache_path, 'rb') as f:
                cache_data = pickle.load(f)
            
            if 'feature_dims' not in cache_data:
                cache_data['feature_dims'] = self.feature_dims
            else:
                self.feature_dims = cache_data['feature_dims']
            
            cache_data['X_all'] = self._sanitize_matrix(cache_data['X_all'])
            return cache_data
        
        dataset = PatchDataset(
            data_dir=data_dir,
            patch_size=patch_size,
            stride=stride,
            balance_ratio=balance_ratio if split == 'train' else 1.0
        )
        
        X_all, y = dataset.build_dataset(self.full_extractor, max_samples=None)
        X_all = self._sanitize_matrix(X_all)
        
        cache_data = {
            'X_all': X_all,
            'y': y,
            'feature_dims': self.feature_dims,
            'patch_size': patch_size,
            'stride': stride
        }
        
        with open(cache_path, 'wb') as f:
            pickle.dump(cache_data, f)
        
        return cache_data
    
    def select_features(self, X_all: np.ndarray, feature_config: Dict) -> np.ndarray:
        
        feature_indices = []
        dims = self.feature_dims
        n_features = X_all.shape[1]
        
        def add_indices(name: str):
            start, end = dims[name]
            if start >= n_features:
                return
            adjusted_end = min(end, n_features)
            if adjusted_end <= start:
                return
            if adjusted_end < end:
                dims[name] = (start, adjusted_end)
            feature_indices.extend(range(start, adjusted_end))
        
        if feature_config.get('use_rgb', False):
            add_indices('rgb')
        if feature_config.get('use_freq', False):
            add_indices('freq')
        if feature_config.get('use_texture', False):
            add_indices('texture')
        if feature_config.get('use_noise', False):
            add_indices('noise')
        if feature_config.get('use_edge', False):
            add_indices('edge')
        
        if len(feature_indices) == 0:
            raise ValueError("至少选择一种特征！")
        
        X_selected = X_all[:, feature_indices]
        
        return X_selected
    
    def get_features_for_config(self, data_dir: str, feature_config: Dict,
                               split: str = 'train', max_samples: int = None,
                               **kwargs) -> Tuple[np.ndarray, np.ndarray]:
        
        cache_data = self.extract_all_features(data_dir, split, **kwargs)
        
        X_all = cache_data['X_all']
        y = cache_data['y']
        
        if max_samples is not None and max_samples < len(X_all):
            indices = np.random.choice(len(X_all), max_samples, replace=False)
            X_all = X_all[indices]
            y = y[indices]
        
        X_selected = self.select_features(X_all, feature_config)
        
        return X_selected, y
    
    def update_feature_dims(self):
        
        dummy_image = np.zeros((256, 256, 3), dtype=np.uint8)
        
        extractors = {
            'rgb': MultiModalFeatureExtractor(use_rgb=True, use_freq=False, use_texture=False, use_noise=False, use_edge=False),
            'freq': MultiModalFeatureExtractor(use_rgb=False, use_freq=True, use_texture=False, use_noise=False, use_edge=False),
            'texture': MultiModalFeatureExtractor(use_rgb=False, use_freq=False, use_texture=True, use_noise=False, use_edge=False),
            'noise': MultiModalFeatureExtractor(use_rgb=False, use_freq=False, use_texture=False, use_noise=True, use_edge=False),
            'edge': MultiModalFeatureExtractor(use_rgb=False, use_freq=False, use_texture=False, use_noise=False, use_edge=True)
        }
        
        dims = {}
        start = 0
        for name, extractor in extractors.items():
            feat = extractor.extract_all_features(dummy_image)
            dim = len(feat)
            dims[name] = (start, start + dim)
            start += dim
        
        return dims


if __name__ == '__main__':
    manager = FeatureManager()
    
    dims = manager.update_feature_dims()
