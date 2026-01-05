import os
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
from itertools import product
import pickle
import hashlib
import warnings
warnings.filterwarnings('ignore')

from feature_extractor import MultiModalFeatureExtractor
from classifier import ForgeryClassifier
from dataset import PatchDataset
from feature_manager import FeatureManager


class AblationStudy:
    
    def __init__(self, train_dir: str, test_dir: str, output_dir: str = 'ablation_results'):
        self.train_dir = train_dir
        self.test_dir = test_dir
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.feature_manager = FeatureManager()
        
        self.feature_configs = self._generate_feature_configs()
        
        self.model_types = ['knn', 'svm', 'rf']
        
        self.results = []
    
    def _generate_feature_configs(self) -> list:
        configs = []
        
        key_configs = [
            {'rgb': True, 'freq': False, 'texture': False, 'noise': False, 'edge': False, 'name': 'rgb'},
            {'rgb': False, 'freq': True, 'texture': False, 'noise': False, 'edge': False, 'name': 'freq'},
            {'rgb': False, 'freq': False, 'texture': True, 'noise': False, 'edge': False, 'name': 'texture'},
            
            {'rgb': True, 'freq': True, 'texture': False, 'noise': False, 'edge': False, 'name': 'rgb+freq'},
            {'rgb': True, 'freq': False, 'texture': True, 'noise': False, 'edge': False, 'name': 'rgb+texture'},
            {'rgb': False, 'freq': True, 'texture': True, 'noise': False, 'edge': False, 'name': 'freq+texture'},
            
            {'rgb': True, 'freq': True, 'texture': True, 'noise': False, 'edge': False, 'name': 'rgb+freq+texture'},
            
            {'rgb': True, 'freq': True, 'texture': False, 'noise': True, 'edge': False, 'name': 'rgb+freq+noise'},
            {'rgb': True, 'freq': True, 'texture': True, 'noise': True, 'edge': False, 'name': 'rgb+freq+texture+noise'},
            
            {'rgb': True, 'freq': True, 'texture': True, 'noise': True, 'edge': True, 'name': 'all_features'},
        ]
        
        for cfg in key_configs:
            config = {
                'use_rgb': cfg['rgb'],
                'use_freq': cfg['freq'],
                'use_texture': cfg['texture'],
                'use_noise': cfg['noise'],
                'use_edge': cfg['edge'],
                'name': cfg['name']
            }
            configs.append(config)
        
        return configs
    
    def run_experiment(self, patch_size: int = 64, stride: int = 32, 
                      max_train_images: int = 300, max_test_images: int = 100,
                      balance_ratio: float = 1.5):
        
        train_cache = self.feature_manager.extract_all_features(
            data_dir=self.train_dir,
            split='train',
            patch_size=patch_size,
            stride=stride,
            balance_ratio=balance_ratio
        )
        X_train_all = train_cache['X_all']
        y_train_all = train_cache['y']
        
        test_cache = self.feature_manager.extract_all_features(
            data_dir=self.test_dir,
            split='test',
            patch_size=patch_size,
            stride=stride,
            balance_ratio=1.0
        )
        X_test_all = test_cache['X_all']
        y_test_all = test_cache['y']
        
        for idx, feature_config in enumerate(self.feature_configs, 1):
            
            X_train = self.feature_manager.select_features(X_train_all, feature_config)
            X_test = self.feature_manager.select_features(X_test_all, feature_config)
            
            y_train = y_train_all
            y_test = y_test_all
            
            if max_train_images is not None and max_train_images < len(X_train):
                indices = np.random.choice(len(X_train), max_train_images, replace=False)
                X_train = X_train[indices]
                y_train = y_train[indices]
            
            if max_test_images is not None and max_test_images < len(X_test):
                indices = np.random.choice(len(X_test), max_test_images, replace=False)
                X_test = X_test[indices]
                y_test = y_test[indices]
            
            for model_type in self.model_types:
                
                try:
                    classifier = ForgeryClassifier(model_type=model_type)
                    classifier.fit(X_train, y_train)
                    
                    metrics = classifier.evaluate(X_test, y_test)
                    
                    result = {
                        'feature_config': feature_config['name'],
                        'model_type': model_type,
                        'f1': metrics['f1'],
                        'auc': metrics['auc'],
                        'precision': metrics['precision'],
                        'recall': metrics['recall'],
                        'accuracy': metrics['accuracy'],
                        'feature_dim': X_train.shape[1],
                        'train_samples': X_train.shape[0],
                        'test_samples': X_test.shape[0]
                    }
                    self.results.append(result)
                    
                except Exception as e:
                    continue
    
    def save_results(self):
        df = pd.DataFrame(self.results)
        
        csv_path = self.output_dir / 'ablation_results.csv'
        df.to_csv(csv_path, index=False, float_format='%.4f')
        
        yaml_path = self.output_dir / 'ablation_results.yaml'
        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.results, f, allow_unicode=True)
        
        return df

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='传统ML消融实验')
    parser.add_argument('--train_dir', type=str, default='./casia2')
    parser.add_argument('--test_dir', type=str, default='./casia1')
    parser.add_argument('--output_dir', type=str, default='ablation_results')
    parser.add_argument('--patch_size', type=int, default=64)
    parser.add_argument('--stride', type=int, default=32)
    parser.add_argument('--max_train_images', type=int, default=300)
    parser.add_argument('--max_test_images', type=int, default=100)
    parser.add_argument('--balance_ratio', type=float, default=1.5)
    
    args = parser.parse_args()
    
    study = AblationStudy(
        train_dir=args.train_dir,
        test_dir=args.test_dir,
        output_dir=args.output_dir
    )
    
    study.run_experiment(
        patch_size=args.patch_size,
        stride=args.stride,
        max_train_images=args.max_train_images,
        max_test_images=args.max_test_images,
        balance_ratio=args.balance_ratio
    )
    
    df = study.save_results()


if __name__ == '__main__':
    main()
