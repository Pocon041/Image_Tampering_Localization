"""
训练模块 - 模型训练和验证
"""
# export HF_ENDPOINT=https://hf-mirror.com
import os
import time
import numpy as np
from typing import Dict, Optional, Tuple
from dataclasses import asdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from model import DINOv3ForgeryDetector, CombinedLoss
from utils import (
    ModelConfig, TrainingConfig,
    create_dataloaders, save_config, save_results,
    compute_f1_score, compute_auc_score
)


class Trainer:
    """模型训练器"""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig,
        device: str = 'cuda',
        checkpoint_dir: str = 'checkpoints'
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # 优化器 - 只优化可训练参数
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = Adam(trainable_params, lr=config.learning_rate)
        
        # 学习率调度器
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5
        )
        
        # 损失函数
        self.criterion = CombinedLoss(
            bce_weight=config.bce_weight,
            dice_weight=config.dice_weight
        )
        
        # 训练状态
        self.best_val_loss = float('inf')
        self.best_auc = 0.0
        self.epochs_without_improvement = 0
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_auc': [],
            'val_f1': [],
            'learning_rate': []
        }
    
    def train_epoch(self, epoch: int, num_epochs: int) -> float:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        
        pbar = tqdm(self.train_loader, 
                    desc=f'Epoch {epoch+1}/{num_epochs} [Train]',
                    dynamic_ncols=True)
        
        for batch in pbar:
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, masks)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(self.train_loader)
    
    @torch.no_grad()
    def validate(self, epoch: int, num_epochs: int, compute_metrics: bool = False) -> Tuple[float, float, float]:
        """验证"""
        self.model.eval()
        total_loss = 0.0
        
        all_preds = [] if compute_metrics else None
        all_targets = [] if compute_metrics else None
        
        pbar = tqdm(self.val_loader, 
                    desc=f'Epoch {epoch+1}/{num_epochs} [Val]  ',
                    dynamic_ncols=True)
        
        for batch in pbar:
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            outputs = self.model(images)
            loss = self.criterion(outputs, masks)
            total_loss += loss.item()
            
            # 只在需要时收集数据计算指标
            if compute_metrics:
                b = outputs.shape[0]
                for i in range(b):
                    pred_flat = outputs[i].cpu().numpy().flatten()
                    target_flat = masks[i].cpu().numpy().flatten()
                    # 随机采样5000个像素加速
                    if len(pred_flat) > 5000:
                        idx = np.random.choice(len(pred_flat), 5000, replace=False)
                        pred_flat = pred_flat[idx]
                        target_flat = target_flat[idx]
                    all_preds.append(pred_flat)
                    all_targets.append(target_flat)
        
        val_loss = total_loss / len(self.val_loader)
        
        # 计算F1和AUC
        if compute_metrics and all_preds:
            preds = np.concatenate(all_preds)
            targets = np.concatenate(all_targets)
            try:
                val_auc = compute_auc_score(preds, targets)
            except:
                val_auc = 0.5
            val_f1, _, _ = compute_f1_score(preds, targets, threshold=0.5)
        else:
            val_auc = -1  # 表示未计算
            val_f1 = -1
        
        return val_loss, val_auc, val_f1
    
    def train(self, num_epochs: Optional[int] = None, metric_interval: int = 5) -> Dict:
        """
        完整训练流程
        
        Args:
            num_epochs: 训练轮数
            metric_interval: 每隔多少个epoch计算一次F1和AUC
        """
        if num_epochs is None:
            num_epochs = self.config.num_epochs
        
        print(f"\n{'='*70}")
        print(f"开始训练 | 训练集: {len(self.train_loader.dataset)} | 验证集: {len(self.val_loader.dataset)} | Epochs: {num_epochs}")
        print(f"每 {metric_interval} 个epoch计算F1/AUC")
        print(f"{'='*70}")
        
        start_time = time.time()
        
        for epoch in range(num_epochs):
            epoch_start = time.time()
            
            # 是否计算详细指标
            compute_metrics = (epoch + 1) % metric_interval == 0 or epoch == num_epochs - 1
            
            # 训练
            train_loss = self.train_epoch(epoch, num_epochs)
            
            # 验证
            val_loss, val_auc, val_f1 = self.validate(epoch, num_epochs, compute_metrics)
            
            # 更新学习率
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_auc'].append(val_auc if val_auc >= 0 else None)
            self.history['val_f1'].append(val_f1 if val_f1 >= 0 else None)
            self.history['learning_rate'].append(current_lr)
            
            epoch_time = time.time() - epoch_start
            
            # 打印epoch结果
            if compute_metrics:
                is_best = val_auc > self.best_auc
                best_mark = " ★" if is_best else ""
                print(f"Epoch {epoch+1}/{num_epochs} ({epoch_time:.0f}s) | "
                      f"Loss: {train_loss:.4f}/{val_loss:.4f} | "
                      f"AUC: {val_auc:.4f} | F1: {val_f1:.4f} | "
                      f"LR: {current_lr:.6f}{best_mark}")
                
                # 保存最佳模型（基于AUC）
                if is_best:
                    self.best_auc = val_auc
                    self.best_val_loss = val_loss
                    self.epochs_without_improvement = 0
                    self.save_checkpoint(os.path.join(self.checkpoint_dir, 'best_model.pth'))
            else:
                print(f"Epoch {epoch+1}/{num_epochs} ({epoch_time:.0f}s) | "
                      f"Loss: {train_loss:.4f}/{val_loss:.4f} | "
                      f"LR: {current_lr:.6f}")
            
            # 基于val_loss判断早停
            if val_loss < self.best_val_loss * 0.999:  # 有明显改善
                self.epochs_without_improvement = 0
                if not compute_metrics:  # 如果没计算指标，也保存一下
                    self.best_val_loss = val_loss
                    self.save_checkpoint(os.path.join(self.checkpoint_dir, 'best_model.pth'))
            else:
                self.epochs_without_improvement += 1
            
            # 早停
            if self.epochs_without_improvement >= self.config.early_stopping_patience:
                print(f"\n早停触发，{self.config.early_stopping_patience} 个epoch无改善")
                break
        
        total_time = time.time() - start_time
        print(f"{'='*70}")
        print(f"训练完成！总时间: {total_time/60:.1f}分钟 | 最佳AUC: {self.best_auc:.4f}")
        print(f"{'='*70}")
        
        return self.history
    
    def save_checkpoint(self, path: str):
        """保存检查点"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'best_auc': self.best_auc,
            'history': self.history
        }
        torch.save(checkpoint, path)
    
    def load_checkpoint(self, path: str):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_val_loss = checkpoint['best_val_loss']
        self.best_auc = checkpoint.get('best_auc', 0.0)
        self.history = checkpoint['history']


def main():
    """主训练函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='训练图像篡改定位模型')
    parser.add_argument('--train_dir', type=str, default='../casia2', help='训练数据目录')
    parser.add_argument('--val_dir', type=str, default='../casia1', help='验证数据目录')
    parser.add_argument('--batch_size', type=int, default=8, help='批次大小')
    parser.add_argument('--epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    parser.add_argument('--device', type=str, default='cuda', help='设备')
    parser.add_argument('--checkpoint_dir', type=str, default='.', help='检查点目录')
    parser.add_argument('--metric_interval', type=int, default=5, help='计算F1/AUC的间隔epoch数')
    
    args = parser.parse_args()
    
    # 配置
    model_config = ModelConfig()
    training_config = TrainingConfig(
        batch_size=args.batch_size,
        learning_rate=args.lr,
        num_epochs=args.epochs
    )
    
    # 保存配置
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    config_dict = {
        'model': asdict(model_config),
        'training': asdict(training_config)
    }
    save_config(config_dict, os.path.join(args.checkpoint_dir, 'config.json'))
    
    # 创建数据加载器
    print("加载数据集...")
    train_loader, val_loader = create_dataloaders(
        train_dir=args.train_dir,
        test_dir=args.val_dir,
        batch_size=args.batch_size,
        img_size=model_config.img_size
    )
    
    # 创建模型
    print("创建模型...")
    device = args.device if torch.cuda.is_available() else 'cpu'
    model = DINOv3ForgeryDetector(
        backbone_name=model_config.backbone_name,
        img_size=model_config.img_size,
        freeze_backbone=model_config.freeze_backbone
    )
    
    # 创建训练器
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=training_config,
        device=device,
        checkpoint_dir=args.checkpoint_dir
    )
    
    # 训练
    history = trainer.train(metric_interval=args.metric_interval)
    
    # 保存训练历史
    save_results(history, os.path.join(args.checkpoint_dir, 'training_history.json'))


if __name__ == '__main__':
    main()
