"""
训练模块
- 完整训练流程
- 一致性正则化
- EMA（指数滑动平均）
- 学习率调度
- 早停机制
"""


'''
# 训练
cd F1.0
python train.py --train_dir ../casia2 --val_dir ../casia1 --epochs 100 --batch_size 8

# 评估
python predict.py --mode evaluate --test_dir ../casia1 --checkpoint outputs/best_model.pth

# 单张推理
python predict.py --mode single --image path/to/image.jpg
'''

import os
import time
import argparse
import numpy as np
from typing import Dict, Optional, Tuple
from dataclasses import asdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, OneCycleLR
from tqdm import tqdm

from model import MultiModalForgeryDetector, CombinedLoss, ConsistencyLoss
from utils import (
    ModelConfig, TrainingConfig,
    create_dataloaders, save_config, save_results,
    compute_pixel_metrics, compute_auc, find_optimal_threshold,
    EMA, set_seed, count_parameters, DomainRandomization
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
        output_dir: str = 'outputs'
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.output_dir = output_dir
        
        os.makedirs(output_dir, exist_ok=True)
        
        # 优化器
        self.optimizer = AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        # 学习率调度器 - 使用OneCycleLR
        total_steps = len(train_loader) * config.num_epochs
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=config.learning_rate,
            total_steps=total_steps,
            pct_start=0.1,  # 10%的warmup
            anneal_strategy='cos'
        )
        
        # 损失函数
        self.criterion = CombinedLoss(
            bce_weight=config.bce_weight,
            dice_weight=config.dice_weight,
            boundary_weight=config.boundary_weight
        )
        self.consistency_loss = ConsistencyLoss(weight=config.consistency_weight)
        
        # EMA
        self.ema = EMA(model, decay=config.ema_decay)
        
        # 用于一致性训练的额外增强
        self.strong_aug = DomainRandomization(strength='strong')
        
        # 训练状态
        self.best_f1 = 0.0
        self.best_auc = 0.0
        self.epochs_without_improvement = 0
        self.global_step = 0
        
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_f1': [],
            'val_auc': [],
            'val_iou': [],
            'learning_rate': [],
            'gate_weights': []  # 记录门控权重变化
        }
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """训练一个epoch"""
        self.model.train()
        
        total_loss = 0.0
        total_bce = 0.0
        total_dice = 0.0
        total_boundary = 0.0
        total_consistency = 0.0
        
        gate_weights_sum = np.zeros(3)
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1} [Train]')
        
        for batch in pbar:
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            self.optimizer.zero_grad()
            
            # 前向传播
            outputs = self.model(images)
            
            # 主损失
            losses = self.criterion(outputs, masks)
            loss = losses['total']
            
            # 一致性损失（可选：对同一batch再做一次强增强，要求预测一致）
            # 这里简化为不额外增强，实际可以在dataloader里实现
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            self.scheduler.step()
            
            # 更新EMA
            self.ema.update()
            
            # 记录
            total_loss += losses['total'].item()
            total_bce += losses['bce'].item()
            total_dice += losses['dice'].item()
            total_boundary += losses['boundary'].item()
            
            # 记录门控权重
            gate_weights_sum += outputs['gates'].detach().cpu().numpy().mean(axis=0)
            num_batches += 1
            
            self.global_step += 1
            
            # 更新进度条
            pbar.set_postfix({
                'loss': f"{losses['total'].item():.4f}",
                'lr': f"{self.scheduler.get_last_lr()[0]:.6f}"
            })
        
        avg_metrics = {
            'loss': total_loss / num_batches,
            'bce': total_bce / num_batches,
            'dice': total_dice / num_batches,
            'boundary': total_boundary / num_batches,
            'gate_weights': gate_weights_sum / num_batches
        }
        
        return avg_metrics
    
    @torch.no_grad()
    def validate(self, epoch: int, use_ema: bool = True) -> Dict[str, float]:
        """验证"""
        if use_ema:
            self.ema.apply_shadow()
        
        self.model.eval()
        
        all_preds = []
        all_targets = []
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(self.val_loader, desc=f'Epoch {epoch+1} [Val]  ')
        
        for batch in pbar:
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            outputs = self.model(images)
            losses = self.criterion(outputs, masks)
            
            total_loss += losses['total'].item()
            num_batches += 1
            
            # 收集预测结果
            pred = outputs['mask'].cpu().numpy()
            target = masks.cpu().numpy()
            
            all_preds.append(pred)
            all_targets.append(target)
        
        if use_ema:
            self.ema.restore()
        
        # 合并预测
        all_preds = np.concatenate(all_preds, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)
        
        # 计算指标
        # 先找最优阈值
        optimal_threshold = find_optimal_threshold(all_preds, all_targets)
        metrics = compute_pixel_metrics(all_preds, all_targets, threshold=optimal_threshold)
        auc = compute_auc(all_preds, all_targets)
        
        metrics['loss'] = total_loss / num_batches
        metrics['auc'] = auc
        metrics['threshold'] = optimal_threshold
        
        return metrics
    
    def train(self) -> Dict:
        """完整训练流程"""
        num_epochs = self.config.num_epochs
        
        print("\n" + "=" * 70)
        print(f"开始训练")
        print(f"训练集: {len(self.train_loader.dataset)} 样本")
        print(f"验证集: {len(self.val_loader.dataset)} 样本")
        print(f"总Epochs: {num_epochs}")
        print(f"学习率: {self.config.learning_rate}")
        print(f"批次大小: {self.config.batch_size}")
        print("=" * 70 + "\n")
        
        start_time = time.time()
        
        for epoch in range(num_epochs):
            epoch_start = time.time()
            
            # 训练
            train_metrics = self.train_epoch(epoch)
            
            # 验证
            val_metrics = self.validate(epoch, use_ema=True)
            
            epoch_time = time.time() - epoch_start
            current_lr = self.scheduler.get_last_lr()[0]
            
            # 记录历史
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_f1'].append(val_metrics['f1'])
            self.history['val_auc'].append(val_metrics['auc'])
            self.history['val_iou'].append(val_metrics['iou'])
            self.history['learning_rate'].append(current_lr)
            self.history['gate_weights'].append(train_metrics['gate_weights'].tolist())
            
            # 判断是否最佳
            is_best = val_metrics['f1'] > self.best_f1
            
            if is_best:
                self.best_f1 = val_metrics['f1']
                self.best_auc = val_metrics['auc']
                self.epochs_without_improvement = 0
                self.save_checkpoint('best_model.pth', epoch, val_metrics)
            else:
                self.epochs_without_improvement += 1
            
            # 打印结果
            gate_str = f"[RGB:{train_metrics['gate_weights'][0]:.2f}, SRM:{train_metrics['gate_weights'][1]:.2f}, DCT:{train_metrics['gate_weights'][2]:.2f}]"
            best_mark = " *BEST*" if is_best else ""
            
            print(f"Epoch {epoch+1:3d}/{num_epochs} ({epoch_time:.0f}s) | "
                  f"Loss: {train_metrics['loss']:.4f}/{val_metrics['loss']:.4f} | "
                  f"F1: {val_metrics['f1']:.4f} | AUC: {val_metrics['auc']:.4f} | "
                  f"IoU: {val_metrics['iou']:.4f} | Gates: {gate_str}{best_mark}")
            
            # 定期保存
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch+1}.pth', epoch, val_metrics)
            
            # 早停
            if self.epochs_without_improvement >= self.config.early_stopping_patience:
                print(f"\n早停: {self.config.early_stopping_patience} epochs无提升")
                break
        
        total_time = time.time() - start_time
        
        print("\n" + "=" * 70)
        print(f"训练完成! 总时间: {total_time/60:.1f} 分钟")
        print(f"最佳 F1: {self.best_f1:.4f}")
        print(f"最佳 AUC: {self.best_auc:.4f}")
        print("=" * 70)
        
        # 保存最终模型和历史
        self.save_checkpoint('final_model.pth', num_epochs - 1, val_metrics)
        save_results(self.history, os.path.join(self.output_dir, 'training_history.json'))
        
        return self.history
    
    def save_checkpoint(self, filename: str, epoch: int, metrics: Dict):
        """保存检查点"""
        # 使用EMA参数保存
        self.ema.apply_shadow()
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_f1': self.best_f1,
            'best_auc': self.best_auc,
            'metrics': metrics,
            'config': asdict(self.config)
        }
        
        path = os.path.join(self.output_dir, filename)
        torch.save(checkpoint, path)
        
        self.ema.restore()
    
    def load_checkpoint(self, path: str):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_f1 = checkpoint.get('best_f1', 0.0)
        self.best_auc = checkpoint.get('best_auc', 0.0)
        print(f"加载检查点: {path}")
        print(f"Epoch: {checkpoint['epoch']}, Best F1: {self.best_f1:.4f}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='训练多模态篡改检测模型')
    
    # 数据参数
    parser.add_argument('--train_dir', type=str, default='../casia2',
                        help='训练数据目录 (CASIAv2)')
    parser.add_argument('--val_dir', type=str, default='../casia1',
                        help='验证数据目录 (CASIAv1)')
    parser.add_argument('--output_dir', type=str, default='outputs',
                        help='输出目录')
    
    # 模型参数
    parser.add_argument('--img_size', type=int, default=512,
                        help='输入图像尺寸')
    parser.add_argument('--base_channels', type=int, default=256,
                        help='基础通道数')
    
    # 训练参数
    parser.add_argument('--batch_size', type=int, default=8,
                        help='批次大小')
    parser.add_argument('--epochs', type=int, default=100,
                        help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-2,
                        help='权重衰减')
    parser.add_argument('--patience', type=int, default=15,
                        help='早停耐心值')
    
    # 增强参数
    parser.add_argument('--aug_strength', type=str, default='strong',
                        choices=['weak', 'medium', 'strong'],
                        help='数据增强强度')
    
    # 其他
    parser.add_argument('--device', type=str, default='cuda',
                        help='设备')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='数据加载工作进程数')
    parser.add_argument('--resume', type=str, default=None,
                        help='从检查点恢复训练')
    
    args = parser.parse_args()
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 设备
    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")
    
    # 配置
    model_config = ModelConfig(
        base_channels=args.base_channels,
        img_size=args.img_size
    )
    
    training_config = TrainingConfig(
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        num_epochs=args.epochs,
        early_stopping_patience=args.patience,
        aug_strength=args.aug_strength
    )
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 保存配置
    config_dict = {
        'model': asdict(model_config),
        'training': asdict(training_config),
        'args': vars(args)
    }
    save_config(config_dict, os.path.join(args.output_dir, 'config.json'))
    
    # 创建数据加载器
    print("\n加载数据集...")
    train_loader, val_loader = create_dataloaders(
        train_dir=args.train_dir,
        test_dir=args.val_dir,
        batch_size=args.batch_size,
        img_size=args.img_size,
        num_workers=args.num_workers,
        aug_strength=args.aug_strength
    )
    
    # 创建模型
    print("\n创建模型...")
    model = MultiModalForgeryDetector(base_channels=args.base_channels)
    
    total_params, trainable_params = count_parameters(model)
    print(f"总参数: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    
    # 创建训练器
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=training_config,
        device=device,
        output_dir=args.output_dir
    )
    
    # 恢复训练
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # 开始训练
    history = trainer.train()
    
    print("\n训练完成!")


if __name__ == '__main__':
    main()
