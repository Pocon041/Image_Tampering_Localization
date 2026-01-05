"""
F2.0 训练模块
- 基于预训练DINOv3的篡改定位训练
- 冻结backbone，只训练解码器和融合模块
- Warmup + Cosine学习率调度
- EMA稳定训练
- 深度监督
"""

'''
# 训练命令
python train.py --train_dir ../casia2 --val_dir ../casia1 --epochs 100 --batch_size 4

# 使用更小的backbone
python train.py --backbone vit_small_patch14_dinov2.lvd142m --batch_size 8
'''

import os
import time
import argparse
import numpy as np
from typing import Dict, Optional
from dataclasses import asdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from tqdm import tqdm

from model import DINOv3ForgeryDetector, CombinedLoss
from utils import (
    ModelConfig, TrainingConfig,
    create_dataloaders, save_config, save_results,
    compute_metrics, compute_auc, find_optimal_threshold,
    EMA, set_seed, count_parameters
)


class Trainer:
    """训练器"""
    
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
        
        # 只优化需要梯度的参数
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        print(f"可训练参数组: {len(trainable_params)}")
        
        self.optimizer = AdamW(
            trainable_params,
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        # Warmup + Cosine调度
        warmup_steps = config.warmup_epochs * len(train_loader)
        total_steps = config.num_epochs * len(train_loader)
        
        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=warmup_steps
        )
        
        cosine_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps - warmup_steps,
            eta_min=1e-6
        )
        
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_steps]
        )
        
        # 损失函数
        self.criterion = CombinedLoss(
            bce_weight=config.bce_weight,
            dice_weight=config.dice_weight,
            focal_weight=config.focal_weight,
            boundary_weight=config.boundary_weight,
            ds_weight=config.ds_weight
        )
        
        # EMA
        self.ema = EMA(model, decay=config.ema_decay)
        
        # 训练状态
        self.best_f1 = 0.0
        self.best_auc = 0.0
        self.epochs_without_improvement = 0
        self.global_step = 0
        
        self.history = {
            'train_loss': [], 'val_loss': [],
            'val_f1': [], 'val_auc': [], 'val_iou': [],
            'learning_rate': [], 'gate_weights': []
        }
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """训练一个epoch"""
        self.model.train()
        
        total_loss = 0.0
        loss_components = {'bce': 0, 'dice': 0, 'focal': 0, 'boundary': 0, 'ds': 0}
        gate_weights_sum = np.zeros(3)
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1} [Train]')
        
        for batch in pbar:
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            self.optimizer.zero_grad()
            
            outputs = self.model(images)
            losses = self.criterion(outputs, masks)
            
            losses['total'].backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad],
                max_norm=1.0
            )
            
            self.optimizer.step()
            self.scheduler.step()
            self.ema.update()
            
            # 记录
            total_loss += losses['total'].item()
            for k in loss_components:
                if k in losses:
                    loss_components[k] += losses[k].item()
            
            gate_weights_sum += outputs['gates'].detach().cpu().numpy().mean(axis=0)
            num_batches += 1
            self.global_step += 1
            
            pbar.set_postfix({
                'loss': f"{losses['total'].item():.4f}",
                'lr': f"{self.scheduler.get_last_lr()[0]:.2e}"
            })
        
        return {
            'loss': total_loss / num_batches,
            **{k: v / num_batches for k, v in loss_components.items()},
            'gate_weights': gate_weights_sum / num_batches
        }
    
    @torch.no_grad()
    def validate(self, epoch: int, use_ema: bool = True, compute_full_metrics: bool = False) -> Dict[str, float]:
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
            
            all_preds.append(outputs['mask'].cpu().numpy())
            all_targets.append(masks.cpu().numpy())
        
        if use_ema:
            self.ema.restore()
        
        all_preds = np.concatenate(all_preds, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)
        
        metrics = {'loss': total_loss / num_batches}
        
        # 每5个epoch计算完整指标（不采样）
        if compute_full_metrics:
            threshold = find_optimal_threshold(all_preds, all_targets, max_samples=None)
            metrics.update(compute_metrics(all_preds, all_targets, threshold))
            metrics['auc'] = compute_auc(all_preds, all_targets, max_samples=None)
            metrics['threshold'] = threshold
        else:
            # 其他epoch只返回loss
            metrics['f1'] = 0.0
            metrics['auc'] = 0.0
            metrics['iou'] = 0.0
            metrics['threshold'] = 0.5
        
        return metrics
    
    def train(self) -> Dict:
        """完整训练"""
        num_epochs = self.config.num_epochs
        
        print("\n" + "=" * 70)
        print("F2.0 DINOv3 篡改定位模型训练")
        print(f"训练集: {len(self.train_loader.dataset)} | 验证集: {len(self.val_loader.dataset)}")
        print(f"Epochs: {num_epochs} | Batch: {self.config.batch_size}")
        print(f"学习率: {self.config.learning_rate} | EMA: {self.config.ema_decay}")
        print("=" * 70 + "\n")
        
        start_time = time.time()
        
        for epoch in range(num_epochs):
            epoch_start = time.time()
            
            # 训练
            train_metrics = self.train_epoch(epoch)
            
            # 每5个epoch计算完整指标
            compute_full = (epoch + 1) % 5 == 0 or epoch == 0
            val_metrics = self.validate(epoch, use_ema=True, compute_full_metrics=compute_full)
            
            epoch_time = time.time() - epoch_start
            current_lr = self.scheduler.get_last_lr()[0]
            
            # 记录
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_f1'].append(val_metrics['f1'])
            self.history['val_auc'].append(val_metrics['auc'])
            self.history['val_iou'].append(val_metrics['iou'])
            self.history['learning_rate'].append(current_lr)
            self.history['gate_weights'].append(train_metrics['gate_weights'].tolist())
            
            # 最佳模型（只在计算完整指标时更新）
            is_best = False
            if compute_full and val_metrics['f1'] > self.best_f1:
                is_best = True
                self.best_f1 = val_metrics['f1']
                self.best_auc = val_metrics['auc']
                self.epochs_without_improvement = 0
                self.save_checkpoint('best_model.pth', epoch, val_metrics)
            elif compute_full:
                self.epochs_without_improvement += 1
            
            # 打印
            gate_str = f"[B:{train_metrics['gate_weights'][0]:.2f}, S:{train_metrics['gate_weights'][1]:.2f}, F:{train_metrics['gate_weights'][2]:.2f}]"
            best_mark = " *BEST*" if is_best else ""
            
            if compute_full:
                print(f"Epoch {epoch+1:3d}/{num_epochs} ({epoch_time:.0f}s) | "
                      f"Loss: {train_metrics['loss']:.4f}/{val_metrics['loss']:.4f} | "
                      f"F1: {val_metrics['f1']:.4f} | AUC: {val_metrics['auc']:.4f} | "
                      f"IoU: {val_metrics['iou']:.4f} | {gate_str}{best_mark}")
            else:
                print(f"Epoch {epoch+1:3d}/{num_epochs} ({epoch_time:.0f}s) | "
                      f"Loss: {train_metrics['loss']:.4f}/{val_metrics['loss']:.4f} | {gate_str}")
            
            # 定期保存
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(f'checkpoint_{epoch+1}.pth', epoch, val_metrics)
            
            # 早停
            if self.epochs_without_improvement >= self.config.early_stopping_patience:
                print(f"\n早停: {self.config.early_stopping_patience} epochs无提升")
                break
        
        total_time = time.time() - start_time
        
        print("\n" + "=" * 70)
        print(f"训练完成! 时间: {total_time/60:.1f}分钟")
        print(f"最佳 F1: {self.best_f1:.4f} | AUC: {self.best_auc:.4f}")
        print("=" * 70)
        
        self.save_checkpoint('final_model.pth', num_epochs - 1, val_metrics)
        save_results(self.history, os.path.join(self.output_dir, 'history.json'))
        
        return self.history
    
    def save_checkpoint(self, filename: str, epoch: int, metrics: Dict):
        """保存检查点"""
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
        
        torch.save(checkpoint, os.path.join(self.output_dir, filename))
        self.ema.restore()
    
    def load_checkpoint(self, path: str):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_f1 = checkpoint.get('best_f1', 0)
        self.best_auc = checkpoint.get('best_auc', 0)
        print(f"加载: {path}, Best F1: {self.best_f1:.4f}")


def main():
    parser = argparse.ArgumentParser(description='F2.0 DINOv3 篡改定位训练')
    
    # 数据
    parser.add_argument('--train_dir', type=str, default='../casia2')
    parser.add_argument('--val_dir', type=str, default='../casia1')
    parser.add_argument('--output_dir', type=str, default='outputs')
    
    # 模型
    parser.add_argument('--backbone', type=str, default='timm/vit_base_patch16_dinov3.lvd1689m')
    parser.add_argument('--img_size', type=int, default=448)
    parser.add_argument('--freeze_backbone', type=bool, default=True)
    
    # 训练
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--warmup_epochs', type=int, default=5)
    
    # 其他
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--resume', type=str, default=None)
    
    args = parser.parse_args()
    
    set_seed(args.seed)
    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f"设备: {device}")
    
    # 配置
    model_config = ModelConfig(
        backbone_name=args.backbone,
        img_size=args.img_size,
        freeze_backbone=args.freeze_backbone
    )
    
    training_config = TrainingConfig(
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        num_epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        early_stopping_patience=args.patience
    )
    
    os.makedirs(args.output_dir, exist_ok=True)
    save_config({
        'model': asdict(model_config),
        'training': asdict(training_config)
    }, os.path.join(args.output_dir, 'config.json'))
    
    # 数据
    print("\n加载数据...")
    train_loader, val_loader = create_dataloaders(
        args.train_dir, args.val_dir,
        args.batch_size, args.img_size,
        args.num_workers
    )
    
    # 模型
    print("\n创建模型...")
    model = DINOv3ForgeryDetector(
        backbone_name=args.backbone,
        img_size=args.img_size,
        freeze_backbone=args.freeze_backbone
    )
    
    total, trainable = count_parameters(model)
    print(f"总参数: {total:,} | 可训练: {trainable:,}")
    
    # 训练
    trainer = Trainer(
        model, train_loader, val_loader,
        training_config, device, args.output_dir
    )
    
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    trainer.train()


if __name__ == '__main__':
    main()
