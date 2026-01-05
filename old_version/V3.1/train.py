"""
训练模块 - 优化版
支持配置文件、AdamW/Lion 优化器切换、自动恢复训练
"""

import os
import sys
import time
import math
import numpy as np
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import ForgeryDetector, CombinedLossWithBoundary
from utils import (
    load_config, save_config, save_results,
    create_dataloaders,
    compute_f1_score, compute_auc_score
)


# ==================== Lion 优化器（可选）====================

class Lion(torch.optim.Optimizer):
    """
    Lion 优化器
    论文: Symbolic Discovery of Optimization Algorithms (Google, 2023)
    """
    
    def __init__(self, params, lr: float = 1e-4, betas: Tuple[float, float] = (0.9, 0.99), 
                 weight_decay: float = 0.0):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)
    
    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError('Lion does not support sparse gradients')
                
                state = self.state[p]
                
                if len(state) == 0:
                    state['exp_avg'] = torch.zeros_like(p)
                
                exp_avg = state['exp_avg']
                beta1, beta2 = group['betas']
                
                if group['weight_decay'] != 0:
                    p.data.mul_(1 - group['lr'] * group['weight_decay'])
                
                update = exp_avg * beta1 + grad * (1 - beta1)
                p.add_(torch.sign(update), alpha=-group['lr'])
                exp_avg.mul_(beta2).add_(grad, alpha=1 - beta2)
        
        return loss


# ==================== Warmup + Cosine Annealing 学习率调度 ====================

class WarmupCosineScheduler:
    """Warmup + Cosine Annealing 学习率调度器"""
    
    def __init__(
        self, 
        optimizer, 
        warmup_epochs: int = 5,
        total_epochs: int = 50,
        min_lr: float = 1e-6,
        base_lr: float = 3e-5
    ):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.base_lr = base_lr
        self.current_epoch = 0
    
    def step(self, epoch: Optional[int] = None):
        if epoch is not None:
            self.current_epoch = epoch
        else:
            self.current_epoch += 1
        
        lr = self.get_lr()
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
    
    def get_lr(self) -> float:
        if self.current_epoch < self.warmup_epochs:
            # Warmup 阶段
            return self.base_lr * (self.current_epoch + 1) / self.warmup_epochs
        else:
            # Cosine Annealing 阶段
            progress = (self.current_epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))
    
    def state_dict(self):
        return {'current_epoch': self.current_epoch}
    
    def load_state_dict(self, state_dict):
        self.current_epoch = state_dict['current_epoch']


# ==================== 训练器 ====================

class Trainer:
    """模型训练器"""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: dict,
        device: str = 'cuda',
        auto_resume: bool = True
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        
        # 从配置中提取参数
        train_cfg = config['training']
        loss_cfg = config['loss']
        output_cfg = config['output']
        
        self.num_epochs = int(train_cfg['num_epochs'])
        self.batch_size = int(train_cfg['batch_size'])
        self.learning_rate = float(train_cfg['learning_rate'])
        self.weight_decay = float(train_cfg['weight_decay'])
        self.early_stopping_patience = int(train_cfg['early_stopping_patience'])
        self.warmup_epochs = int(train_cfg['warmup_epochs'])
        self.min_lr = float(train_cfg['min_lr'])
        self.metric_interval = int(train_cfg['metric_interval'])
        self.optimizer_type = str(train_cfg.get('optimizer', 'adamw'))
        
        self.checkpoint_dir = output_cfg['checkpoint_dir']
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        # 损失函数
        self.criterion = CombinedLossWithBoundary(
            adaptive=loss_cfg['adaptive'],
            use_adaptive_focal=loss_cfg['use_adaptive_focal'],
            use_hausdorff=loss_cfg['use_hausdorff'],
            two_stage=loss_cfg['two_stage']
        ).to(device)
        
        # 收集可训练参数
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        trainable_params += list(self.criterion.parameters())
        
        # 选择优化器
        if self.optimizer_type == 'lion':
            self.base_lr = self.learning_rate * 0.3
            self.optimizer = Lion(
                trainable_params, 
                lr=self.base_lr,
                betas=(0.9, 0.99),
                weight_decay=self.weight_decay
            )
            print(f"使用 Lion 优化器，学习率调整为: {self.base_lr}")
        else:
            self.base_lr = self.learning_rate
            self.optimizer = torch.optim.AdamW(
                trainable_params,
                lr=self.base_lr,
                weight_decay=self.weight_decay,
                betas=(0.9, 0.999)
            )
            print(f"使用 AdamW 优化器，学习率: {self.base_lr}")
        
        # 学习率调度
        self.scheduler = WarmupCosineScheduler(
            self.optimizer,
            warmup_epochs=self.warmup_epochs,
            total_epochs=self.num_epochs,
            min_lr=self.min_lr,
            base_lr=self.base_lr
        )
        
        # ReduceLROnPlateau 动态学习率调整
        self.plateau_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, 
            mode='max',
            factor=0.5,
            patience=5,
            min_lr=1e-7
        )
        
        self.best_val_loss = float('inf')
        self.best_auc = 0.0
        self.epochs_without_improvement = 0
        self.start_epoch = 0
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_auc': [],
            'val_f1': [],
            'boundary_loss': [],
            'contrastive_loss': [],
            'learning_rate': [],
            'adaptive_weights': []
        }
        
        # 自动检测并恢复训练
        if auto_resume:
            self._auto_resume()
    
    def train_epoch(self, epoch: int) -> Tuple[float, float, float, dict]:
        """训练一个 epoch"""
        self.model.train()
        total_loss = 0.0
        total_boundary_loss = 0.0
        total_contrastive_loss = 0.0
        last_weights = {}
        
        pbar = tqdm(self.train_loader, 
                    desc=f'Epoch {epoch+1}/{self.num_epochs} [Train]',
                    dynamic_ncols=True)
        
        for batch in pbar:
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            # 困难样本挖掘
            mask_ratio = masks.view(masks.shape[0], -1).mean(dim=1)
            hard_sample_weight = torch.ones(masks.shape[0], device=self.device)
            hard_mask = (mask_ratio < 0.05) | (mask_ratio > 0.95)
            hard_sample_weight[hard_mask] = 1.5
            
            self.optimizer.zero_grad()
            final_mask, coarse_mask, fine_boundary, proj_feat = self.model(images)
            loss, loss_dict = self.criterion(
                final_mask, fine_boundary, proj_feat, masks,
                coarse_mask=coarse_mask
            )
            
            # 应用困难样本权重
            if hard_mask.any():
                loss = loss * hard_sample_weight.mean()
            
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss_dict['total']
            total_boundary_loss += loss_dict['boundary']
            total_contrastive_loss += loss_dict['contrastive']
            
            # 记录自适应权重
            if 'w_focal' in loss_dict:
                last_weights = {
                    'w_focal': loss_dict['w_focal'],
                    'w_dice': loss_dict['w_dice'],
                    'w_boundary': loss_dict['w_boundary'],
                    'w_contrastive': loss_dict['w_contrastive']
                }
            
            pbar.set_postfix({'loss': f"{loss_dict['total']:.4f}"})
        
        n = len(self.train_loader)
        return total_loss / n, total_boundary_loss / n, total_contrastive_loss / n, last_weights
    
    @torch.no_grad()
    def validate(self, epoch: int, compute_metrics: bool = False) -> Tuple[float, float, float, float, float]:
        """验证"""
        self.model.eval()
        total_loss = 0.0
        total_boundary_loss = 0.0
        total_contrastive_loss = 0.0
        
        all_preds = [] if compute_metrics else None
        all_targets = [] if compute_metrics else None
        
        pbar = tqdm(self.val_loader, 
                    desc=f'Epoch {epoch+1}/{self.num_epochs} [Val]  ',
                    dynamic_ncols=True)
        
        for batch in pbar:
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            final_mask, coarse_mask, fine_boundary, proj_feat = self.model(images)
            loss, loss_dict = self.criterion(
                final_mask, fine_boundary, proj_feat, masks,
                coarse_mask=coarse_mask
            )
            
            total_loss += loss_dict['total']
            total_boundary_loss += loss_dict['boundary']
            total_contrastive_loss += loss_dict['contrastive']
            
            if compute_metrics:
                b = final_mask.shape[0]
                for i in range(b):
                    pred_flat = final_mask[i].cpu().numpy().flatten()
                    target_flat = masks[i].cpu().numpy().flatten()
                    # 删除采样：使用全量像素计算，确保小篡改区域不被漏掉
                    all_preds.append(pred_flat)
                    all_targets.append(target_flat)
        
        n = len(self.val_loader)
        val_loss = total_loss / n
        val_boundary_loss = total_boundary_loss / n
        val_contrastive_loss = total_contrastive_loss / n
        
        if compute_metrics and all_preds:
            preds = np.concatenate(all_preds)
            targets = np.concatenate(all_targets)
            try:
                val_auc = compute_auc_score(preds, targets)
            except:
                val_auc = 0.5
            val_f1, _, _ = compute_f1_score(preds, targets, threshold=0.5)
        else:
            val_auc = -1
            val_f1 = -1
        
        return val_loss, val_boundary_loss, val_contrastive_loss, val_auc, val_f1
    
    def train(self) -> Dict:
        """训练主循环"""
        print(f"\n{'='*70}")
        print(f"开始训练 | 优化器: {self.optimizer_type.upper()}")
        print(f"训练集: {len(self.train_loader.dataset)} | 验证集: {len(self.val_loader.dataset)} | Epochs: {self.num_epochs}")
        print(f"每 {self.metric_interval} 个 epoch 计算 F1/AUC | Warmup: {self.warmup_epochs} epochs")
        if self.start_epoch > 0:
            print(f"从 Epoch {self.start_epoch + 1} 恢复训练 | 最佳 AUC: {self.best_auc:.4f}")
        print(f"{'='*70}")
        
        start_time = time.time()
        
        for epoch in range(self.start_epoch, self.num_epochs):
            epoch_start = time.time()
            
            # 更新学习率
            self.scheduler.step(epoch)
            current_lr = self.optimizer.param_groups[0]['lr']
            
            compute_metrics = (epoch + 1) % self.metric_interval == 0 or epoch == self.num_epochs - 1
            
            train_loss, train_boundary, train_contrastive, adaptive_weights = self.train_epoch(epoch)
            val_loss, val_boundary, val_contrastive, val_auc, val_f1 = self.validate(epoch, compute_metrics)
            
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['boundary_loss'].append(val_boundary)
            self.history['contrastive_loss'].append(val_contrastive)
            self.history['val_auc'].append(val_auc if val_auc >= 0 else None)
            self.history['val_f1'].append(val_f1 if val_f1 >= 0 else None)
            self.history['learning_rate'].append(current_lr)
            self.history['adaptive_weights'].append(adaptive_weights)
            
            epoch_time = time.time() - epoch_start
            
            # 打印自适应权重信息
            weights_str = ""
            if adaptive_weights:
                weights_str = f" | W:[{adaptive_weights.get('w_focal', 0):.2f},{adaptive_weights.get('w_dice', 0):.2f},{adaptive_weights.get('w_boundary', 0):.2f},{adaptive_weights.get('w_contrastive', 0):.2f}]"
            
            if compute_metrics:
                # ReduceLROnPlateau 基于 F1 分数调整学习率
                self.plateau_scheduler.step(val_f1)
                
                is_best = val_auc > self.best_auc
                best_mark = " ★" if is_best else ""
                print(f"Epoch {epoch+1}/{self.num_epochs} ({epoch_time:.0f}s) | "
                      f"Loss: {train_loss:.4f}/{val_loss:.4f} | "
                      f"AUC: {val_auc:.4f} | F1: {val_f1:.4f} | "
                      f"LR: {current_lr:.6f}{weights_str}{best_mark}")
                
                if is_best:
                    self.best_auc = val_auc
                    self.best_val_loss = val_loss
                    self.epochs_without_improvement = 0
                    self.save_checkpoint(os.path.join(self.checkpoint_dir, 'best_model.pth'))
            else:
                print(f"Epoch {epoch+1}/{self.num_epochs} ({epoch_time:.0f}s) | "
                      f"Loss: {train_loss:.4f}/{val_loss:.4f} | "
                      f"LR: {current_lr:.6f}{weights_str}")
            
            if val_loss < self.best_val_loss * 0.999:
                self.epochs_without_improvement = 0
                if not compute_metrics:
                    self.best_val_loss = val_loss
                    self.save_checkpoint(os.path.join(self.checkpoint_dir, 'best_model.pth'))
            else:
                self.epochs_without_improvement += 1
            
            # 每个 epoch 保存最新 checkpoint
            self.save_checkpoint(
                os.path.join(self.checkpoint_dir, 'latest_checkpoint.pth'),
                epoch=epoch
            )
            
            if self.epochs_without_improvement >= self.early_stopping_patience:
                print(f"\n早停触发，{self.early_stopping_patience} 个 epoch 无改善")
                break
        
        total_time = time.time() - start_time
        print(f"{'='*70}")
        print(f"训练完成！总时间: {total_time/60:.1f}分钟 | 最佳 AUC: {self.best_auc:.4f}")
        print(f"{'='*70}")
        
        return self.history
    
    def save_checkpoint(self, path: str, epoch: Optional[int] = None):
        """保存 checkpoint"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'criterion_state_dict': self.criterion.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'best_auc': self.best_auc,
            'epochs_without_improvement': self.epochs_without_improvement,
            'history': self.history,
            'config': self.config
        }
        if epoch is not None:
            checkpoint['epoch'] = epoch
        torch.save(checkpoint, path)
    
    def load_checkpoint(self, path: str):
        """加载 checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        if 'criterion_state_dict' in checkpoint:
            self.criterion.load_state_dict(checkpoint['criterion_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_val_loss = checkpoint['best_val_loss']
        self.best_auc = checkpoint.get('best_auc', 0.0)
        self.epochs_without_improvement = checkpoint.get('epochs_without_improvement', 0)
        self.history = checkpoint['history']
        if 'epoch' in checkpoint:
            self.start_epoch = checkpoint['epoch'] + 1
        return checkpoint
    
    def _auto_resume(self):
        """自动检测并从最新 checkpoint 恢复训练"""
        latest_path = os.path.join(self.checkpoint_dir, 'latest_checkpoint.pth')
        if os.path.exists(latest_path):
            print(f"\n{'='*70}")
            print(f"检测到 checkpoint: {latest_path}")
            try:
                checkpoint = self.load_checkpoint(latest_path)
                print(f"✓ 成功恢复训练状态")
                print(f"  - 已完成 Epoch: {self.start_epoch}")
                print(f"  - 最佳 AUC: {self.best_auc:.4f}")
                print(f"  - 最佳 Loss: {self.best_val_loss:.4f}")
                print(f"{'='*70}")
            except Exception as e:
                print(f"✗ 恢复 checkpoint 失败: {e}")
                print("将从头开始训练")
                print(f"{'='*70}")
                self.start_epoch = 0
        else:
            print("未检测到 checkpoint，从头开始训练")


# ==================== 主函数 ====================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='训练图像篡改定位模型 - 优化版')
    parser.add_argument('--config', type=str, default='config.yaml', help='配置文件路径')
    parser.add_argument('--no_resume', action='store_true', help='禁用自动恢复，强制从头训练')
    parser.add_argument('--device', type=str, default='cuda', help='设备')
    
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 保存配置副本
    checkpoint_dir = config['output']['checkpoint_dir']
    os.makedirs(checkpoint_dir, exist_ok=True)
    save_config(config, os.path.join(checkpoint_dir, 'config.yaml'))
    
    print("加载数据集...")
    train_loader, val_loader = create_dataloaders(
        train_dir=config['data']['train_dir'],
        test_dir=config['data']['val_dir'],
        batch_size=config['training']['batch_size'],
        img_size=config['data']['img_size']
    )
    
    print("创建模型...")
    device = args.device if torch.cuda.is_available() else 'cpu'
    model = ForgeryDetector(
        backbone_name=config['model']['backbone_name'],
        img_size=config['data']['img_size'],
        freeze_backbone=config['model']['freeze_backbone'],
        use_texture=config['model']['use_texture'],
        use_dct=config['model']['use_dct'],
        use_multiscale_edge=config['model']['use_multiscale_edge'],
        use_cbp=config['model']['use_cbp']
    )
    
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
        auto_resume=not args.no_resume
    )
    
    history = trainer.train()
    
    # 保存训练历史
    save_results(history, os.path.join(checkpoint_dir, 'training_history.json'))
    print(f"\n训练历史已保存到: {checkpoint_dir}/training_history.json")


if __name__ == '__main__':
    main()
