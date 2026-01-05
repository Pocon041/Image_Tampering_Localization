"""
训练模块 V1.2.2 - 支持边界检测 + SRM噪声分支 + 对比学习 + 自适应损失 + Lion优化器
优化：困难样本挖掘 + ReduceLROnPlateau 动态学习率 + Boundary Loss 初始权重增强
"""
# export HF_ENDPOINT=https://hf-mirror.com
import os
import sys
import time
import math
import numpy as np
from typing import Dict, Optional, Tuple
from dataclasses import asdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# 添加父目录到路径以导入utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import DINOv3ForgeryDetectorV2, CombinedLossWithBoundary
from utils import (
    ModelConfig, TrainingConfig,
    create_dataloaders, save_config, save_results,
    compute_f1_score, compute_auc_score
)


# ==================== Lion 优化器 ====================

class Lion(torch.optim.Optimizer):
    """
    Lion优化器 - 比Adam更高效的优化器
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
            # Warmup阶段：线性增加
            return self.base_lr * (self.current_epoch + 1) / self.warmup_epochs
        else:
            # Cosine Annealing阶段
            progress = (self.current_epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))
    
    def state_dict(self):
        return {'current_epoch': self.current_epoch}
    
    def load_state_dict(self, state_dict):
        self.current_epoch = state_dict['current_epoch']


class TrainerV2:
    """模型训练器 V1.1（边界分支 + 噪声分支 + 对比学习 + 自适应损失 + Lion优化器 + Warmup Cosine）"""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig,
        device: str = 'cuda',
        checkpoint_dir: str = '.',
        warmup_epochs: int = 5,
        auto_resume: bool = True
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.warmup_epochs = warmup_epochs
        
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # V2.3: 自适应损失函数（启用 Two-Stage 多任务训练）
        self.criterion = CombinedLossWithBoundary(
            adaptive=True,
            use_adaptive_focal=True,
            use_hausdorff=True,
            two_stage=True  # V2.3: 启用 Two-Stage 训练（6个loss）
        ).to(device)
        
        # V2.9.1 改进：LLRD (Layer-wise Learning Rate Decay)
        # 核心逻辑：给不同的模块不同的学习率
        # - 新模块（BayarConv, LocalFreq, HighResTexture）：高学习率（快速适配）
        # - DINOv3 Backbone：低学习率（保持预训练知识）
        
        # 基础学习率（Lion需要更小的学习率）
        self.base_lr = config.learning_rate * 0.3
        
        # 分离 backbone 和其他参数
        backbone_params = list(model.backbone.parameters())
        backbone_param_ids = set(map(id, backbone_params))
        
        # 新模块参数（除 backbone 外的所有参数）
        new_module_params = [p for p in model.parameters() 
                             if p.requires_grad and id(p) not in backbone_param_ids]
        
        # 损失函数的自适应权重
        criterion_params = list(self.criterion.parameters())
        
        # V2.9.1: 使用 LLRD 的 Lion 优化器
        self.optimizer = Lion([
            {'params': new_module_params, 'lr': self.base_lr},                    # 新模块：2e-4 * 0.3
            {'params': backbone_params, 'lr': self.base_lr * 0.1},                # DINOv3：2e-5 * 0.3
            {'params': criterion_params, 'lr': self.base_lr}                      # 损失权重：正常学习率
        ], betas=(0.9, 0.99), weight_decay=3e-4)
        
        # Warmup + Cosine Annealing 学习率调度
        self.scheduler = WarmupCosineScheduler(
            self.optimizer,
            warmup_epochs=warmup_epochs,
            total_epochs=config.num_epochs,
            min_lr=1e-6,
            base_lr=self.base_lr
        )
        
        # ReduceLROnPlateau 动态学习率调整（基于F1分数）
        self.plateau_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, 
            mode='max',           # F1越高越好
            factor=0.5,           # 学习率减半
            patience=5,           # 5个epoch无提升则降低学习率
            min_lr=1e-7
        )
        
        self.best_val_loss = float('inf')
        self.best_auc = 0.0
        self.epochs_without_improvement = 0
        self.start_epoch = 0  # 用于恢复训练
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
    
    def train_epoch(self, epoch: int, num_epochs: int) -> Tuple[float, float, float, dict]:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        total_boundary_loss = 0.0
        total_contrastive_loss = 0.0
        last_weights = {}
        
        pbar = tqdm(self.train_loader, 
                    desc=f'Epoch {epoch+1}/{num_epochs} [Train]',
                    dynamic_ncols=True)
        
        for batch in pbar:
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            # 困难样本挖掘：检测极端篡改比例样本
            mask_ratio = masks.view(masks.shape[0], -1).mean(dim=1)
            hard_sample_weight = torch.ones(masks.shape[0], device=self.device)
            # 篡改区域<5%或>95%的样本增加权重
            hard_mask = (mask_ratio < 0.05) | (mask_ratio > 0.95)
            hard_sample_weight[hard_mask] = 1.5
            
            self.optimizer.zero_grad()
            # V2.9.2: 模型返回 6 个值（final_mask, coarse_mask, fine_boundary, proj_feat, semantic_feat, trace_feat）
            final_mask, coarse_mask, fine_boundary, proj_feat, semantic_feat, trace_feat = self.model(images)
            # V2.9.2: Loss 函数接收额外的 semantic_feat 和 trace_feat（用于去相关损失）
            loss, loss_dict = self.criterion(
                final_mask, fine_boundary, proj_feat, masks,
                coarse_mask=coarse_mask, fine_boundary=fine_boundary,
                semantic_feat=semantic_feat, trace_feat=trace_feat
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
        
        n = len(self.train_loader)
        return total_loss / n, total_boundary_loss / n, total_contrastive_loss / n, last_weights
    
    @torch.no_grad()
    def validate(self, epoch: int, num_epochs: int, compute_metrics: bool = False) -> Tuple[float, float, float, float, float]:
        """验证"""
        self.model.eval()
        total_loss = 0.0
        total_boundary_loss = 0.0
        total_contrastive_loss = 0.0
        
        all_preds = [] if compute_metrics else None
        all_targets = [] if compute_metrics else None
        
        pbar = tqdm(self.val_loader, 
                    desc=f'Epoch {epoch+1}/{num_epochs} [Val]  ',
                    dynamic_ncols=True)
        
        for batch in pbar:
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            # V2.9.2: 模型返回 6 个值
            final_mask, coarse_mask, fine_boundary, proj_feat, semantic_feat, trace_feat = self.model(images)
            # V2.9.2: Loss 函数接收额外参数
            loss, loss_dict = self.criterion(
                final_mask, fine_boundary, proj_feat, masks,
                coarse_mask=coarse_mask, fine_boundary=fine_boundary
            )
            
            total_loss += loss_dict['total']
            total_boundary_loss += loss_dict['boundary']
            total_contrastive_loss += loss_dict['contrastive']
            
            if compute_metrics:
                b = final_mask.shape[0]
                for i in range(b):
                    pred_flat = final_mask[i].cpu().numpy().flatten()
                    target_flat = masks[i].cpu().numpy().flatten()
                    if len(pred_flat) > 5000:
                        idx = np.random.choice(len(pred_flat), 5000, replace=False)
                        pred_flat = pred_flat[idx]
                        target_flat = target_flat[idx]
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
            # 使用固定阈值0.5计算F1（更稳定）
            val_f1, _, _ = compute_f1_score(preds, targets, threshold=0.5)
        else:
            val_auc = -1
            val_f1 = -1
        
        return val_loss, val_boundary_loss, val_contrastive_loss, val_auc, val_f1
    
    def train(self, num_epochs: Optional[int] = None, metric_interval: int = 3) -> Dict:
        if num_epochs is None:
            num_epochs = self.config.num_epochs
        
        print(f"\n{'='*70}")
        print(f"V1.1 训练（边界检测 + SRM噪声 + 对比学习 + 自适应损失 + Lion + Warmup Cosine）")
        print(f"训练集: {len(self.train_loader.dataset)} | 验证集: {len(self.val_loader.dataset)} | Epochs: {num_epochs}")
        print(f"每 {metric_interval} 个epoch计算F1/AUC | Warmup: {self.scheduler.warmup_epochs} epochs")
        if self.start_epoch > 0:
            print(f"从 Epoch {self.start_epoch + 1} 恢复训练 | 最佳AUC: {self.best_auc:.4f}")
        print(f"{'='*70}")
        
        start_time = time.time()
        
        for epoch in range(self.start_epoch, num_epochs):
            epoch_start = time.time()
            
            # 更新学习率（在epoch开始时）
            self.scheduler.step(epoch)
            current_lr = self.optimizer.param_groups[0]['lr']
            
            compute_metrics = (epoch + 1) % metric_interval == 0 or epoch == num_epochs - 1
            
            train_loss, train_boundary, train_contrastive, adaptive_weights = self.train_epoch(epoch, num_epochs)
            val_loss, val_boundary, val_contrastive, val_auc, val_f1 = self.validate(epoch, num_epochs, compute_metrics)
            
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
                # ReduceLROnPlateau 基于F1分数调整学习率
                self.plateau_scheduler.step(val_f1)
                
                is_best = val_auc > self.best_auc
                best_mark = " ★" if is_best else ""
                print(f"Epoch {epoch+1}/{num_epochs} ({epoch_time:.0f}s) | "
                      f"Loss: {train_loss:.4f}/{val_loss:.4f} | "
                      f"AUC: {val_auc:.4f} | F1: {val_f1:.4f} | "
                      f"LR: {current_lr:.6f}{weights_str}{best_mark}")
                
                if is_best:
                    self.best_auc = val_auc
                    self.best_val_loss = val_loss
                    self.epochs_without_improvement = 0
                    self.save_checkpoint(os.path.join(self.checkpoint_dir, 'best_model_v1.2.2.pth'))
            else:
                print(f"Epoch {epoch+1}/{num_epochs} ({epoch_time:.0f}s) | "
                      f"Loss: {train_loss:.4f}/{val_loss:.4f} | "
                      f"LR: {current_lr:.6f}{weights_str}")
            
            if val_loss < self.best_val_loss * 0.999:
                self.epochs_without_improvement = 0
                if not compute_metrics:
                    self.best_val_loss = val_loss
                    self.save_checkpoint(os.path.join(self.checkpoint_dir, 'best_model_v1.1.pth'))
            else:
                self.epochs_without_improvement += 1
            
            # 每个epoch保存最新checkpoint用于恢复
            self.save_checkpoint(
                os.path.join(self.checkpoint_dir, 'latest_checkpoint_v1.1.pth'),
                epoch=epoch
            )
            
            if self.epochs_without_improvement >= self.config.early_stopping_patience:
                print(f"\n早停触发，{self.config.early_stopping_patience} 个epoch无改善")
                break
        
        total_time = time.time() - start_time
        print(f"{'='*70}")
        print(f"训练完成！总时间: {total_time/60:.1f}分钟 | 最佳AUC: {self.best_auc:.4f}")
        print(f"{'='*70}")
        
        return self.history
    
    def save_checkpoint(self, path: str, epoch: Optional[int] = None):
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'criterion_state_dict': self.criterion.state_dict(),  # 保存自适应权重
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'best_auc': self.best_auc,
            'epochs_without_improvement': self.epochs_without_improvement,
            'history': self.history
        }
        # 如果指定了epoch，保存当前epoch用于恢复
        if epoch is not None:
            checkpoint['epoch'] = epoch
        torch.save(checkpoint, path)
    
    def load_checkpoint(self, path: str):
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
        # 恢复epoch
        if 'epoch' in checkpoint:
            self.start_epoch = checkpoint['epoch'] + 1  # 从下一个epoch开始
        return checkpoint
    
    def _auto_resume(self):
        """自动检测并从最新checkpoint恢复训练"""
        latest_path = os.path.join(self.checkpoint_dir, 'latest_checkpoint_v1.1.pth')
        if os.path.exists(latest_path):
            print(f"\n{'='*70}")
            print(f"检测到checkpoint: {latest_path}")
            try:
                checkpoint = self.load_checkpoint(latest_path)
                print(f"✓ 成功恢复训练状态")
                print(f"  - 已完成 Epoch: {self.start_epoch}")
                print(f"  - 最佳 AUC: {self.best_auc:.4f}")
                print(f"  - 最佳 Loss: {self.best_val_loss:.4f}")
                print(f"{'='*70}")
            except Exception as e:
                print(f"✗ 恢复checkpoint失败: {e}")
                print("将从头开始训练")
                print(f"{'='*70}")
                self.start_epoch = 0
        else:
            print("未检测到checkpoint，从头开始训练")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='训练图像篡改定位模型 V1.2.2')
    parser.add_argument('--train_dir', type=str, default='../casia2', help='训练数据目录')
    parser.add_argument('--val_dir', type=str, default='../casia1', help='验证数据目录')
    parser.add_argument('--batch_size', type=int, default=8, help='批次大小')
    parser.add_argument('--epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    parser.add_argument('--device', type=str, default='cuda', help='设备')
    parser.add_argument('--checkpoint_dir', type=str, default='.', help='检查点目录')
    parser.add_argument('--metric_interval', type=int, default=2, help='计算F1/AUC的间隔epoch数 (V1.2.2默认2)')
    parser.add_argument('--warmup_epochs', type=int, default=5, help='Warmup轮数')
    parser.add_argument('--no_resume', action='store_true', help='禁用自动恢复，强制从头训练')
    
    args = parser.parse_args()
    
    model_config = ModelConfig()
    training_config = TrainingConfig(
        batch_size=args.batch_size,
        learning_rate=args.lr,
        num_epochs=args.epochs
    )
    
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    config_dict = {
        'model': asdict(model_config),
        'training': asdict(training_config),
        'version': '1.1'
    }
    save_config(config_dict, os.path.join(args.checkpoint_dir, 'config_v1.1.json'))
    
    print("加载数据集...")
    train_loader, val_loader = create_dataloaders(
        train_dir=args.train_dir,
        test_dir=args.val_dir,
        batch_size=args.batch_size,
        img_size=model_config.img_size
    )
    
    print("创建模型 V1.1（边界检测 + SRM噪声 + 对比学习 + 自适应损失 + Lion优化器）...")
    device = args.device if torch.cuda.is_available() else 'cpu'
    model = DINOv3ForgeryDetectorV2(
        backbone_name=model_config.backbone_name,
        img_size=model_config.img_size,
        freeze_backbone=model_config.freeze_backbone
    )
    
    trainer = TrainerV2(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=training_config,
        device=device,
        checkpoint_dir=args.checkpoint_dir,
        warmup_epochs=args.warmup_epochs,
        auto_resume=not args.no_resume  # 默认自动恢复，除非指定--no_resume
    )
    
    history = trainer.train(metric_interval=args.metric_interval)
    
    save_results(history, os.path.join(args.checkpoint_dir, 'training_history_v1.1.json'))


if __name__ == '__main__':
    main()
