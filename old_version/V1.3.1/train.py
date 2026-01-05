"""
训练脚本 V1.3 - SOTA级篡改定位训练
特性：Lion优化器、Warmup+Cosine、自动恢复、深度监督
"""

import os
import argparse
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
from tqdm import tqdm
import numpy as np
import time

from model import DINOv3ForgeryDetectorV3, CombinedLossV3
from utils import get_dataloaders, calculate_metrics, calculate_iou


# ==================== Lion优化器 ====================

class Lion(torch.optim.Optimizer):
    """Lion优化器 (Google 2023)"""
    
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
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
                state = self.state[p]
                
                if len(state) == 0:
                    state['exp_avg'] = torch.zeros_like(p)
                
                exp_avg = state['exp_avg']
                beta1, beta2 = group['betas']
                
                # Weight decay
                if group['weight_decay'] != 0:
                    p.data.mul_(1 - group['lr'] * group['weight_decay'])
                
                # Update
                update = exp_avg * beta1 + grad * (1 - beta1)
                p.add_(torch.sign(update), alpha=-group['lr'])
                
                # EMA
                exp_avg.mul_(beta2).add_(grad, alpha=1 - beta2)
        
        return loss


# ==================== 学习率调度 ====================

def get_scheduler(optimizer, num_epochs: int, warmup_epochs: int = 5, min_lr: float = 1e-6):
    """Warmup + Cosine Annealing"""
    
    def warmup_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        return 1.0
    
    warmup_scheduler = LambdaLR(optimizer, lr_lambda=warmup_lambda)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs - warmup_epochs, eta_min=min_lr)
    
    return warmup_scheduler, cosine_scheduler, warmup_epochs


# ==================== 训练函数 ====================

def train_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    total_loss = 0
    
    pbar = tqdm(loader, desc=f'Epoch {epoch} [Train]', dynamic_ncols=True)
    
    for imgs, elas, masks in pbar:
        imgs = imgs.to(device)
        elas = elas.to(device)
        masks = masks.to(device)
        
        optimizer.zero_grad()
        outputs = model(imgs, elas)
        loss, _ = criterion(outputs, masks)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(loader)


def validate(model, loader, criterion, device, epoch, calc_metrics: bool = True):
    model.eval()
    total_loss = 0
    all_preds, all_targets = [], []
    
    pbar = tqdm(loader, desc=f'Epoch {epoch} [Val]  ', dynamic_ncols=True)
    
    with torch.no_grad():
        for imgs, elas, masks in pbar:
            imgs = imgs.to(device)
            elas = elas.to(device)
            masks = masks.to(device)
            
            outputs = model(imgs, elas)
            loss, _ = criterion(outputs, masks)
            total_loss += loss.item()
            
            if calc_metrics:
                all_preds.append(outputs['mask'].cpu())
                all_targets.append(masks.cpu())
    
    avg_loss = total_loss / len(loader)
    
    if calc_metrics and all_preds:
        preds = torch.cat(all_preds, dim=0)
        targets = torch.cat(all_targets, dim=0)
        f1, auc = calculate_metrics(preds, targets)
        iou = calculate_iou(preds, targets)
        return avg_loss, f1, auc, iou
    
    return avg_loss, 0, 0, 0


# ==================== 主函数 ====================

def main():
    parser = argparse.ArgumentParser(description='V1.3 SOTA篡改定位训练')
    parser.add_argument('--train_dir', type=str, default='../casia2')
    parser.add_argument('--val_dir', type=str, default='../casia1')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--warmup_epochs', type=int, default=5)
    parser.add_argument('--img_size', type=int, default=448)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--metric_interval', type=int, default=3)
    parser.add_argument('--no_resume', action='store_true')
    parser.add_argument('--no_ela', action='store_true')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")
    
    # 数据
    print("加载数据集...")
    train_loader, val_loader = get_dataloaders(
        args.train_dir, args.val_dir,
        img_size=args.img_size, batch_size=args.batch_size,
        num_workers=args.num_workers, use_ela=not args.no_ela
    )
    
    # 模型
    print("创建模型 V1.3 (ELA + ASPP + 深度监督)...")
    model = DINOv3ForgeryDetectorV3(img_size=args.img_size, freeze_backbone=True)
    model = model.to(device)
    
    # 损失
    criterion = CombinedLossV3(adaptive=True).to(device)
    
    # 优化器 (Lion, lr * 0.3)
    optimizer = Lion(
        [p for p in model.parameters() if p.requires_grad] + list(criterion.parameters()),
        lr=args.lr * 0.3, weight_decay=0.01
    )
    
    # 调度器
    warmup_sched, cosine_sched, warmup_epochs = get_scheduler(
        optimizer, args.epochs, args.warmup_epochs
    )
    
    # 恢复训练
    start_epoch = 0
    best_auc = 0
    history = {'train_loss': [], 'val_loss': [], 'f1': [], 'auc': [], 'iou': []}
    checkpoint_path = './latest_checkpoint_v1.3.pth'
    
    if not args.no_resume and os.path.exists(checkpoint_path):
        print(f"恢复训练: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        criterion.load_state_dict(ckpt['criterion'])
        start_epoch = ckpt['epoch'] + 1
        best_auc = ckpt.get('best_auc', 0)
        history = ckpt.get('history', history)
        print(f"从 epoch {start_epoch} 继续, best_auc={best_auc:.4f}")

    # 训练循环
    print(f"\n开始训练 (epochs={args.epochs}, batch={args.batch_size}, lr={args.lr})")
    
    for epoch in range(start_epoch, args.epochs):
        start_time = time.time()
        
        # 训练
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, epoch + 1)
        
        # 学习率调度
        if epoch < warmup_epochs:
            warmup_sched.step()
        else:
            cosine_sched.step()
        
        current_lr = optimizer.param_groups[0]['lr']
        
        # 验证
        calc_metrics = (epoch + 1) % args.metric_interval == 0 or epoch == args.epochs - 1
        val_loss, f1, auc, iou = validate(model, val_loader, criterion, device, epoch + 1, calc_metrics)
        
        elapsed = time.time() - start_time
        
        # 记录
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        if calc_metrics:
            history['f1'].append(f1)
            history['auc'].append(auc)
            history['iou'].append(iou)
        
        # 获取权重
        weights = []
        if hasattr(criterion, 'adaptive_weights'):
            for i in range(7):
                w = torch.exp(-criterion.adaptive_weights.log_vars[i]).item()
                weights.append(f"{w:.2f}")
        weight_str = f"W:[{','.join(weights)}]" if weights else ""
        
        # 打印
        star = ""
        if calc_metrics and auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), './best_model_v1.3.pth')
            star = " ★"
        
        if calc_metrics:
            print(f"Epoch {epoch+1}/{args.epochs} ({elapsed:.0f}s) | "
                  f"Loss: {train_loss:.4f}/{val_loss:.4f} | "
                  f"AUC: {auc:.4f} | F1: {f1:.4f} | IoU: {iou:.4f} | "
                  f"LR: {current_lr:.6f} | {weight_str}{star}")
        else:
            print(f"Epoch {epoch+1}/{args.epochs} ({elapsed:.0f}s) | "
                  f"Loss: {train_loss:.4f}/{val_loss:.4f} | "
                  f"LR: {current_lr:.6f} | {weight_str}")
        
        # 保存checkpoint
        torch.save({
            'epoch': epoch,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'criterion': criterion.state_dict(),
            'best_auc': best_auc,
            'history': history
        }, checkpoint_path)
    
    print(f"\n训练完成! Best AUC: {best_auc:.4f}")
    print(f"最佳模型: ./best_model_v1.3.pth")


if __name__ == '__main__':
    main()
