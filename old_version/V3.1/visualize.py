"""
顶刊级别可视化脚本 - CVPR/ICCV/TPAMI 标准
用于生成论文中的所有图表和定性结果

功能模块：
1. 定性结果对比（原图、GT、预测、误差热图）
2. 定量指标可视化（ROC、PR曲线、混淆矩阵）
3. 注意力图可视化（语义门控权重图）
4. 消融实验对比
5. 训练曲线分析
6. 多样本网格展示
"""

import os
import yaml
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from PIL import Image
from typing import Dict, List, Tuple
import cv2
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix
from tqdm import tqdm

from model import ForgeryDetector
from utils import CASIADataset, PairTransform
from torch.utils.data import DataLoader


# ==================== 配置 ====================

# 字体配置（兼容Linux/Windows）
import matplotlib
try:
    plt.rcParams['font.family'] = 'Arial'
except:
    # Linux环境备用字体
    plt.rcParams['font.family'] = 'DejaVu Sans'
    
plt.rcParams['font.size'] = 10
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'
plt.rcParams['axes.unicode_minus'] = False
matplotlib.use('Agg')  # 使用非交互式后端，适合服务器环境

COLORS = {
    'ours': '#E74C3C',      # 红色
    'baseline': '#3498DB',  # 蓝色
    'gt': '#2ECC71',        # 绿色
    'error': '#F39C12',     # 橙色
}


# ==================== 工具函数 ====================

def create_val_dataloader(data_dir: str, batch_size: int, img_size: int, num_workers: int) -> DataLoader:
    """创建验证集数据加载器"""
    transform = PairTransform(img_size=img_size, split='test')
    dataset = CASIADataset(data_dir, split='test', transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    return loader


def load_model(checkpoint_path: str, config_path: str, device: str = 'cuda') -> ForgeryDetector:
    """加载训练好的模型"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    model = ForgeryDetector(
        backbone_name=config['model']['backbone_name'],
        freeze_backbone=config['model']['freeze_backbone'],
        use_texture=config['model']['use_texture'],
        use_dct=config['model']['use_dct'],
        use_multiscale_edge=config['model']['use_multiscale_edge'],
        use_cbp=config['model']['use_cbp'],
        img_size=config['data']['img_size']
    ).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model


def tensor_to_image(tensor: torch.Tensor) -> np.ndarray:
    """将Tensor转换为可视化的numpy数组"""
    if tensor.dim() == 4:
        tensor = tensor[0]
    if tensor.dim() == 3 and tensor.shape[0] == 3:
        # RGB图像
        img = tensor.cpu().numpy().transpose(1, 2, 0)
        img = (img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406]))
        img = np.clip(img, 0, 1)
    else:
        # 单通道mask
        img = tensor.squeeze().cpu().numpy()
        img = np.clip(img, 0, 1)
    return img


def apply_colormap(mask: np.ndarray, colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
    """为mask应用颜色映射"""
    mask_uint8 = (mask * 255).astype(np.uint8)
    colored = cv2.applyColorMap(mask_uint8, colormap)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB) / 255.0
    return colored


def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """将热图叠加到原图上"""
    colored_heatmap = apply_colormap(heatmap)
    overlayed = image * (1 - alpha) + colored_heatmap * alpha
    return np.clip(overlayed, 0, 1)


# ==================== 1. 定性结果可视化 ====================

def visualize_qualitative_results(
    model: ForgeryDetector,
    dataloader: torch.utils.data.DataLoader,
    save_dir: str,
    num_samples: int = 16,
    device: str = 'cuda'
):
    """
    生成定性结果对比图
    布局: [原图 | GT | 预测 | 误差热图 | 叠加图]
    """
    save_dir = Path(save_dir) / 'qualitative'
    save_dir.mkdir(parents=True, exist_ok=True)
    
    model.eval()
    samples_collected = 0
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc='定性结果')):
            if samples_collected >= num_samples:
                break
            
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            
            # 前向传播
            final_mask, coarse_mask, fine_boundary, _ = model(images)
            
            # 逐样本处理
            batch_size = images.size(0)
            for i in range(batch_size):
                if samples_collected >= num_samples:
                    break
                
                # 准备数据
                img_np = tensor_to_image(images[i])
                gt_np = tensor_to_image(masks[i])
                pred_np = tensor_to_image(final_mask[i])
                
                # 计算误差热图
                error_map = np.abs(pred_np - gt_np)
                
                # 叠加图
                overlay = overlay_heatmap(img_np, pred_np, alpha=0.4)
                
                # 创建子图
                fig, axes = plt.subplots(1, 5, figsize=(20, 4))
                
                # 原图
                axes[0].imshow(img_np)
                axes[0].set_title('Input Image', fontsize=12, fontweight='bold')
                axes[0].axis('off')
                
                # Ground Truth
                axes[1].imshow(gt_np, cmap='gray')
                axes[1].set_title('Ground Truth', fontsize=12, fontweight='bold')
                axes[1].axis('off')
                
                # 预测
                axes[2].imshow(pred_np, cmap='gray')
                axes[2].set_title('Prediction', fontsize=12, fontweight='bold')
                axes[2].axis('off')
                
                # 误差热图
                im = axes[3].imshow(error_map, cmap='hot', vmin=0, vmax=1)
                axes[3].set_title('Error Map', fontsize=12, fontweight='bold')
                axes[3].axis('off')
                plt.colorbar(im, ax=axes[3], fraction=0.046)
                
                # 叠加图
                axes[4].imshow(overlay)
                axes[4].set_title('Overlay', fontsize=12, fontweight='bold')
                axes[4].axis('off')
                
                plt.tight_layout()
                plt.savefig(save_dir / f'sample_{samples_collected:03d}.png', bbox_inches='tight', pad_inches=0.1)
                plt.close()
                
                samples_collected += 1
    
    print(f"✓ 定性结果已保存到: {save_dir}")


# ==================== 2. 注意力图可视化 ====================

def visualize_attention_maps(
    model: ForgeryDetector,
    dataloader: torch.utils.data.DataLoader,
    save_dir: str,
    num_samples: int = 8,
    device: str = 'cuda'
):
    """
    可视化空间语义门控的注意力权重
    展示模型在哪些区域关注频域特征
    """
    save_dir = Path(save_dir) / 'attention'
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 注册hook获取中间特征
    attention_weights = {}
    
    def hook_fn(name):
        def hook(module, input, output):
            attention_weights[name] = output.detach()
        return hook
    
    # 注册到空间门控模块
    if hasattr(model, 'forensic_gate'):
        model.forensic_gate.spatial_gate.register_forward_hook(hook_fn('spatial_weight'))
    
    model.eval()
    samples_collected = 0
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc='注意力图')):
            if samples_collected >= num_samples:
                break
            
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            
            # 前向传播
            final_mask, coarse_mask, fine_boundary, _ = model(images)
            
            # 逐样本处理
            batch_size = images.size(0)
            for i in range(batch_size):
                if samples_collected >= num_samples:
                    break
                
                img_np = tensor_to_image(images[i])
                
                # 获取空间注意力权重
                if 'spatial_weight' in attention_weights:
                    spatial_weight = attention_weights['spatial_weight'][i]
                    # 上采样到原始分辨率
                    spatial_weight = F.interpolate(
                        spatial_weight.unsqueeze(0),
                        size=img_np.shape[:2],
                        mode='bilinear',
                        align_corners=False
                    )[0]
                    spatial_np = tensor_to_image(spatial_weight)
                else:
                    spatial_np = np.zeros_like(img_np[:, :, 0])
                
                # 创建子图
                fig, axes = plt.subplots(1, 3, figsize=(15, 5))
                
                # 原图
                axes[0].imshow(img_np)
                axes[0].set_title('Input Image', fontsize=12, fontweight='bold')
                axes[0].axis('off')
                
                # 空间注意力权重
                im = axes[1].imshow(spatial_np, cmap='jet', vmin=0, vmax=1)
                axes[1].set_title('Spatial Attention Weight', fontsize=12, fontweight='bold')
                axes[1].axis('off')
                plt.colorbar(im, ax=axes[1], fraction=0.046)
                
                # 叠加图
                overlay = overlay_heatmap(img_np, spatial_np, alpha=0.5)
                axes[2].imshow(overlay)
                axes[2].set_title('Attention Overlay', fontsize=12, fontweight='bold')
                axes[2].axis('off')
                
                plt.tight_layout()
                plt.savefig(save_dir / f'attention_{samples_collected:03d}.png', bbox_inches='tight', pad_inches=0.1)
                plt.close()
                
                samples_collected += 1
    
    print(f"✓ 注意力图已保存到: {save_dir}")


# ==================== 3. 定量指标可视化 ====================

def compute_metrics(
    model: ForgeryDetector,
    dataloader: torch.utils.data.DataLoader,
    device: str = 'cuda'
) -> Dict:
    """计算所有定量指标"""
    model.eval()
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='计算指标'):
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            
            final_mask, _, _, _ = model(images)
            
            all_preds.append(final_mask.cpu().numpy().flatten())
            all_targets.append(masks.cpu().numpy().flatten())
    
    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)
    
    # ROC曲线
    fpr, tpr, _ = roc_curve(all_targets, all_preds)
    roc_auc = auc(fpr, tpr)
    
    # PR曲线
    precision, recall, _ = precision_recall_curve(all_targets, all_preds)
    
    # 混淆矩阵（阈值0.5）
    pred_binary = (all_preds > 0.5).astype(int)
    cm = confusion_matrix(all_targets, pred_binary)
    
    return {
        'fpr': fpr,
        'tpr': tpr,
        'roc_auc': roc_auc,
        'precision': precision,
        'recall': recall,
        'confusion_matrix': cm,
        'all_preds': all_preds,
        'all_targets': all_targets
    }


def visualize_roc_pr_curves(metrics: Dict, save_dir: str):
    """绘制ROC和PR曲线"""
    save_dir = Path(save_dir) / 'metrics'
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # ROC曲线
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(metrics['fpr'], metrics['tpr'], color=COLORS['ours'], lw=2, 
            label=f"Ours (AUC = {metrics['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=14, fontweight='bold')
    ax.set_ylabel('True Positive Rate', fontsize=14, fontweight='bold')
    ax.set_title('Receiver Operating Characteristic (ROC) Curve', fontsize=16, fontweight='bold')
    ax.legend(loc="lower right", fontsize=12)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_dir / 'roc_curve.png')
    plt.close()
    
    # PR曲线
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(metrics['recall'], metrics['precision'], color=COLORS['ours'], lw=2, label='Ours')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Recall', fontsize=14, fontweight='bold')
    ax.set_ylabel('Precision', fontsize=14, fontweight='bold')
    ax.set_title('Precision-Recall Curve', fontsize=16, fontweight='bold')
    ax.legend(loc="upper right", fontsize=12)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_dir / 'pr_curve.png')
    plt.close()
    
    print(f"✓ ROC/PR曲线已保存到: {save_dir}")


def visualize_confusion_matrix(metrics: Dict, save_dir: str):
    """绘制混淆矩阵"""
    save_dir = Path(save_dir) / 'metrics'
    save_dir.mkdir(parents=True, exist_ok=True)
    
    cm = metrics['confusion_matrix']
    
    # 归一化
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, ax = plt.subplots(figsize=(8, 8))
    sns.heatmap(cm_normalized, annot=True, fmt='.3f', cmap='Blues', 
                xticklabels=['Authentic', 'Forged'],
                yticklabels=['Authentic', 'Forged'],
                cbar_kws={'label': 'Proportion'},
                ax=ax)
    ax.set_xlabel('Predicted Label', fontsize=14, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=14, fontweight='bold')
    ax.set_title('Confusion Matrix (Normalized)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_dir / 'confusion_matrix.png')
    plt.close()
    
    print(f"✓ 混淆矩阵已保存到: {save_dir}")


# ==================== 4. 训练曲线可视化 ====================

def visualize_training_curves(history_path: str, save_dir: str):
    """绘制训练过程中的Loss、F1、AUC曲线"""
    save_dir = Path(save_dir) / 'training'
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载训练历史
    if not os.path.exists(history_path):
        print(f"⚠ 训练历史文件不存在: {history_path}")
        return
    
    history = torch.load(history_path)
    
    # Loss曲线
    fig, ax = plt.subplots(figsize=(10, 6))
    epochs = range(1, len(history['train_loss']) + 1)
    ax.plot(epochs, history['train_loss'], color=COLORS['ours'], lw=2, label='Train Loss', marker='o', markersize=3)
    ax.plot(epochs, history['val_loss'], color=COLORS['baseline'], lw=2, label='Val Loss', marker='s', markersize=3)
    ax.set_xlabel('Epoch', fontsize=14, fontweight='bold')
    ax.set_ylabel('Loss', fontsize=14, fontweight='bold')
    ax.set_title('Training and Validation Loss', fontsize=16, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_dir / 'loss_curve.png')
    plt.close()
    
    # F1和AUC曲线
    if 'val_f1' in history and 'val_auc' in history:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # F1
        epochs_metric = range(2, len(history['val_f1']) * 2 + 1, 2)  # 每2个epoch计算一次
        ax1.plot(epochs_metric, history['val_f1'], color=COLORS['ours'], lw=2, marker='o', markersize=5)
        ax1.set_xlabel('Epoch', fontsize=14, fontweight='bold')
        ax1.set_ylabel('F1 Score', fontsize=14, fontweight='bold')
        ax1.set_title('Validation F1 Score', fontsize=16, fontweight='bold')
        ax1.grid(alpha=0.3)
        ax1.set_ylim([0.5, 1.0])
        
        # AUC
        ax2.plot(epochs_metric, history['val_auc'], color=COLORS['baseline'], lw=2, marker='s', markersize=5)
        ax2.set_xlabel('Epoch', fontsize=14, fontweight='bold')
        ax2.set_ylabel('AUC', fontsize=14, fontweight='bold')
        ax2.set_title('Validation AUC', fontsize=16, fontweight='bold')
        ax2.grid(alpha=0.3)
        ax2.set_ylim([0.85, 1.0])
        
        plt.tight_layout()
        plt.savefig(save_dir / 'f1_auc_curves.png')
        plt.close()
    
    print(f"✓ 训练曲线已保存到: {save_dir}")


# ==================== 5. 多样本网格展示 ====================

def visualize_grid_comparison(
    model: ForgeryDetector,
    dataloader: torch.utils.data.DataLoader,
    save_dir: str,
    num_samples: int = 16,
    device: str = 'cuda'
):
    """
    生成多样本网格对比图
    布局: N×3网格 [原图 | GT | 预测]
    """
    save_dir = Path(save_dir) / 'grid'
    save_dir.mkdir(parents=True, exist_ok=True)
    
    model.eval()
    samples_collected = 0
    
    images_list = []
    gts_list = []
    preds_list = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc='网格展示')):
            if samples_collected >= num_samples:
                break
            
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            
            final_mask, _, _, _ = model(images)
            
            batch_size = images.size(0)
            for i in range(batch_size):
                if samples_collected >= num_samples:
                    break
                
                images_list.append(tensor_to_image(images[i]))
                gts_list.append(tensor_to_image(masks[i]))
                preds_list.append(tensor_to_image(final_mask[i]))
                
                samples_collected += 1
    
    # 创建网格
    rows = int(np.ceil(np.sqrt(num_samples)))
    cols = rows
    
    fig, axes = plt.subplots(rows, cols * 3, figsize=(cols * 6, rows * 2))
    
    for idx in range(num_samples):
        row = idx // cols
        col = idx % cols
        
        # 原图
        axes[row, col * 3].imshow(images_list[idx])
        if row == 0:
            axes[row, col * 3].set_title('Input', fontsize=10, fontweight='bold')
        axes[row, col * 3].axis('off')
        
        # GT
        axes[row, col * 3 + 1].imshow(gts_list[idx], cmap='gray')
        if row == 0:
            axes[row, col * 3 + 1].set_title('Ground Truth', fontsize=10, fontweight='bold')
        axes[row, col * 3 + 1].axis('off')
        
        # 预测
        axes[row, col * 3 + 2].imshow(preds_list[idx], cmap='gray')
        if row == 0:
            axes[row, col * 3 + 2].set_title('Prediction', fontsize=10, fontweight='bold')
        axes[row, col * 3 + 2].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_dir / 'grid_comparison.png', bbox_inches='tight', pad_inches=0.1)
    plt.close()
    
    print(f"✓ 网格对比图已保存到: {save_dir}")


# ==================== 6. 消融实验可视化 ====================

def visualize_ablation_study(ablation_results: Dict, save_dir: str):
    """
    可视化消融实验结果
    输入格式: {'baseline': {'f1': 0.668, 'auc': 0.901}, ...}
    """
    save_dir = Path(save_dir) / 'ablation'
    save_dir.mkdir(parents=True, exist_ok=True)
    
    methods = list(ablation_results.keys())
    f1_scores = [ablation_results[m]['f1'] for m in methods]
    auc_scores = [ablation_results[m]['auc'] for m in methods]
    
    # F1对比柱状图
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(methods))
    bars = ax.bar(x, f1_scores, color=COLORS['ours'], alpha=0.8, edgecolor='black', linewidth=1.5)
    
    # 添加数值标签
    for bar, score in zip(bars, f1_scores):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height,
                f'{score:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_xlabel('Method', fontsize=14, fontweight='bold')
    ax.set_ylabel('F1 Score', fontsize=14, fontweight='bold')
    ax.set_title('Ablation Study: F1 Score Comparison', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=45, ha='right')
    ax.set_ylim([0, 1.0])
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_dir / 'ablation_f1.png')
    plt.close()
    
    # AUC对比柱状图
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(x, auc_scores, color=COLORS['baseline'], alpha=0.8, edgecolor='black', linewidth=1.5)
    
    for bar, score in zip(bars, auc_scores):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height,
                f'{score:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_xlabel('Method', fontsize=14, fontweight='bold')
    ax.set_ylabel('AUC', fontsize=14, fontweight='bold')
    ax.set_title('Ablation Study: AUC Comparison', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=45, ha='right')
    ax.set_ylim([0.85, 1.0])
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_dir / 'ablation_auc.png')
    plt.close()
    
    print(f"✓ 消融实验图已保存到: {save_dir}")


# ==================== 主函数 ====================

def main():
    """主函数：执行所有可视化任务"""
    
    # 配置路径
    config_path = 'config.yaml'
    checkpoint_path = 'checkpoints/best_model.pth'  # 修改为你的最佳模型路径
    save_dir = 'visualization_results'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("=" * 80)
    print("顶刊级别可视化脚本")
    print("=" * 80)
    
    # 加载配置
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 加载模型
    print("\n[1/7] 加载模型...")
    if not os.path.exists(checkpoint_path):
        print(f"⚠ 模型文件不存在: {checkpoint_path}")
        print("请先训练模型或指定正确的checkpoint路径")
        return
    
    model = load_model(checkpoint_path, config_path, device)
    print(f"✓ 模型加载成功")
    
    # 加载数据
    print("\n[2/7] 加载验证集...")
    val_loader = create_val_dataloader(
        data_dir=config['data']['val_dir'],
        batch_size=4,
        img_size=config['data']['img_size'],
        num_workers=4
    )
    print(f"✓ 验证集加载成功 ({len(val_loader.dataset)} 样本)")
    
    # 1. 定性结果
    print("\n[3/7] 生成定性结果...")
    visualize_qualitative_results(model, val_loader, save_dir, num_samples=16, device=device)
    
    # 2. 注意力图
    print("\n[4/7] 生成注意力图...")
    visualize_attention_maps(model, val_loader, save_dir, num_samples=8, device=device)
    
    # 3. 定量指标
    print("\n[5/7] 计算定量指标...")
    metrics = compute_metrics(model, val_loader, device)
    visualize_roc_pr_curves(metrics, save_dir)
    visualize_confusion_matrix(metrics, save_dir)
    
    # 4. 训练曲线
    print("\n[6/7] 生成训练曲线...")
    history_path = 'checkpoints/training_history.pth'
    visualize_training_curves(history_path, save_dir)
    
    # 5. 网格展示
    print("\n[7/7] 生成网格对比图...")
    visualize_grid_comparison(model, val_loader, save_dir, num_samples=16, device=device)
    
    # 6. 消融实验（需要手动提供结果）
    print("\n[可选] 生成消融实验图...")
    ablation_results = {
        'Baseline': {'f1': 0.668, 'auc': 0.901},
        '+DCT': {'f1': 0.693, 'auc': 0.910},
        '+Spatial Gate': {'f1': 0.728, 'auc': 0.937},
        'Ours (Full)': {'f1': 0.750, 'auc': 0.945},
    }
    visualize_ablation_study(ablation_results, save_dir)
    
    print("\n" + "=" * 80)
    print("✓ 所有可视化已完成！")
    print(f"结果保存在: {save_dir}")
    print("=" * 80)


if __name__ == '__main__':
    main()
