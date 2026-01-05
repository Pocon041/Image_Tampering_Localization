"""
V2.9.1 增强可视化模块 - 顶刊水平的可视化方案

核心改进：
1. 分支特异性可视化：分别可视化 Noise、Freq、Texture 分支
2. Error Map：清晰展示 FP（误报）和 FN（漏报）区域
3. 6子图对比墙：一次性展示所有关键信息
4. 美观设计：符合顶会/顶刊的图表标准

使用方法：
python visualize_enhanced.py --test_dir ../casia1 --checkpoint best_model.pth --num_samples 20
"""

import os
import argparse
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.transforms.functional as TF
from tqdm import tqdm

from model import DINOv3ForgeryDetectorV2
from utils import CASIADataset, PairTransform, compute_f1_score


class FeatureExtractor:
    """特征提取器：hook 中间层以可视化分支输出"""
    
    def __init__(self, model):
        self.model = model
        self.features = {}
        self.hooks = []
        
    def register_hooks(self):
        """注册 hook 提取关键分支特征"""
        
        def get_hook(name):
            def hook(module, input, output):
                self.features[name] = output.detach()
            return hook
        
        # V2.9.1: 关键分支
        # 1. Texture Branch (HighResTextureBranch)
        if hasattr(self.model, 'texture_branch'):
            self.hooks.append(
                self.model.texture_branch.register_forward_hook(get_hook('texture_branch'))
            )
        
        # 2. Noise Branch (BayarConv in HighResBoundaryBranch)
        if hasattr(self.model, 'high_res_boundary'):
            # BayarConv 是 HighResBoundaryBranch 内部的第一层
            self.hooks.append(
                self.model.high_res_boundary.conv1.register_forward_hook(get_hook('noise_branch'))
            )
        
        # 3. Local DCT Frequency (LocalFrequencyModule)
        if hasattr(self.model, 'local_freq_module'):
            self.hooks.append(
                self.model.local_freq_module.register_forward_hook(get_hook('freq_branch'))
            )
    
    def remove_hooks(self):
        """移除所有 hook"""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
    
    def get_feature_map(self, name):
        """获取并处理特征图（转为可视化的热力图）"""
        if name not in self.features:
            return None
        
        feat = self.features[name]
        
        # (B, C, H, W) -> (H, W) 取均值
        if feat.dim() == 4:
            feat = feat[0].mean(dim=0)  # 第一个 batch，所有通道平均
        elif feat.dim() == 3:
            feat = feat[0]  # 第一个 batch
        
        # 转为 numpy
        feat_np = feat.cpu().numpy()
        
        # 归一化到 [0, 1]
        feat_np = (feat_np - feat_np.min()) / (feat_np.max() - feat_np.min() + 1e-8)
        
        return feat_np


def create_error_map(pred: np.ndarray, gt: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """
    创建 Error Map：可视化 FP 和 FN
    
    颜色方案：
    - 黑色：TN（正确负样本）
    - 白色：TP（正确正样本）
    - 红色：FP（误报，模型以为是篡改但实际不是）
    - 黄色：FN（漏报，模型没发现的篡改）
    """
    pred_binary = (pred > threshold).astype(np.uint8)
    gt_binary = (gt > 0.5).astype(np.uint8)
    
    H, W = pred_binary.shape
    error_map = np.zeros((H, W, 3), dtype=np.uint8)
    
    # TN: 黑色（背景正确）
    error_map[(pred_binary == 0) & (gt_binary == 0)] = [0, 0, 0]
    
    # TP: 白色（篡改区域正确）
    error_map[(pred_binary == 1) & (gt_binary == 1)] = [255, 255, 255]
    
    # FP: 红色（误报）
    error_map[(pred_binary == 1) & (gt_binary == 0)] = [255, 50, 50]
    
    # FN: 黄色（漏报）
    error_map[(pred_binary == 0) & (gt_binary == 1)] = [255, 255, 50]
    
    return error_map


def create_6panel_visualization(image_np, gt_np, pred_np, 
                                 noise_feat, freq_feat, 
                                 threshold=0.5, save_path=None):
    """
    创建 6 子图对比墙（顶刊水平）
    
    布局：
    ┌─────────────┬─────────────┬─────────────┐
    │  原图 (RGB) │  GT Mask    │  预测 Mask   │
    ├─────────────┼─────────────┼─────────────┤
    │  Noise 热力图│  Freq 热力图 │  Error Map  │
    └─────────────┴─────────────┴─────────────┘
    """
    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(2, 3, figure=fig, hspace=0.25, wspace=0.15)
    
    # 统一字体和样式
    plt.rcParams['font.size'] = 12
    plt.rcParams['font.family'] = 'DejaVu Sans'
    
    # === 第一行：原图、GT、预测 ===
    
    # 1. 原图
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(image_np)
    ax1.set_title('(a) Input Image', fontsize=14, fontweight='bold')
    ax1.axis('off')
    
    # 2. Ground Truth
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(gt_np, cmap='gray', vmin=0, vmax=1)
    ax2.set_title('(b) Ground Truth', fontsize=14, fontweight='bold')
    ax2.axis('off')
    
    # 3. 预测 Mask
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.imshow(pred_np, cmap='gray', vmin=0, vmax=1)
    ax3.set_title(f'(c) Prediction (θ={threshold:.2f})', fontsize=14, fontweight='bold')
    ax3.axis('off')
    
    # === 第二行：分支特征和 Error Map ===
    
    # 4. Noise Branch（BayarConv 输出）
    ax4 = fig.add_subplot(gs[1, 0])
    if noise_feat is not None:
        # Resize 到与原图相同尺寸
        noise_resized = F.interpolate(
            torch.from_numpy(noise_feat).unsqueeze(0).unsqueeze(0),
            size=image_np.shape[:2],
            mode='bilinear',
            align_corners=False
        )[0, 0].numpy()
        
        im4 = ax4.imshow(noise_resized, cmap='jet', vmin=0, vmax=1)
        ax4.set_title('(d) Noise Branch (BayarConv)', fontsize=14, fontweight='bold')
        plt.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04)
    else:
        ax4.text(0.5, 0.5, 'N/A', ha='center', va='center', fontsize=20)
        ax4.set_title('(d) Noise Branch', fontsize=14, fontweight='bold')
    ax4.axis('off')
    
    # 5. Frequency Branch（Local DCT）
    ax5 = fig.add_subplot(gs[1, 1])
    if freq_feat is not None:
        freq_resized = F.interpolate(
            torch.from_numpy(freq_feat).unsqueeze(0).unsqueeze(0),
            size=image_np.shape[:2],
            mode='bilinear',
            align_corners=False
        )[0, 0].numpy()
        
        im5 = ax5.imshow(freq_resized, cmap='jet', vmin=0, vmax=1)
        ax5.set_title('(e) Frequency Branch (Local DCT)', fontsize=14, fontweight='bold')
        plt.colorbar(im5, ax=ax5, fraction=0.046, pad=0.04)
    else:
        ax5.text(0.5, 0.5, 'N/A', ha='center', va='center', fontsize=20)
        ax5.set_title('(e) Frequency Branch', fontsize=14, fontweight='bold')
    ax5.axis('off')
    
    # 6. Error Map
    ax6 = fig.add_subplot(gs[1, 2])
    error_map = create_error_map(pred_np, gt_np, threshold)
    ax6.imshow(error_map)
    ax6.set_title('(f) Error Map', fontsize=14, fontweight='bold')
    ax6.axis('off')
    
    # 图例
    legend_elements = [
        mpatches.Patch(facecolor='white', edgecolor='black', label='TP (Correct)'),
        mpatches.Patch(facecolor=[1, 0.2, 0.2], edgecolor='black', label='FP (False Alarm)'),
        mpatches.Patch(facecolor=[1, 1, 0.2], edgecolor='black', label='FN (Missed)'),
        mpatches.Patch(facecolor='black', edgecolor='black', label='TN (Background)')
    ]
    ax6.legend(handles=legend_elements, loc='upper center', 
               bbox_to_anchor=(0.5, -0.05), ncol=2, fontsize=10, frameon=False)
    
    # 全局标题
    fig.suptitle('Multi-Branch Forgery Detection Visualization', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.1)
        plt.close()
    else:
        plt.show()


def visualize_batch_enhanced(model, dataloader, device, output_dir, 
                              num_samples=20, threshold=0.5):
    """批量可视化（增强版）"""
    model.eval()
    os.makedirs(output_dir, exist_ok=True)
    
    # 初始化特征提取器
    extractor = FeatureExtractor(model)
    extractor.register_hooks()
    
    print(f"\n=== 增强可视化：生成 {num_samples} 个样本的 6 子图对比墙 ===")
    
    count = 0
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Visualizing"):
            if count >= num_samples:
                break
            
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            
            # 前向传播（会自动触发 hook）
            outputs = model(images)
            
            # 获取最终预测
            if isinstance(outputs, tuple):
                final_mask = outputs[0]
            else:
                final_mask = outputs
            
            # 处理每个样本
            batch_size = images.shape[0]
            for i in range(batch_size):
                if count >= num_samples:
                    break
                
                # 转为 numpy
                image_np = images[i].cpu().permute(1, 2, 0).numpy()
                image_np = np.clip(image_np, 0, 1)
                
                gt_np = masks[i, 0].cpu().numpy()
                pred_np = final_mask[i, 0].cpu().numpy()
                
                # 获取分支特征
                noise_feat = extractor.get_feature_map('noise_branch')
                freq_feat = extractor.get_feature_map('freq_branch')
                
                # 创建 6 子图可视化
                save_path = os.path.join(output_dir, f'enhanced_vis_{count:03d}.png')
                create_6panel_visualization(
                    image_np, gt_np, pred_np,
                    noise_feat, freq_feat,
                    threshold=threshold,
                    save_path=save_path
                )
                
                count += 1
    
    # 移除 hook
    extractor.remove_hooks()
    
    print(f"\n完成！保存了 {count} 张增强可视化图像到: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='V2.9.1 增强可视化')
    parser.add_argument('--test_dir', type=str, required=True, help='测试数据目录')
    parser.add_argument('--checkpoint', type=str, required=True, help='模型检查点路径')
    parser.add_argument('--num_samples', type=int, default=20, help='可视化样本数')
    parser.add_argument('--batch_size', type=int, default=1, help='批次大小（建议为1以节省显存）')
    parser.add_argument('--output_dir', type=str, default='visualizations_enhanced', help='输出目录')
    parser.add_argument('--threshold', type=float, default=0.5, help='二值化阈值')
    args = parser.parse_args()
    
    print(f"参数: test_dir={args.test_dir}, checkpoint={args.checkpoint}, num_samples={args.num_samples}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载模型
    print("加载模型...")
    model = DINOv3ForgeryDetectorV2().to(device)
    
    print(f"加载检查点: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    
    # 加载数据
    print(f"加载测试数据: {args.test_dir}")
    test_transform = PairTransform(img_size=448, split='test')
    test_dataset = CASIADataset(args.test_dir, split='test', transform=test_transform)
    test_loader = DataLoader(
        test_dataset, 
        batch_size=args.batch_size, 
        shuffle=False,
        num_workers=0  # 设为0避免多进程问题
    )
    
    print(f"数据集大小: {len(test_dataset)}")
    
    # 批量可视化
    visualize_batch_enhanced(
        model, test_loader, device, args.output_dir,
        num_samples=args.num_samples,
        threshold=args.threshold
    )


if __name__ == '__main__':
    main()
