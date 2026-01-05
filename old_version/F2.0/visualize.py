"""
F2.0 可视化模块
- 显示测试集的篡改区域mask图和热力图
- 支持门控权重和深度监督输出可视化
"""

'''
# 使用方法
python visualize.py --test_dir ../casia1 --checkpoint outputs/best_model.pth --num_samples 20
python visualize.py --image path/to/image.jpg --checkpoint outputs/best_model.pth
'''

import os
import argparse
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader
import torchvision.transforms.functional as TF
from tqdm import tqdm

from model import DINOv3ForgeryDetector
from utils import CASIADataset, TestTransform


def create_heatmap_overlay(image: np.ndarray, heatmap: np.ndarray, 
                           alpha: float = 0.5) -> np.ndarray:
    """创建热力图叠加"""
    heatmap_norm = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    cmap = plt.cm.jet
    heatmap_colored = cmap(heatmap_norm)[:, :, :3]
    heatmap_colored = (heatmap_colored * 255).astype(np.uint8)
    
    if image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)
    
    overlay = (alpha * heatmap_colored + (1 - alpha) * image).astype(np.uint8)
    return overlay


def create_comparison_image(pred: np.ndarray, gt: np.ndarray, 
                            threshold: float = 0.5) -> np.ndarray:
    """创建对比图"""
    pred_binary = (pred > threshold).astype(np.uint8)
    gt_binary = (gt > 0.5).astype(np.uint8)
    
    H, W = pred_binary.shape
    comparison = np.zeros((H, W, 3), dtype=np.uint8)
    
    comparison[(pred_binary == 1) & (gt_binary == 1)] = [0, 255, 0]    # TP
    comparison[(pred_binary == 1) & (gt_binary == 0)] = [255, 0, 0]    # FP
    comparison[(pred_binary == 0) & (gt_binary == 1)] = [255, 255, 0]  # FN
    
    return comparison


def visualize_single(model, image_path: str, device: str, img_size: int,
                     output_dir: str, threshold: float = 0.5):
    """单张图像可视化"""
    model.eval()
    
    image = Image.open(image_path).convert('RGB')
    image_resized = image.resize((img_size, img_size), Image.BILINEAR)
    image_tensor = TF.to_tensor(image_resized).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
    
    pred = outputs['mask'][0, 0].cpu().numpy()
    gates = outputs['gates'][0].cpu().numpy()
    
    image_np = np.array(image_resized)
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 原图
    axes[0, 0].imshow(image_np)
    axes[0, 0].set_title('Original Image', fontsize=11)
    axes[0, 0].axis('off')
    
    # 预测热力图
    im = axes[0, 1].imshow(pred, cmap='hot', vmin=0, vmax=1)
    axes[0, 1].set_title('Prediction Heatmap', fontsize=11)
    axes[0, 1].axis('off')
    plt.colorbar(im, ax=axes[0, 1], fraction=0.046)
    
    # 二值mask
    pred_binary = (pred > threshold).astype(np.float32)
    axes[0, 2].imshow(pred_binary, cmap='gray')
    axes[0, 2].set_title(f'Binary Mask (thr={threshold:.2f})', fontsize=11)
    axes[0, 2].axis('off')
    
    # 热力图叠加
    overlay = create_heatmap_overlay(image_np, pred, 0.5)
    axes[1, 0].imshow(overlay)
    axes[1, 0].set_title('Heatmap Overlay', fontsize=11)
    axes[1, 0].axis('off')
    
    # 边界
    if 'boundary' in outputs:
        boundary = outputs['boundary'][0, 0].cpu().numpy()
        axes[1, 1].imshow(boundary, cmap='hot', vmin=0, vmax=1)
        axes[1, 1].set_title('Boundary Prediction', fontsize=11)
        axes[1, 1].axis('off')
    
    # 门控权重
    names = ['Backbone', 'SRM', 'Freq']
    colors = ['#3498db', '#e74c3c', '#2ecc71']
    bars = axes[1, 2].bar(names, gates, color=colors)
    axes[1, 2].set_ylim(0, 1)
    axes[1, 2].set_title('Gate Weights', fontsize=11)
    for bar, val in zip(bars, gates):
        axes[1, 2].text(bar.get_x() + bar.get_width()/2, val + 0.02,
                       f'{val:.3f}', ha='center', fontsize=9)
    
    plt.tight_layout()
    
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, os.path.basename(image_path).rsplit('.', 1)[0] + '_vis.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"保存: {save_path}")
    print(f"门控: Backbone={gates[0]:.3f}, SRM={gates[1]:.3f}, Freq={gates[2]:.3f}")


def visualize_batch(model, dataloader: DataLoader, device: str,
                    output_dir: str, num_samples: int = 20, threshold: float = 0.5):
    """批量可视化"""
    model.eval()
    os.makedirs(output_dir, exist_ok=True)
    
    count = 0
    
    for batch in tqdm(dataloader, desc='Visualizing'):
        if count >= num_samples:
            break
        
        images = batch['image'].to(device)
        masks = batch['mask']
        paths = batch.get('path', [f'sample_{i}' for i in range(len(images))])
        
        with torch.no_grad():
            outputs = model(images)
        
        preds = outputs['mask'].cpu().numpy()
        gates = outputs['gates'].cpu().numpy()
        masks_np = masks.cpu().numpy()
        images_np = images.cpu().numpy()
        
        for i in range(len(images_np)):
            if count >= num_samples:
                break
            
            image = images_np[i].transpose(1, 2, 0)
            pred = preds[i, 0]
            gt = masks_np[i, 0]
            gate = gates[i]
            
            fig, axes = plt.subplots(2, 4, figsize=(16, 8))
            
            # 原图
            axes[0, 0].imshow(image)
            axes[0, 0].set_title('Original', fontsize=10)
            axes[0, 0].axis('off')
            
            # GT
            axes[0, 1].imshow(gt, cmap='gray')
            axes[0, 1].set_title('Ground Truth', fontsize=10)
            axes[0, 1].axis('off')
            
            # 热力图
            im = axes[0, 2].imshow(pred, cmap='hot', vmin=0, vmax=1)
            axes[0, 2].set_title('Prediction Heatmap', fontsize=10)
            axes[0, 2].axis('off')
            plt.colorbar(im, ax=axes[0, 2], fraction=0.046)
            
            # 二值mask
            pred_binary = (pred > threshold).astype(np.float32)
            axes[0, 3].imshow(pred_binary, cmap='gray')
            axes[0, 3].set_title(f'Prediction (thr={threshold:.2f})', fontsize=10)
            axes[0, 3].axis('off')
            
            # 叠加
            overlay = create_heatmap_overlay((image * 255).astype(np.uint8), pred, 0.5)
            axes[1, 0].imshow(overlay)
            axes[1, 0].set_title('Heatmap Overlay', fontsize=10)
            axes[1, 0].axis('off')
            
            # 对比
            comparison = create_comparison_image(pred, gt, threshold)
            axes[1, 1].imshow(comparison)
            axes[1, 1].set_title('Compare (G=TP,R=FP,Y=FN)', fontsize=10)
            axes[1, 1].axis('off')
            
            # 边界
            if 'boundary' in outputs:
                boundary = outputs['boundary'][i, 0].cpu().numpy()
                axes[1, 2].imshow(boundary, cmap='hot', vmin=0, vmax=1)
                axes[1, 2].set_title('Boundary', fontsize=10)
                axes[1, 2].axis('off')
            else:
                axes[1, 2].axis('off')
            
            # 门控
            names = ['Backbone', 'SRM', 'Freq']
            colors = ['#3498db', '#e74c3c', '#2ecc71']
            bars = axes[1, 3].bar(names, gate, color=colors)
            axes[1, 3].set_ylim(0, 1)
            axes[1, 3].set_title('Gate Weights', fontsize=10)
            for bar, val in zip(bars, gate):
                axes[1, 3].text(bar.get_x() + bar.get_width()/2, val + 0.02,
                               f'{val:.3f}', ha='center', fontsize=8)
            
            plt.tight_layout()
            
            if isinstance(paths[i], str):
                name = os.path.basename(paths[i]).rsplit('.', 1)[0]
            else:
                name = f'sample_{count:03d}'
            
            save_path = os.path.join(output_dir, f'{name}_vis.png')
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            count += 1
    
    print(f"保存了 {count} 张可视化到 {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='F2.0 DINOv3 篡改检测可视化')
    
    parser.add_argument('--image', type=str, default=None)
    parser.add_argument('--test_dir', type=str, default='../casia1')
    parser.add_argument('--checkpoint', type=str, default='outputs/best_model.pth')
    parser.add_argument('--output_dir', type=str, default='visualizations')
    parser.add_argument('--img_size', type=int, default=518)
    parser.add_argument('--backbone', type=str, default='vit_base_patch14_dinov2.lvd142m')
    parser.add_argument('--num_samples', type=int, default=20)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--device', type=str, default='cuda')
    
    args = parser.parse_args()
    
    device = args.device if torch.cuda.is_available() else 'cpu'
    
    print("加载模型...")
    model = DINOv3ForgeryDetector(
        backbone_name=args.backbone,
        img_size=args.img_size,
        freeze_backbone=True
    )
    
    if os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device)
        if 'model_state_dict' in ckpt:
            model.load_state_dict(ckpt['model_state_dict'])
        else:
            model.load_state_dict(ckpt)
        print(f"加载: {args.checkpoint}")
    
    model = model.to(device)
    model.eval()
    
    if args.image:
        visualize_single(model, args.image, device, args.img_size, 
                        args.output_dir, args.threshold)
    else:
        transform = TestTransform(img_size=args.img_size)
        dataset = CASIADataset(args.test_dir, 'test', transform, args.img_size)
        dataloader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=2)
        
        visualize_batch(model, dataloader, device, args.output_dir, 
                       args.num_samples, args.threshold)


if __name__ == '__main__':
    main()
