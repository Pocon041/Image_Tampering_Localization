"""
V1.2.2 可视化模块 (支持CRF后处理)
- 显示测试集的篡改区域mask图和热力图
- 支持批量可视化和单张可视化
- 支持CRF后处理优化
"""

'''
# 使用方法
python visualize.py --test_dir ../casia1 --checkpoint best_model.pth --num_samples 20 --use_crf
python visualize.py --image path/to/image.jpg --checkpoint best_model.pth --use_crf
'''

import os
import argparse
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端，避免显示问题
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.transforms.functional as TF
from tqdm import tqdm

from model import DINOv3ForgeryDetectorV2
from utils import CASIADataset, PairTransform, find_optimal_threshold, compute_f1_score


def create_heatmap_overlay(image: np.ndarray, heatmap: np.ndarray, 
                           alpha: float = 0.5) -> np.ndarray:
    """创建热力图叠加"""
    # 归一化热力图
    heatmap_norm = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    
    # 应用colormap
    cmap = plt.cm.jet
    heatmap_colored = cmap(heatmap_norm)[:, :, :3]  # RGB
    heatmap_colored = (heatmap_colored * 255).astype(np.uint8)
    
    # 混合
    if image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)
    
    overlay = (alpha * heatmap_colored + (1 - alpha) * image).astype(np.uint8)
    return overlay


def create_comparison_image(image: np.ndarray, pred: np.ndarray, 
                            gt: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """创建对比图 (TP=绿, FP=红, FN=黄)"""
    pred_binary = (pred > threshold).astype(np.uint8)
    gt_binary = (gt > 0.5).astype(np.uint8)
    
    H, W = pred_binary.shape
    comparison = np.zeros((H, W, 3), dtype=np.uint8)
    
    # TP: 绿色
    comparison[(pred_binary == 1) & (gt_binary == 1)] = [0, 255, 0]
    # FP: 红色
    comparison[(pred_binary == 1) & (gt_binary == 0)] = [255, 0, 0]
    # FN: 黄色
    comparison[(pred_binary == 0) & (gt_binary == 1)] = [255, 255, 0]
    
    return comparison


def visualize_single(model, image_path: str, device: str, img_size: int,
                     output_dir: str, threshold: float = 0.5):
    """单张图像可视化"""
    model.eval()
    
    # 加载图像
    image = Image.open(image_path).convert('RGB')
    original_size = image.size
    
    # 预处理
    image_resized = image.resize((img_size, img_size), Image.BILINEAR)
    image_tensor = TF.to_tensor(image_resized).unsqueeze(0).to(device)
    
    # 推理
    with torch.no_grad():
        output = model(image_tensor)
    
    # 获取预测
    if isinstance(output, dict):
        pred = output.get('mask', output.get('output', list(output.values())[0]))
    else:
        pred = output
    
    pred = pred[0, 0].cpu().numpy()
    
    # 调整回原始大小显示
    image_np = np.array(image_resized)
    
    # 创建可视化
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    
    # 原图
    axes[0, 0].imshow(image_np)
    axes[0, 0].set_title('Original Image', fontsize=12)
    axes[0, 0].axis('off')
    
    # 预测热力图
    im = axes[0, 1].imshow(pred, cmap='hot', vmin=0, vmax=1)
    axes[0, 1].set_title('Prediction Heatmap', fontsize=12)
    axes[0, 1].axis('off')
    plt.colorbar(im, ax=axes[0, 1], fraction=0.046)
    
    # 二值化mask
    pred_binary = (pred > threshold).astype(np.float32)
    axes[1, 0].imshow(pred_binary, cmap='gray')
    axes[1, 0].set_title(f'Binary Mask (threshold={threshold:.2f})', fontsize=12)
    axes[1, 0].axis('off')
    
    # 热力图叠加
    overlay = create_heatmap_overlay(image_np, pred, alpha=0.5)
    axes[1, 1].imshow(overlay)
    axes[1, 1].set_title('Heatmap Overlay', fontsize=12)
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    
    # 保存
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, os.path.basename(image_path).rsplit('.', 1)[0] + '_vis.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"保存可视化: {save_path}")
    return pred


def visualize_batch(model, dataloader: DataLoader, device: str,
                    output_dir: str, num_samples: int = 20, threshold: float = 0.5,
                    find_best_threshold: bool = True):
    """批量可视化（支持自动查找最佳阈值）
    
    Args:
        find_best_threshold: 是否在可视化前查找最佳阈值
    """
    model.eval()
    os.makedirs(output_dir, exist_ok=True)
    
    # 第一阶段：如果需要，先收集所有预测找最佳阈值
    if find_best_threshold:
        print("\n=== 阶段1：查找最佳阈值 ===")
        all_preds = []
        all_gts = []
        
        for batch in tqdm(dataloader, desc='收集预测结果'):
            images = batch['image'].to(device)
            masks = batch['mask']
            
            with torch.no_grad():
                outputs = model(images)
            
            # 处理模型输出
            if isinstance(outputs, tuple):
                preds = outputs[0]
            elif isinstance(outputs, dict):
                preds = outputs.get('mask', outputs.get('output', list(outputs.values())[0]))
            else:
                preds = outputs
            
            all_preds.append(preds.cpu().numpy())
            all_gts.append(masks.cpu().numpy())
        
        # 查找最佳阈值
        all_preds = np.concatenate([p.flatten() for p in all_preds])
        all_gts = np.concatenate([g.flatten() for g in all_gts])
        
        optimal_threshold = find_optimal_threshold(all_preds, all_gts)
        f1_optimal, prec, rec = compute_f1_score(all_preds, all_gts, threshold=optimal_threshold)
        f1_05, prec_05, rec_05 = compute_f1_score(all_preds, all_gts, threshold=0.5)
        
        print(f"\n最佳阈值: {optimal_threshold:.4f}")
        print(f"  - F1 @ optimal: {f1_optimal:.4f} (Prec: {prec:.4f}, Rec: {rec:.4f})")
        print(f"  - F1 @ 0.5:     {f1_05:.4f} (Prec: {prec_05:.4f}, Rec: {rec_05:.4f})")
        print(f"\n使用最佳阈值 {optimal_threshold:.4f} 进行可视化...\n")
        
        threshold = optimal_threshold
    
    # 第二阶段：可视化
    print(f"\n=== 阶段2：生成可视化图像（阈值={threshold:.4f}）===")
    count = 0
    
    for batch in tqdm(dataloader, desc='Visualizing'):
        if count >= num_samples:
            break
        
        images = batch['image'].to(device)
        masks = batch['mask']
        paths = batch.get('path', [f'sample_{i}' for i in range(len(images))])
        
        with torch.no_grad():
            outputs = model(images)
        
        # V1.1模型返回(mask_pred, boundary_pred, proj_feat)元组
        if isinstance(outputs, tuple):
            preds = outputs[0]  # 取mask_pred
        elif isinstance(outputs, dict):
            preds = outputs.get('mask', outputs.get('output', list(outputs.values())[0]))
        else:
            preds = outputs
        
        preds = preds.cpu().numpy()
        masks = masks.cpu().numpy()
        images = images.cpu().numpy()
        
        for i in range(len(images)):
            if count >= num_samples:
                break
            
            image = images[i].transpose(1, 2, 0)  # CHW -> HWC
            pred = preds[i, 0]
            gt = masks[i, 0]
            
            # 创建完整可视化
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            
            # 原图
            axes[0, 0].imshow(image)
            axes[0, 0].set_title('Original', fontsize=11)
            axes[0, 0].axis('off')
            
            # GT
            axes[0, 1].imshow(gt, cmap='gray')
            axes[0, 1].set_title('Ground Truth', fontsize=11)
            axes[0, 1].axis('off')
            
            # 预测热力图
            im = axes[0, 2].imshow(pred, cmap='hot', vmin=0, vmax=1)
            axes[0, 2].set_title('Prediction Heatmap', fontsize=11)
            axes[0, 2].axis('off')
            plt.colorbar(im, ax=axes[0, 2], fraction=0.046)
            
            # 二值mask
            pred_binary = (pred > threshold).astype(np.float32)
            axes[1, 0].imshow(pred_binary, cmap='gray')
            axes[1, 0].set_title(f'Prediction (thr={threshold:.2f})', fontsize=11)
            axes[1, 0].axis('off')
            
            # 热力图叠加
            overlay = create_heatmap_overlay((image * 255).astype(np.uint8), pred, 0.5)
            axes[1, 1].imshow(overlay)
            axes[1, 1].set_title('Heatmap Overlay', fontsize=11)
            axes[1, 1].axis('off')
            
            # 对比图
            comparison = create_comparison_image(image, pred, gt, threshold)
            axes[1, 2].imshow(comparison)
            axes[1, 2].set_title('Comparison (G=TP, R=FP, Y=FN)', fontsize=11)
            axes[1, 2].axis('off')
            
            plt.tight_layout()
            
            # 保存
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
    parser = argparse.ArgumentParser(description='V1.1 篡改检测可视化')
    
    parser.add_argument('--image', type=str, default=None, help='单张图像路径')
    parser.add_argument('--test_dir', type=str, default='../casia1', help='测试数据目录')
    parser.add_argument('--checkpoint', type=str, default='best_model.pth', help='模型检查点')
    parser.add_argument('--output_dir', type=str, default='visualizations', help='输出目录')
    parser.add_argument('--img_size', type=int, default=448, help='图像尺寸')
    parser.add_argument('--num_samples', type=int, default=20, help='可视化样本数')
    parser.add_argument('--threshold', type=float, default=0.5, help='二值化阈值（如果启用自动查找则会被覆盖）')
    parser.add_argument('--find_best_threshold', action='store_true', help='自动查找最佳阈值（推荐）')
    parser.add_argument('--device', type=str, default='cuda', help='设备')
    
    args = parser.parse_args()
    
    print(f"参数: test_dir={args.test_dir}, checkpoint={args.checkpoint}, num_samples={args.num_samples}")
    
    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")
    
    # 加载模型
    print("加载模型...")
    model = DINOv3ForgeryDetectorV2(img_size=args.img_size)
    
    if os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device)
        if 'model_state_dict' in ckpt:
            model.load_state_dict(ckpt['model_state_dict'])
        else:
            model.load_state_dict(ckpt)
        print(f"加载检查点: {args.checkpoint}")
    else:
        print(f"警告: 检查点不存在 {args.checkpoint}")
    
    model = model.to(device)
    model.eval()
    
    if args.image:
        # 单张可视化
        print(f"单张图像可视化: {args.image}")
        visualize_single(model, args.image, device, args.img_size, 
                        args.output_dir, args.threshold)
    else:
        # 批量可视化
        print(f"批量可视化: 从 {args.test_dir} 加载数据...")
        transform = PairTransform(img_size=args.img_size, split='test')
        dataset = CASIADataset(args.test_dir, split='test', transform=transform)
        print(f"数据集大小: {len(dataset)}")
        dataloader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=2)
        
        print(f"开始可视化 {args.num_samples} 个样本...")
        visualize_batch(model, dataloader, device, args.output_dir, 
                       args.num_samples, args.threshold,
                       find_best_threshold=args.find_best_threshold)
        print("可视化完成!")


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        import traceback
        print(f"\n错误: {e}")
        traceback.print_exc()
