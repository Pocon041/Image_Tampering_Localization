"""
F2.0 预测与可视化模块
- 单张/批量推理
- 篡改区域可视化
- 评估指标计算
- 门控权重分析
"""

'''
# 评估整个数据集
python predict.py --mode evaluate --test_dir ../casia1 --checkpoint outputs/best_model.pth

# 单张图像预测
python predict.py --mode single --image path/to/image.jpg --checkpoint outputs/best_model.pth
'''

import os
import argparse
import logging
from typing import Dict, List, Tuple, Optional
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.transforms.functional as TF

from model import DINOv3ForgeryDetector
from utils import (
    ModelConfig, CASIADataset, TestTransform,
    load_config, save_results,
    compute_metrics, compute_auc, find_optimal_threshold
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class Predictor:
    """预测器"""
    
    def __init__(self, model: nn.Module, device: str = 'cuda',
                 img_size: int = 518, threshold: float = 0.5):
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.img_size = img_size
        self.threshold = threshold
    
    @torch.no_grad()
    def predict_single(self, image_path: str) -> Dict:
        """单张图像预测"""
        image = Image.open(image_path).convert('RGB')
        original_size = image.size  # (W, H)
        
        # 预处理
        image_resized = image.resize((self.img_size, self.img_size), Image.BILINEAR)
        image_tensor = TF.to_tensor(image_resized).unsqueeze(0).to(self.device)
        
        # 推理
        outputs = self.model(image_tensor)
        
        # 提取结果
        mask_prob = outputs['mask'][0, 0].cpu().numpy()
        boundary_prob = outputs['boundary'][0, 0].cpu().numpy()
        gates = outputs['gates'][0].cpu().numpy()
        
        # 恢复原始尺寸
        mask_full = np.array(Image.fromarray(
            (mask_prob * 255).astype(np.uint8)
        ).resize(original_size, Image.BILINEAR)) / 255.0
        
        mask_binary = (mask_full > self.threshold).astype(np.uint8)
        
        return {
            'image_path': image_path,
            'original_size': original_size,
            'mask_prob': mask_full,
            'mask_binary': mask_binary,
            'boundary_prob': boundary_prob,
            'gates': gates,
            'threshold': self.threshold
        }
    
    @torch.no_grad()
    def predict_batch(self, dataloader: DataLoader) -> Tuple[np.ndarray, np.ndarray, List, np.ndarray]:
        """批量预测"""
        all_preds, all_targets, all_paths, all_gates = [], [], [], []
        
        for batch in dataloader:
            images = batch['image'].to(self.device)
            masks = batch['mask']
            paths = batch['path']
            
            outputs = self.model(images)
            
            all_preds.append(outputs['mask'].cpu().numpy())
            all_targets.append(masks.numpy())
            all_paths.extend(paths)
            all_gates.append(outputs['gates'].cpu().numpy())
        
        return (np.concatenate(all_preds, 0), np.concatenate(all_targets, 0),
                all_paths, np.concatenate(all_gates, 0))


class Visualizer:
    """可视化器"""
    
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.colors = {
            'tp': [0, 255, 0],    # 绿
            'fp': [255, 0, 0],    # 红
            'fn': [255, 255, 0],  # 黄
        }
    
    def visualize(self, image: np.ndarray, pred_prob: np.ndarray,
                  gt_mask: Optional[np.ndarray] = None,
                  gates: Optional[np.ndarray] = None,
                  save_path: Optional[str] = None, show: bool = False):
        """可视化预测结果"""
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        pred_binary = (pred_prob > self.threshold).astype(np.float32)
        
        n_cols = 3 if gt_mask is None else 4
        if gates is not None:
            n_cols += 1
        
        fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4))
        idx = 0
        
        # 原图
        axes[idx].imshow(image)
        axes[idx].set_title('Original')
        axes[idx].axis('off')
        idx += 1
        
        # 概率图
        im = axes[idx].imshow(pred_prob, cmap='hot', vmin=0, vmax=1)
        axes[idx].set_title('Probability')
        axes[idx].axis('off')
        plt.colorbar(im, ax=axes[idx], fraction=0.046)
        idx += 1
        
        # 二值预测
        axes[idx].imshow(pred_binary, cmap='gray')
        axes[idx].set_title(f'Prediction (thr={self.threshold:.2f})')
        axes[idx].axis('off')
        idx += 1
        
        # GT对比
        if gt_mask is not None:
            comparison = self._create_comparison(pred_binary, gt_mask)
            axes[idx].imshow(comparison)
            axes[idx].set_title('Comparison')
            axes[idx].axis('off')
            
            legend = [
                mpatches.Patch(color=np.array(self.colors['tp'])/255, label='TP'),
                mpatches.Patch(color=np.array(self.colors['fp'])/255, label='FP'),
                mpatches.Patch(color=np.array(self.colors['fn'])/255, label='FN')
            ]
            axes[idx].legend(handles=legend, loc='lower right', fontsize=6)
            idx += 1
        
        # 门控权重
        if gates is not None:
            names = ['Backbone', 'SRM', 'Freq']
            colors = ['#3498db', '#e74c3c', '#2ecc71']
            bars = axes[idx].bar(names, gates, color=colors)
            axes[idx].set_ylim(0, 1)
            axes[idx].set_title('Gate Weights')
            for bar, val in zip(bars, gates):
                axes[idx].text(bar.get_x() + bar.get_width()/2, val + 0.02,
                              f'{val:.3f}', ha='center', fontsize=8)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        if show:
            plt.show()
        plt.close()
    
    def _create_comparison(self, pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
        """创建对比图"""
        H, W = pred.shape
        comp = np.zeros((H, W, 3), dtype=np.uint8)
        
        comp[(pred == 1) & (gt == 1)] = self.colors['tp']
        comp[(pred == 1) & (gt == 0)] = self.colors['fp']
        comp[(pred == 0) & (gt == 1)] = self.colors['fn']
        
        return comp
    
    def create_overlay(self, image: np.ndarray, mask: np.ndarray,
                       alpha: float = 0.5, color: Tuple = (255, 0, 0)) -> np.ndarray:
        """创建叠加图"""
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        overlay = image.copy()
        colored = np.zeros_like(image)
        colored[mask > 0] = color
        
        mask_3ch = np.stack([mask] * 3, axis=-1)
        overlay = np.where(mask_3ch > 0,
                          ((1-alpha) * image + alpha * colored).astype(np.uint8),
                          image)
        return overlay


class Evaluator:
    """评估器"""
    
    def __init__(self, predictor: Predictor, visualizer: Visualizer):
        self.predictor = predictor
        self.visualizer = visualizer
    
    def evaluate(self, dataloader: DataLoader, output_dir: str,
                 num_vis: int = 20) -> Dict:
        """评估数据集"""
        os.makedirs(output_dir, exist_ok=True)
        vis_dir = os.path.join(output_dir, 'visualizations')
        os.makedirs(vis_dir, exist_ok=True)
        
        logger.info("批量预测...")
        preds, targets, paths, gates = self.predictor.predict_batch(dataloader)
        
        # 最优阈值
        threshold = find_optimal_threshold(preds, targets)
        logger.info(f"最优阈值: {threshold:.4f}")
        
        # 指标
        metrics = compute_metrics(preds, targets, threshold)
        metrics['auc'] = compute_auc(preds, targets)
        metrics['threshold'] = threshold
        metrics['num_samples'] = len(paths)
        
        # 门控统计
        avg_gates = gates.mean(axis=0)
        metrics['gate_backbone'] = float(avg_gates[0])
        metrics['gate_srm'] = float(avg_gates[1])
        metrics['gate_freq'] = float(avg_gates[2])
        
        # 打印
        print("\n" + "=" * 50)
        print("F2.0 评估结果")
        print("=" * 50)
        print(f"样本数:     {metrics['num_samples']}")
        print(f"F1 Score:   {metrics['f1']:.4f}")
        print(f"AUC:        {metrics['auc']:.4f}")
        print(f"Precision:  {metrics['precision']:.4f}")
        print(f"Recall:     {metrics['recall']:.4f}")
        print(f"IoU:        {metrics['iou']:.4f}")
        print(f"Threshold:  {threshold:.4f}")
        print("-" * 50)
        print(f"门控权重 - Backbone: {avg_gates[0]:.3f}, SRM: {avg_gates[1]:.3f}, Freq: {avg_gates[2]:.3f}")
        print("=" * 50)
        
        # 可视化
        self.visualizer.threshold = threshold
        logger.info(f"生成 {num_vis} 个可视化...")
        
        for i in range(min(num_vis, len(paths))):
            img = Image.open(paths[i]).convert('RGB')
            img_resized = img.resize((preds.shape[3], preds.shape[2]), Image.BILINEAR)
            
            self.visualizer.visualize(
                np.array(img_resized),
                preds[i, 0],
                targets[i, 0],
                gates[i],
                os.path.join(vis_dir, f'sample_{i:03d}.png')
            )
        
        save_results(metrics, os.path.join(output_dir, 'results.json'))
        
        # 门控分布分析
        self._analyze_gates(gates, output_dir)
        
        return metrics
    
    def _analyze_gates(self, gates: np.ndarray, output_dir: str):
        """分析门控权重分布"""
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        names = ['Backbone', 'SRM', 'Freq']
        colors = ['#3498db', '#e74c3c', '#2ecc71']
        
        for i, (name, color) in enumerate(zip(names, colors)):
            axes[i].hist(gates[:, i], bins=30, color=color, alpha=0.7)
            axes[i].axvline(gates[:, i].mean(), color='black', linestyle='--',
                           label=f'Mean: {gates[:, i].mean():.3f}')
            axes[i].set_title(f'{name} Gate Distribution')
            axes[i].set_xlabel('Weight')
            axes[i].set_ylabel('Count')
            axes[i].legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'gate_distribution.png'), dpi=150)
        plt.close()


def main():
    parser = argparse.ArgumentParser(description='F2.0 预测与评估')
    
    parser.add_argument('--mode', type=str, default='evaluate',
                        choices=['single', 'evaluate'])
    parser.add_argument('--image', type=str, default=None)
    parser.add_argument('--test_dir', type=str, default='../casia1')
    parser.add_argument('--checkpoint', type=str, default='outputs/best_model.pth')
    parser.add_argument('--output_dir', type=str, default='results')
    parser.add_argument('--img_size', type=int, default=448)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--num_vis', type=int, default=20)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--backbone', type=str, default='timm/vit_base_patch16_dinov3.lvd1689m')
    
    args = parser.parse_args()
    
    device = args.device if torch.cuda.is_available() else 'cpu'
    
    # 加载模型
    logger.info("加载模型...")
    model = DINOv3ForgeryDetector(
        backbone_name=args.backbone,
        img_size=args.img_size,
        freeze_backbone=True
    )
    
    if os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        logger.info(f"加载: {args.checkpoint}")
        if 'metrics' in ckpt:
            logger.info(f"检查点 F1: {ckpt['metrics'].get('f1', 'N/A')}")
    else:
        logger.warning(f"检查点不存在: {args.checkpoint}")
    
    predictor = Predictor(model, device, args.img_size, args.threshold)
    visualizer = Visualizer(args.threshold)
    
    if args.mode == 'single':
        if not args.image:
            logger.error("请指定 --image")
            return
        
        result = predictor.predict_single(args.image)
        
        os.makedirs(args.output_dir, exist_ok=True)
        
        image = Image.open(args.image).convert('RGB')
        visualizer.visualize(
            image, result['mask_prob'], gates=result['gates'],
            save_path=os.path.join(args.output_dir, 'prediction.png'),
            show=True
        )
        
        # 叠加图
        overlay = visualizer.create_overlay(
            np.array(image), result['mask_binary'], 0.5, (255, 0, 0)
        )
        Image.fromarray(overlay).save(os.path.join(args.output_dir, 'overlay.png'))
        
        print(f"\n门控权重: Backbone={result['gates'][0]:.3f}, "
              f"SRM={result['gates'][1]:.3f}, Freq={result['gates'][2]:.3f}")
        
    else:
        logger.info("加载测试数据...")
        
        transform = TestTransform(args.img_size)
        dataset = CASIADataset(args.test_dir, 'test', transform, args.img_size)
        loader = DataLoader(dataset, args.batch_size, shuffle=False, num_workers=4)
        
        evaluator = Evaluator(predictor, visualizer)
        evaluator.evaluate(loader, args.output_dir, args.num_vis)


if __name__ == '__main__':
    main()
