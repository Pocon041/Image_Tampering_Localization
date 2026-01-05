"""
预测与可视化模块
- 单张/批量图像推理
- 篡改区域可视化
- 评估指标计算
- 结果导出
"""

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

from model import MultiModalForgeryDetector
from utils import (
    ModelConfig, CASIADataset, TestTransform,
    load_config, save_results,
    compute_pixel_metrics, compute_auc, find_optimal_threshold
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class Predictor:
    """预测器"""
    
    def __init__(
        self,
        model: nn.Module,
        device: str = 'cuda',
        img_size: int = 512,
        threshold: float = 0.5
    ):
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.img_size = img_size
        self.threshold = threshold
    
    @torch.no_grad()
    def predict_single(self, image_path: str) -> Dict:
        """
        对单张图像进行预测
        
        Args:
            image_path: 图像路径
        
        Returns:
            包含预测结果的字典
        """
        # 加载图像
        image = Image.open(image_path).convert('RGB')
        original_size = image.size  # (W, H)
        
        # 预处理
        image_resized = image.resize((self.img_size, self.img_size), Image.BILINEAR)
        image_tensor = TF.to_tensor(image_resized).unsqueeze(0).to(self.device)
        
        # 推理
        outputs = self.model(image_tensor)
        
        # 获取预测
        mask_prob = outputs['mask'][0, 0].cpu().numpy()
        boundary_prob = outputs['boundary'][0, 0].cpu().numpy()
        gates = outputs['gates'][0].cpu().numpy()
        
        # 调整回原始尺寸
        mask_prob_full = np.array(Image.fromarray(
            (mask_prob * 255).astype(np.uint8)
        ).resize(original_size, Image.BILINEAR)) / 255.0
        
        # 二值化
        mask_binary = (mask_prob_full > self.threshold).astype(np.uint8)
        
        return {
            'image_path': image_path,
            'original_size': original_size,
            'mask_prob': mask_prob_full,
            'mask_binary': mask_binary,
            'boundary_prob': boundary_prob,
            'gates': gates,
            'threshold': self.threshold
        }
    
    @torch.no_grad()
    def predict_batch(self, dataloader: DataLoader) -> Tuple[np.ndarray, np.ndarray, List]:
        """
        批量预测
        
        Returns:
            all_preds: 所有预测
            all_targets: 所有真值
            all_paths: 所有路径
        """
        all_preds = []
        all_targets = []
        all_paths = []
        all_gates = []
        
        for batch in dataloader:
            images = batch['image'].to(self.device)
            masks = batch['mask']
            paths = batch['path']
            
            outputs = self.model(images)
            
            pred = outputs['mask'].cpu().numpy()
            target = masks.numpy()
            gates = outputs['gates'].cpu().numpy()
            
            all_preds.append(pred)
            all_targets.append(target)
            all_paths.extend(paths)
            all_gates.append(gates)
        
        all_preds = np.concatenate(all_preds, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)
        all_gates = np.concatenate(all_gates, axis=0)
        
        return all_preds, all_targets, all_paths, all_gates


class Visualizer:
    """可视化器"""
    
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        
        # 颜色映射
        self.colors = {
            'tp': [0, 255, 0],      # 真阳性 - 绿色
            'fp': [255, 0, 0],      # 假阳性 - 红色
            'fn': [255, 255, 0],    # 假阴性 - 黄色
            'tn': [0, 0, 0]         # 真阴性 - 黑色（透明）
        }
    
    def visualize_prediction(
        self,
        image: np.ndarray,
        pred_prob: np.ndarray,
        gt_mask: Optional[np.ndarray] = None,
        gates: Optional[np.ndarray] = None,
        save_path: Optional[str] = None,
        show: bool = False
    ):
        """
        可视化单张预测结果
        
        Args:
            image: 原始图像 (H, W, 3) 或 PIL Image
            pred_prob: 预测概率图 (H, W)
            gt_mask: 真值mask (H, W)，可选
            gates: 门控权重 [RGB, SRM, DCT]，可选
            save_path: 保存路径
            show: 是否显示
        """
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        # 二值化预测
        pred_binary = (pred_prob > self.threshold).astype(np.float32)
        
        # 确定子图数量
        n_cols = 3 if gt_mask is None else 4
        if gates is not None:
            n_cols += 1
        
        fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4))
        
        idx = 0
        
        # 原图
        axes[idx].imshow(image)
        axes[idx].set_title('Original Image', fontsize=10)
        axes[idx].axis('off')
        idx += 1
        
        # 预测概率图
        im = axes[idx].imshow(pred_prob, cmap='hot', vmin=0, vmax=1)
        axes[idx].set_title('Prediction (Probability)', fontsize=10)
        axes[idx].axis('off')
        plt.colorbar(im, ax=axes[idx], fraction=0.046)
        idx += 1
        
        # 预测二值图
        axes[idx].imshow(pred_binary, cmap='gray')
        axes[idx].set_title(f'Prediction (Thr={self.threshold:.2f})', fontsize=10)
        axes[idx].axis('off')
        idx += 1
        
        # 如果有GT，显示对比
        if gt_mask is not None:
            # 创建对比图
            comparison = self._create_comparison_map(pred_binary, gt_mask)
            axes[idx].imshow(comparison)
            axes[idx].set_title('Comparison (GT vs Pred)', fontsize=10)
            axes[idx].axis('off')
            
            # 添加图例
            legend_patches = [
                mpatches.Patch(color=np.array(self.colors['tp'])/255, label='TP (Hit)'),
                mpatches.Patch(color=np.array(self.colors['fp'])/255, label='FP (False Alarm)'),
                mpatches.Patch(color=np.array(self.colors['fn'])/255, label='FN (Miss)')
            ]
            axes[idx].legend(handles=legend_patches, loc='lower right', fontsize=6)
            idx += 1
        
        # 门控权重柱状图
        if gates is not None:
            branch_names = ['RGB', 'SRM', 'DCT']
            colors = ['#3498db', '#e74c3c', '#2ecc71']
            bars = axes[idx].bar(branch_names, gates, color=colors)
            axes[idx].set_ylim(0, 1)
            axes[idx].set_title('Branch Weights', fontsize=10)
            axes[idx].set_ylabel('Weight')
            
            # 在柱子上显示数值
            for bar, val in zip(bars, gates):
                axes[idx].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                              f'{val:.3f}', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"保存可视化: {save_path}")
        
        if show:
            plt.show()
        
        plt.close()
    
    def _create_comparison_map(self, pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
        """创建预测与真值的对比图"""
        H, W = pred.shape
        comparison = np.zeros((H, W, 3), dtype=np.uint8)
        
        # TP: pred=1, gt=1 -> 绿色
        tp_mask = (pred == 1) & (gt == 1)
        comparison[tp_mask] = self.colors['tp']
        
        # FP: pred=1, gt=0 -> 红色
        fp_mask = (pred == 1) & (gt == 0)
        comparison[fp_mask] = self.colors['fp']
        
        # FN: pred=0, gt=1 -> 黄色
        fn_mask = (pred == 0) & (gt == 1)
        comparison[fn_mask] = self.colors['fn']
        
        return comparison
    
    def create_overlay(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        alpha: float = 0.5,
        color: Tuple[int, int, int] = (255, 0, 0)
    ) -> np.ndarray:
        """
        在原图上叠加篡改区域
        
        Args:
            image: 原始图像 (H, W, 3)
            mask: 二值mask (H, W)
            alpha: 透明度
            color: 叠加颜色 (R, G, B)
        
        Returns:
            叠加后的图像
        """
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        overlay = image.copy()
        
        # 创建彩色mask
        colored_mask = np.zeros_like(image)
        colored_mask[mask > 0] = color
        
        # 混合
        mask_3ch = np.stack([mask] * 3, axis=-1)
        overlay = np.where(
            mask_3ch > 0,
            (1 - alpha) * image + alpha * colored_mask,
            image
        ).astype(np.uint8)
        
        return overlay


class Evaluator:
    """评估器"""
    
    def __init__(self, predictor: Predictor, visualizer: Visualizer):
        self.predictor = predictor
        self.visualizer = visualizer
    
    def evaluate_dataset(
        self,
        dataloader: DataLoader,
        output_dir: str,
        num_visualize: int = 20
    ) -> Dict:
        """
        评估整个数据集
        
        Args:
            dataloader: 数据加载器
            output_dir: 输出目录
            num_visualize: 可视化样本数
        
        Returns:
            评估结果字典
        """
        os.makedirs(output_dir, exist_ok=True)
        vis_dir = os.path.join(output_dir, 'visualizations')
        os.makedirs(vis_dir, exist_ok=True)
        
        logger.info("开始评估...")
        
        # 批量预测
        all_preds, all_targets, all_paths, all_gates = self.predictor.predict_batch(dataloader)
        
        # 找最优阈值
        optimal_threshold = find_optimal_threshold(all_preds, all_targets)
        logger.info(f"最优阈值: {optimal_threshold:.4f}")
        
        # 计算指标
        metrics = compute_pixel_metrics(all_preds, all_targets, threshold=optimal_threshold)
        metrics['auc'] = compute_auc(all_preds, all_targets)
        metrics['optimal_threshold'] = optimal_threshold
        metrics['num_samples'] = len(all_paths)
        
        # 计算平均门控权重
        avg_gates = all_gates.mean(axis=0)
        metrics['avg_gate_rgb'] = float(avg_gates[0])
        metrics['avg_gate_srm'] = float(avg_gates[1])
        metrics['avg_gate_dct'] = float(avg_gates[2])
        
        # 打印结果
        print("\n" + "=" * 50)
        print("评估结果")
        print("=" * 50)
        print(f"样本数:    {metrics['num_samples']}")
        print(f"F1 Score:  {metrics['f1']:.4f}")
        print(f"AUC:       {metrics['auc']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"IoU:       {metrics['iou']:.4f}")
        print(f"Threshold: {metrics['optimal_threshold']:.4f}")
        print("-" * 50)
        print(f"门控权重 - RGB: {avg_gates[0]:.3f}, SRM: {avg_gates[1]:.3f}, DCT: {avg_gates[2]:.3f}")
        print("=" * 50)
        
        # 可视化
        self.visualizer.threshold = optimal_threshold
        
        logger.info(f"生成 {num_visualize} 个可视化样本...")
        
        for i in range(min(num_visualize, len(all_paths))):
            # 加载原图
            image = Image.open(all_paths[i]).convert('RGB')
            image_resized = image.resize(
                (all_preds.shape[3], all_preds.shape[2]), 
                Image.BILINEAR
            )
            
            self.visualizer.visualize_prediction(
                image=np.array(image_resized),
                pred_prob=all_preds[i, 0],
                gt_mask=all_targets[i, 0],
                gates=all_gates[i],
                save_path=os.path.join(vis_dir, f'sample_{i:03d}.png')
            )
        
        # 保存结果
        save_results(metrics, os.path.join(output_dir, 'evaluation_results.json'))
        
        return metrics


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='篡改检测预测与评估')
    
    parser.add_argument('--mode', type=str, default='evaluate',
                        choices=['single', 'evaluate'],
                        help='运行模式: single(单张) 或 evaluate(数据集评估)')
    parser.add_argument('--image', type=str, default=None,
                        help='单张图像路径 (mode=single时使用)')
    parser.add_argument('--test_dir', type=str, default='../casia1',
                        help='测试数据目录')
    parser.add_argument('--checkpoint', type=str, default='outputs/best_model.pth',
                        help='模型检查点路径')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='输出目录')
    parser.add_argument('--img_size', type=int, default=512,
                        help='图像尺寸')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='批次大小')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='二值化阈值')
    parser.add_argument('--num_vis', type=int, default=20,
                        help='可视化样本数')
    parser.add_argument('--device', type=str, default='cuda',
                        help='设备')
    
    args = parser.parse_args()
    
    # 设备
    device = args.device if torch.cuda.is_available() else 'cpu'
    
    # 创建模型
    logger.info("加载模型...")
    model = MultiModalForgeryDetector(base_channels=256)
    
    # 加载权重
    if os.path.exists(args.checkpoint):
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info(f"加载检查点: {args.checkpoint}")
        
        if 'metrics' in checkpoint:
            logger.info(f"检查点指标 - F1: {checkpoint['metrics'].get('f1', 'N/A')}")
    else:
        logger.warning(f"检查点不存在: {args.checkpoint}")
    
    # 创建预测器和可视化器
    predictor = Predictor(model, device, args.img_size, args.threshold)
    visualizer = Visualizer(args.threshold)
    
    if args.mode == 'single':
        # 单张图像预测
        if args.image is None:
            logger.error("请指定 --image 参数")
            return
        
        result = predictor.predict_single(args.image)
        
        # 加载原图并可视化
        image = Image.open(args.image).convert('RGB')
        
        os.makedirs(args.output_dir, exist_ok=True)
        save_path = os.path.join(args.output_dir, 'prediction.png')
        
        visualizer.visualize_prediction(
            image=image,
            pred_prob=result['mask_prob'],
            gates=result['gates'],
            save_path=save_path,
            show=True
        )
        
        # 保存叠加图
        overlay = visualizer.create_overlay(
            np.array(image),
            result['mask_binary'],
            alpha=0.5,
            color=(255, 0, 0)
        )
        Image.fromarray(overlay).save(os.path.join(args.output_dir, 'overlay.png'))
        
        print(f"\n门控权重: RGB={result['gates'][0]:.3f}, "
              f"SRM={result['gates'][1]:.3f}, DCT={result['gates'][2]:.3f}")
        
    else:
        # 数据集评估
        logger.info("加载测试数据集...")
        
        test_transform = TestTransform(img_size=args.img_size)
        test_dataset = CASIADataset(
            args.test_dir, split='test',
            transform=test_transform, img_size=args.img_size
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=4
        )
        
        evaluator = Evaluator(predictor, visualizer)
        metrics = evaluator.evaluate_dataset(
            test_loader,
            args.output_dir,
            num_visualize=args.num_vis
        )


if __name__ == '__main__':
    main()
