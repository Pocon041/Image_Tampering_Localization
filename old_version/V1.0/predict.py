"""
预测和评估模块 - 模型推理、评估指标计算、可视化
"""

import os
import logging
from typing import Dict, List, Tuple, Optional
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import DINOv3ForgeryDetector
from utils import (
    ModelConfig, CASIADataset, PairTransform,
    load_config, save_results,
    compute_f1_score, compute_auc_score, find_optimal_threshold
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Evaluator:
    """模型评估器"""
    
    def __init__(
        self,
        model: nn.Module,
        test_loader: DataLoader,
        device: str = 'cuda'
    ):
        self.model = model.to(device)
        self.test_loader = test_loader
        self.device = device
        self.model.eval()
    
    @torch.no_grad()
    def get_all_predictions(self) -> Tuple[np.ndarray, np.ndarray]:
        """获取所有预测和真值"""
        all_preds = []
        all_targets = []
        
        for images, masks in self.test_loader:
            images = images.to(self.device)
            
            outputs = self.model(images)
            
            all_preds.append(outputs.cpu().numpy())
            all_targets.append(masks.numpy())
        
        predictions = np.concatenate(all_preds, axis=0)
        targets = np.concatenate(all_targets, axis=0)
        
        return predictions, targets
    
    def compute_metrics(self) -> Dict:
        """计算所有评估指标"""
        logger.info("计算评估指标...")
        
        predictions, targets = self.get_all_predictions()
        
        # 找到最优阈值
        optimal_threshold = find_optimal_threshold(predictions, targets)
        logger.info(f"最优阈值: {optimal_threshold:.4f}")
        
        # 计算F1分数
        f1, precision, recall = compute_f1_score(predictions, targets, optimal_threshold)
        
        # 计算AUC
        auc = compute_auc_score(predictions, targets)
        
        results = {
            'f1_score': f1,
            'auc_score': auc,
            'precision': precision,
            'recall': recall,
            'optimal_threshold': optimal_threshold,
            'num_test_images': len(predictions)
        }
        
        logger.info(f"F1 Score: {f1:.4f}")
        logger.info(f"AUC Score: {auc:.4f}")
        logger.info(f"Precision: {precision:.4f}")
        logger.info(f"Recall: {recall:.4f}")
        
        return results
    
    @torch.no_grad()
    def visualize_predictions(
        self,
        save_dir: str,
        num_samples: int = 10,
        threshold: Optional[float] = None
    ):
        """可视化预测结果"""
        os.makedirs(save_dir, exist_ok=True)
        
        if threshold is None:
            predictions, targets = self.get_all_predictions()
            threshold = find_optimal_threshold(predictions, targets)
        
        sample_count = 0
        
        for batch_idx, (images, masks) in enumerate(self.test_loader):
            if sample_count >= num_samples:
                break
            
            images = images.to(self.device)
            outputs = self.model(images)
            
            for i in range(images.shape[0]):
                if sample_count >= num_samples:
                    break
                
                # 获取单个样本
                img = images[i].cpu().numpy().transpose(1, 2, 0)
                mask = masks[i, 0].numpy()
                pred = outputs[i, 0].cpu().numpy()
                pred_binary = (pred > threshold).astype(np.float32)
                
                # 创建可视化
                fig, axes = plt.subplots(1, 4, figsize=(16, 4))
                
                axes[0].imshow(img)
                axes[0].set_title('Input Image')
                axes[0].axis('off')
                
                axes[1].imshow(mask, cmap='gray')
                axes[1].set_title('Ground Truth')
                axes[1].axis('off')
                
                axes[2].imshow(pred, cmap='hot')
                axes[2].set_title('Prediction (Probability)')
                axes[2].axis('off')
                
                axes[3].imshow(pred_binary, cmap='gray')
                axes[3].set_title(f'Prediction (Threshold={threshold:.2f})')
                axes[3].axis('off')
                
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, f'sample_{sample_count:03d}.png'), dpi=150)
                plt.close()
                
                sample_count += 1
        
        logger.info(f"保存了 {sample_count} 个可视化样本到 {save_dir}")


def predict_single_image(
    model: nn.Module,
    image_path: str,
    device: str = 'cuda',
    img_size: int = 448
) -> np.ndarray:
    """
    对单张图像进行预测
    
    Args:
        model: 模型
        image_path: 图像路径
        device: 设备
        img_size: 图像大小
    
    Returns:
        预测概率图 (H, W)
    """
    model.eval()
    model.to(device)
    
    # 加载和预处理图像
    image = Image.open(image_path).convert('RGB')
    original_size = image.size
    
    # 调整大小
    image = image.resize((img_size, img_size), Image.BILINEAR)
    
    # 转换为张量
    import torchvision.transforms.functional as TF
    image_tensor = TF.to_tensor(image).unsqueeze(0).to(device)
    
    # 预测
    with torch.no_grad():
        output = model(image_tensor)
    
    # 转换为numpy
    pred = output[0, 0].cpu().numpy()
    
    # 调整回原始大小
    pred_image = Image.fromarray((pred * 255).astype(np.uint8))
    pred_image = pred_image.resize(original_size, Image.BILINEAR)
    pred = np.array(pred_image) / 255.0
    
    return pred


def main():
    """主评估函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='评估图像篡改定位模型')
    parser.add_argument('--test_dir', type=str, default='casia1', help='测试数据目录')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pth', help='模型检查点')
    parser.add_argument('--config', type=str, default='checkpoints/config.json', help='配置文件')
    parser.add_argument('--output_dir', type=str, default='results', help='输出目录')
    parser.add_argument('--batch_size', type=int, default=8, help='批次大小')
    parser.add_argument('--device', type=str, default='cuda', help='设备')
    parser.add_argument('--visualize', action='store_true', help='是否生成可视化')
    parser.add_argument('--num_vis', type=int, default=20, help='可视化样本数')
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载配置
    if os.path.exists(args.config):
        config = load_config(args.config)
        model_config = ModelConfig(**config['model'])
    else:
        model_config = ModelConfig()
    
    # 创建测试数据加载器
    logger.info("加载测试数据集...")
    test_transform = PairTransform(img_size=model_config.img_size, split='test')
    test_dataset = CASIADataset(args.test_dir, split='test', transform=test_transform)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4
    )
    
    # 创建模型
    logger.info("加载模型...")
    device = args.device if torch.cuda.is_available() else 'cpu'
    model = DINOv3ForgeryDetector(
        backbone_name=model_config.backbone_name,
        img_size=model_config.img_size,
        freeze_backbone=True
    )
    
    # 加载权重
    if os.path.exists(args.checkpoint):
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info(f"加载检查点: {args.checkpoint}")
    else:
        logger.warning(f"检查点不存在: {args.checkpoint}，使用随机初始化的模型")
    
    # 创建评估器
    evaluator = Evaluator(model, test_loader, device)
    
    # 计算指标
    results = evaluator.compute_metrics()
    
    # 保存结果
    save_results(results, os.path.join(args.output_dir, 'evaluation_results.json'))
    
    # 可视化
    if args.visualize:
        vis_dir = os.path.join(args.output_dir, 'visualizations')
        evaluator.visualize_predictions(
            save_dir=vis_dir,
            num_samples=args.num_vis,
            threshold=results['optimal_threshold']
        )
    
    logger.info("评估完成！")
    print("\n" + "="*50)
    print("评估结果:")
    print(f"  F1 Score:   {results['f1_score']:.4f}")
    print(f"  AUC Score:  {results['auc_score']:.4f}")
    print(f"  Precision:  {results['precision']:.4f}")
    print(f"  Recall:     {results['recall']:.4f}")
    print(f"  Threshold:  {results['optimal_threshold']:.4f}")
    print("="*50)


if __name__ == '__main__':
    main()
