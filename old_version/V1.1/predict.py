"""
预测模块 V1.1 - 支持边界检测输出
"""

import os
import sys
import argparse
import numpy as np
from PIL import Image
from typing import Tuple, Optional
from tqdm import tqdm

import torch
import torchvision.transforms.functional as TF

# 添加父目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import DINOv3ForgeryDetectorV2
from utils import (
    ModelConfig, load_config, create_dataloaders,
    compute_f1_score, compute_auc_score, find_optimal_threshold
)


class ForgeryPredictorV2:
    """篡改检测预测器 V1.1（支持边界输出）"""
    
    def __init__(
        self,
        model_path: str,
        device: str = 'cuda',
        img_size: int = 448
    ):
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.img_size = img_size
        
        # 加载模型
        self.model = DINOv3ForgeryDetectorV2(
            img_size=img_size,
            freeze_backbone=True
        )
        
        checkpoint = torch.load(model_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        
        self.model.to(self.device)
        self.model.eval()
        
        print(f"模型加载完成: {model_path}")
        print(f"设备: {self.device}")
    
    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """预处理图像"""
        image = image.convert('RGB')
        image = TF.resize(image, (self.img_size, self.img_size))
        image = TF.to_tensor(image)
        return image.unsqueeze(0)
    
    @torch.no_grad()
    def predict(self, image: Image.Image) -> Tuple[np.ndarray, np.ndarray]:
        """
        预测单张图像
        
        Returns:
            mask: 篡改区域预测 (H, W)
            boundary: 边界预测 (H, W)
        """
        input_tensor = self.preprocess(image).to(self.device)
        mask_pred, boundary_pred, _ = self.model(input_tensor)  # 忽略对比特征
        
        mask = mask_pred.squeeze().cpu().numpy()
        boundary = boundary_pred.squeeze().cpu().numpy()
        
        return mask, boundary
    
    @torch.no_grad()
    def predict_file(
        self,
        image_path: str,
        output_dir: Optional[str] = None,
        threshold: float = 0.5
    ) -> Tuple[np.ndarray, np.ndarray]:
        """预测单个文件并可选保存结果"""
        image = Image.open(image_path).convert('RGB')
        original_size = image.size
        
        mask, boundary = self.predict(image)
        
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            base_name = os.path.splitext(os.path.basename(image_path))[0]
            
            # 保存概率图
            mask_img = Image.fromarray((mask * 255).astype(np.uint8))
            mask_img = mask_img.resize(original_size, Image.BILINEAR)
            mask_img.save(os.path.join(output_dir, f'{base_name}_mask_prob.png'))
            
            # 保存二值化掩码
            mask_binary = (mask > threshold).astype(np.uint8) * 255
            mask_binary_img = Image.fromarray(mask_binary)
            mask_binary_img = mask_binary_img.resize(original_size, Image.NEAREST)
            mask_binary_img.save(os.path.join(output_dir, f'{base_name}_mask_binary.png'))
            
            # 保存边界预测
            boundary_img = Image.fromarray((boundary * 255).astype(np.uint8))
            boundary_img = boundary_img.resize(original_size, Image.BILINEAR)
            boundary_img.save(os.path.join(output_dir, f'{base_name}_boundary.png'))
            
            # 保存叠加可视化
            self._save_overlay(image, mask, boundary, output_dir, base_name, threshold)
        
        return mask, boundary
    
    def _save_overlay(
        self,
        image: Image.Image,
        mask: np.ndarray,
        boundary: np.ndarray,
        output_dir: str,
        base_name: str,
        threshold: float
    ):
        """保存叠加可视化"""
        # 调整到原始尺寸
        original_size = image.size
        mask_resized = np.array(Image.fromarray((mask * 255).astype(np.uint8)).resize(original_size, Image.BILINEAR)) / 255.0
        boundary_resized = np.array(Image.fromarray((boundary * 255).astype(np.uint8)).resize(original_size, Image.BILINEAR)) / 255.0
        
        img_array = np.array(image).astype(np.float32) / 255.0
        
        # 创建叠加图（红色=篡改区域，绿色=边界）
        overlay = img_array.copy()
        
        # 篡改区域用红色
        mask_binary = mask_resized > threshold
        overlay[mask_binary, 0] = np.clip(overlay[mask_binary, 0] + 0.4, 0, 1)
        overlay[mask_binary, 1] = overlay[mask_binary, 1] * 0.7
        overlay[mask_binary, 2] = overlay[mask_binary, 2] * 0.7
        
        # 边界用绿色
        boundary_binary = boundary_resized > 0.3
        overlay[boundary_binary, 0] = overlay[boundary_binary, 0] * 0.7
        overlay[boundary_binary, 1] = np.clip(overlay[boundary_binary, 1] + 0.5, 0, 1)
        overlay[boundary_binary, 2] = overlay[boundary_binary, 2] * 0.7
        
        overlay_img = Image.fromarray((overlay * 255).astype(np.uint8))
        overlay_img.save(os.path.join(output_dir, f'{base_name}_overlay.png'))


def evaluate_on_dataset(
    model_path: str,
    test_dir: str,
    device: str = 'cuda',
    batch_size: int = 8
) -> dict:
    """在数据集上评估模型"""
    
    print(f"\n{'='*60}")
    print("V1.1 模型评估（带边界检测）")
    print(f"{'='*60}")
    
    # 加载模型
    model = DINOv3ForgeryDetectorV2(img_size=448, freeze_backbone=True)
    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    # 创建数据加载器
    _, test_loader = create_dataloaders(
        train_dir=test_dir,  # 不使用
        test_dir=test_dir,
        batch_size=batch_size,
        img_size=448
    )
    
    print(f"测试集大小: {len(test_loader.dataset)}")
    
    all_mask_preds = []
    all_boundary_preds = []
    all_targets = []
    
    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc='评估中'):
            images = images.to(device)
            mask_pred, boundary_pred, _ = model(images)  # 忽略对比特征
            
            for i in range(mask_pred.shape[0]):
                pred_flat = mask_pred[i].cpu().numpy().flatten()
                boundary_flat = boundary_pred[i].cpu().numpy().flatten()
                target_flat = masks[i].cpu().numpy().flatten()
                
                # 采样以加速
                if len(pred_flat) > 10000:
                    idx = np.random.choice(len(pred_flat), 10000, replace=False)
                    pred_flat = pred_flat[idx]
                    boundary_flat = boundary_flat[idx]
                    target_flat = target_flat[idx]
                
                all_mask_preds.append(pred_flat)
                all_boundary_preds.append(boundary_flat)
                all_targets.append(target_flat)
    
    # 合并预测
    mask_preds = np.concatenate(all_mask_preds)
    targets = np.concatenate(all_targets)
    
    # 计算指标
    auc = compute_auc_score(mask_preds, targets)
    optimal_threshold = find_optimal_threshold(mask_preds, targets)
    f1, precision, recall = compute_f1_score(mask_preds, targets, threshold=optimal_threshold)
    f1_05, prec_05, rec_05 = compute_f1_score(mask_preds, targets, threshold=0.5)
    
    results = {
        'auc': auc,
        'optimal_threshold': optimal_threshold,
        'f1_optimal': f1,
        'precision_optimal': precision,
        'recall_optimal': recall,
        'f1_0.5': f1_05,
        'precision_0.5': prec_05,
        'recall_0.5': rec_05,
        'num_samples': len(test_loader.dataset)
    }
    
    print(f"\n{'='*60}")
    print("评估结果:")
    print(f"  AUC:              {auc:.4f}")
    print(f"  最优阈值:         {optimal_threshold:.4f}")
    print(f"  F1 (最优阈值):    {f1:.4f}")
    print(f"  Precision:        {precision:.4f}")
    print(f"  Recall:           {recall:.4f}")
    print(f"  F1 (阈值=0.5):    {f1_05:.4f}")
    print(f"{'='*60}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='图像篡改检测预测 V1.1')
    parser.add_argument('--model', type=str, default='best_model_v1.1.pth', help='模型路径')
    parser.add_argument('--image', type=str, help='输入图像路径')
    parser.add_argument('--input_dir', type=str, help='输入图像目录')
    parser.add_argument('--output_dir', type=str, default='predictions_v1.1', help='输出目录')
    parser.add_argument('--test_dir', type=str, help='测试数据集目录（用于评估）')
    parser.add_argument('--threshold', type=float, default=0.5, help='二值化阈值')
    parser.add_argument('--device', type=str, default='cuda', help='设备')
    parser.add_argument('--batch_size', type=int, default=8, help='批次大小（评估时）')
    
    args = parser.parse_args()
    
    # 评估模式
    if args.test_dir:
        results = evaluate_on_dataset(
            model_path=args.model,
            test_dir=args.test_dir,
            device=args.device,
            batch_size=args.batch_size
        )
        
        # 保存结果
        import json
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, 'eval_results_v1.1.json'), 'w') as f:
            json.dump(results, f, indent=4)
        print(f"结果已保存到: {args.output_dir}/eval_results_v1.1.json")
        return
    
    # 预测模式
    predictor = ForgeryPredictorV2(
        model_path=args.model,
        device=args.device
    )
    
    if args.image:
        # 单张图像预测
        mask, boundary = predictor.predict_file(
            args.image,
            output_dir=args.output_dir,
            threshold=args.threshold
        )
        print(f"预测完成，结果保存到: {args.output_dir}")
        print(f"篡改区域比例: {(mask > args.threshold).mean()*100:.2f}%")
    
    elif args.input_dir:
        # 批量预测
        image_files = [f for f in os.listdir(args.input_dir) 
                       if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp', '.tif'))]
        
        print(f"找到 {len(image_files)} 张图像")
        
        for img_file in tqdm(image_files, desc='预测中'):
            img_path = os.path.join(args.input_dir, img_file)
            predictor.predict_file(
                img_path,
                output_dir=args.output_dir,
                threshold=args.threshold
            )
        
        print(f"批量预测完成，结果保存到: {args.output_dir}")
    
    else:
        print("请指定 --image, --input_dir 或 --test_dir")
        parser.print_help()


if __name__ == '__main__':
    main()
