"""
预测模块 V2.0 - 支持边界检测输出 + CRF后处理 + 自适应阈值 + 边界细化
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

from model import DINOv3ForgeryDetectorV2, CRFPostProcessor, refine_boundary
from utils import (
    ModelConfig, load_config, create_dataloaders,
    compute_f1_score, compute_auc_score, find_optimal_threshold,
    AdaptiveThresholdFinder
)


class ForgeryPredictorV2:
    """篡改检测预测器 V2.0（支持边界输出 + CRF后处理 + 自适应阈值 + 边界细化）"""
    
    def __init__(
        self,
        model_path: str,
        device: str = 'cuda',
        img_size: int = 448,
        use_crf: bool = True,
        crf_iterations: int = 5,
        refine_boundary_flag: bool = True,
        boundary_kernel_size: int = 3
    ):
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.img_size = img_size
        self.use_crf = use_crf
        self.refine_boundary_flag = refine_boundary_flag
        self.boundary_kernel_size = boundary_kernel_size
        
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
        
        # 初始化CRF后处理器
        if self.use_crf:
            self.crf_processor = CRFPostProcessor(iterations=crf_iterations)
            print(f"CRF后处理已启用 (迭代次数: {crf_iterations})")
        else:
            self.crf_processor = None
        
        if self.refine_boundary_flag:
            print(f"边界细化已启用 (核大小: {boundary_kernel_size})")
        
        print(f"模型加载完成: {model_path}")
        print(f"设备: {self.device}")
    
    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """预处理图像"""
        image = image.convert('RGB')
        image = TF.resize(image, (self.img_size, self.img_size))
        image = TF.to_tensor(image)
        return image.unsqueeze(0)
    
    @torch.no_grad()
    def predict(self, image: Image.Image, use_crf: Optional[bool] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        预测单张图像（V2.0 增强版：边界细化）
        
        Args:
            image: 输入图像
            use_crf: 是否使用CRF后处理（None则使用初始化设置）
        
        Returns:
            mask: 篡改区域预测 (H, W)
            boundary: 边界预测 (H, W)，已细化
        """
        input_tensor = self.preprocess(image).to(self.device)
        # V2.3/V2.4: 模型返回 4 个值 (final_mask, coarse_mask, fine_boundary, proj_feat)
        final_mask, coarse_mask, fine_boundary, _ = self.model(input_tensor)
        
        # 使用 final_mask 作为主要预测，fine_boundary 作为边界
        mask = final_mask.squeeze().cpu().numpy()
        boundary = fine_boundary.squeeze().cpu().numpy()
        
        # CRF后处理（掩码）
        if use_crf is None:
            use_crf = self.use_crf
        
        if use_crf and self.crf_processor is not None:
            # 准备图像用于CRF（需要原始尺寸的RGB图像）
            image_resized = image.resize((self.img_size, self.img_size), Image.BILINEAR)
            image_np = np.array(image_resized)
            mask = self.crf_processor(image_np, mask)
        
        # V2.0 新增：边界细化后处理
        if self.refine_boundary_flag:
            boundary = refine_boundary(
                boundary, 
                kernel_size=self.boundary_kernel_size,
                enable_morphology=True,
                enable_thinning=False  # 默认不启用骨架化，保持一定宽度
            )
        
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
    batch_size: int = 8,
    use_crf: bool = True,
    use_adaptive_threshold: bool = True
) -> dict:
    """在数据集上评估模型（V1.2.1 - 支持CRF和自适应阈值）"""
    
    print(f"\n{'='*60}")
    print("V1.2.1 模型评估（边界检测 + CRF后处理 + 自适应阈值）")
    print(f"{'='*60}")
    print(f"CRF后处理: {'启用' if use_crf else '禁用'}")
    print(f"自适应阈值: {'启用' if use_adaptive_threshold else '禁用'}")
    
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
    
    # 初始化CRF后处理器
    crf_processor = CRFPostProcessor() if use_crf else None
    
    # 收集完整的预测结果（用于CRF和自适应阈值）
    all_mask_preds_full = []
    all_targets_full = []
    all_images = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc='评估中'):
            images = batch['image'].to(device)
            masks = batch['mask']
            
            # V2.3/V2.4: 模型返回 4 个值
            final_mask, coarse_mask, fine_boundary, _ = model(images)
            mask_pred = final_mask  # 使用最终融合结果
            boundary_pred = fine_boundary
            
            for i in range(mask_pred.shape[0]):
                pred_2d = mask_pred[i].squeeze().cpu().numpy()
                target_2d = masks[i].squeeze().cpu().numpy()
                
                # CRF后处理
                if use_crf and crf_processor is not None:
                    img_np = (images[i].cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                    pred_2d = crf_processor(img_np, pred_2d)
                
                all_mask_preds_full.append(pred_2d)
                all_targets_full.append(target_2d)
    
    # 自适应阈值查找
    if use_adaptive_threshold:
        print("\n查找最优阈值...")
        threshold_finder = AdaptiveThresholdFinder(strategy='grid')
        best_f1 = threshold_finder.fit(all_mask_preds_full, all_targets_full)
        optimal_threshold = threshold_finder.get_threshold()
        print(f"最优阈值: {optimal_threshold:.4f}, F1: {best_f1:.4f}")
    else:
        # 使用传统方法
        mask_preds = np.concatenate([p.flatten() for p in all_mask_preds_full])
        targets = np.concatenate([t.flatten() for t in all_targets_full])
        optimal_threshold = find_optimal_threshold(mask_preds, targets)
    
    # 计算最终指标
    mask_preds = np.concatenate([p.flatten() for p in all_mask_preds_full])
    targets = np.concatenate([t.flatten() for t in all_targets_full])
    
    auc = compute_auc_score(mask_preds, targets)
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
    parser = argparse.ArgumentParser(description='图像篡改检测预测 V1.2.1 (CRF + 自适应阈值)')
    parser.add_argument('--model', type=str, default='best_model_v1.1.pth', help='模型路径')
    parser.add_argument('--image', type=str, help='输入图像路径')
    parser.add_argument('--input_dir', type=str, help='输入图像目录')
    parser.add_argument('--output_dir', type=str, default='predictions_v1.2.1', help='输出目录')
    parser.add_argument('--test_dir', type=str, help='测试数据集目录（用于评估）')
    parser.add_argument('--threshold', type=float, default=0.5, help='二值化阈值')
    parser.add_argument('--device', type=str, default='cuda', help='设备')
    parser.add_argument('--batch_size', type=int, default=8, help='批次大小（评估时）')
    parser.add_argument('--use_crf', action='store_true', default=True, help='使用CRF后处理')
    parser.add_argument('--no_crf', action='store_false', dest='use_crf', help='禁用CRF后处理')
    parser.add_argument('--crf_iterations', type=int, default=5, help='CRF迭代次数')
    parser.add_argument('--adaptive_threshold', action='store_true', default=True, help='使用自适应阈值')
    parser.add_argument('--no_adaptive_threshold', action='store_false', dest='adaptive_threshold', help='禁用自适应阈值')
    
    args = parser.parse_args()
    
    # 评估模式
    if args.test_dir:
        results = evaluate_on_dataset(
            model_path=args.model,
            test_dir=args.test_dir,
            device=args.device,
            batch_size=args.batch_size,
            use_crf=args.use_crf,
            use_adaptive_threshold=args.adaptive_threshold
        )
        
        # 保存结果
        import json
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, 'eval_results_v1.2.1.json'), 'w') as f:
            json.dump(results, f, indent=4)
        print(f"结果已保存到: {args.output_dir}/eval_results_v1.2.1.json")
        return
    
    # 预测模式
    predictor = ForgeryPredictorV2(
        model_path=args.model,
        device=args.device,
        use_crf=args.use_crf,
        crf_iterations=args.crf_iterations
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
