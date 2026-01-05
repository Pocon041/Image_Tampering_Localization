"""
预测脚本 V1.3.1 - 支持模态权重可视化
"""

import os
import argparse
import torch
import numpy as np
from PIL import Image
from torchvision import transforms

from model import DINOv3ForgeryDetectorV31
from utils import generate_ela


def predict(model, img_path: str, device, img_size: int = 448, use_ela: bool = True):
    """预测单张图像"""
    
    # 加载图像
    img = Image.open(img_path).convert('RGB')
    original_size = img.size
    
    # 变换
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    img_tensor = transform(img).unsqueeze(0).to(device)
    
    # ELA
    if use_ela:
        ela = generate_ela(img)
        ela_tensor = transform(ela).unsqueeze(0).to(device)
    else:
        ela_tensor = img_tensor
    
    # 预测
    model.eval()
    with torch.no_grad():
        outputs = model(img_tensor, ela_tensor)
        mask = outputs['mask']
        modality_weights = outputs.get('modality_weights', {})
    
    # 后处理
    mask = mask.squeeze().cpu().numpy()
    mask = (mask * 255).astype(np.uint8)
    mask = Image.fromarray(mask).resize(original_size, Image.BILINEAR)
    
    return mask, modality_weights


def main():
    parser = argparse.ArgumentParser(description='V1.3.1 篡改定位预测')
    parser.add_argument('--input', type=str, required=True, help='输入图像或目录')
    parser.add_argument('--output', type=str, default='./predictions', help='输出目录')
    parser.add_argument('--model', type=str, default='./best_model_v1.3.1.pth', help='模型路径')
    parser.add_argument('--img_size', type=int, default=448)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--no_ela', action='store_true')
    parser.add_argument('--show_weights', action='store_true', help='显示模态权重')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")
    
    # 加载模型
    print(f"加载模型: {args.model}")
    model = DINOv3ForgeryDetectorV31(img_size=args.img_size, freeze_backbone=True)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model = model.to(device)
    model.eval()
    
    os.makedirs(args.output, exist_ok=True)
    
    # 获取图像列表
    if os.path.isfile(args.input):
        img_paths = [args.input]
    else:
        img_paths = [os.path.join(args.input, f) for f in os.listdir(args.input)
                     if f.lower().endswith(('.jpg', '.png', '.tif', '.bmp'))]
    
    print(f"处理 {len(img_paths)} 张图像...")
    
    for img_path in img_paths:
        mask, modality_weights = predict(model, img_path, device, args.img_size, not args.no_ela)
        
        # 保存
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        mask.save(os.path.join(args.output, f'{base_name}_mask.png'))
        
        # 二值化
        mask_binary = mask.point(lambda x: 255 if x > args.threshold * 255 else 0)
        mask_binary.save(os.path.join(args.output, f'{base_name}_binary.png'))
        
        # 显示模态权重
        weight_str = ""
        if args.show_weights and modality_weights:
            weight_str = f" | RGB:{modality_weights.get('w_rgb', 0):.2f} Noise:{modality_weights.get('w_noise', 0):.2f} ELA:{modality_weights.get('w_ela', 0):.2f}"
        
        print(f"  {os.path.basename(img_path)} -> {base_name}_mask.png{weight_str}")
    
    print(f"\n预测完成! 结果保存在: {args.output}")


if __name__ == '__main__':
    main()
