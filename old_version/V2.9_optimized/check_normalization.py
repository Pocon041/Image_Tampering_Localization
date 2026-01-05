"""检查 timm DINOv3 模型的归一化配置"""
import timm

model = timm.create_model('timm/vit_base_patch16_dinov3.lvd1689m', pretrained=False)
cfg = model.pretrained_cfg

print("DINOv3 预训练配置:")
print(f"  Mean: {cfg.get('mean', 'Not specified')}")
print(f"  Std: {cfg.get('std', 'Not specified')}")
print(f"  Input size: {cfg.get('input_size', 'Not specified')}")

if cfg.get('mean') is None:
    print("\n⚠️  模型未指定归一化参数，建议手动添加 ImageNet 标准归一化")
else:
    print("\n✓ 模型指定了归一化参数，但需要手动应用")
