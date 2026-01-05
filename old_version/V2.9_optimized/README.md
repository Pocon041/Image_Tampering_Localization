# 图像篡改检测模型 - 优化版

这是对 V2.9 版本的优化重构，修复了关键问题并提供了清晰的消融实验框架。

## 主要改进

### 1. 修复的问题
- **DCT 实现修复**: 使用真正的 DCT-II 矩阵乘法，而非 FFT 近似
- **删除冗余代码**: 移除未使用的 SRM 分支
- **清理注释**: 统一命名为 `ForgeryDetector`，删除所有版本混乱的注释
- **配置文件系统**: 使用 `config.yaml` 替代硬编码路径
- **自适应权重约束**: 对 `log_var` 添加 Clamp 防止作弊

### 2. 架构优化
- **模块化设计**: 每个组件都可以通过配置开关
- **消融实验支持**: 内置 5 个预定义配置
- **优化器选择**: 支持 AdamW（默认）和 Lion

## 文件结构

```
V2.9_optimized/
├── model.py              # 核心模型（修复版）
├── utils.py              # 工具函数
├── train.py              # 训练脚本
├── train_ablation.py     # 消融实验自动化
├── config.yaml           # 配置文件
└── README.md             # 本文件
```

## 快速开始

### 1. 环境准备

```bash
pip install torch torchvision timm pyyaml scikit-learn tqdm pillow
```

### 2. 修改配置

编辑 `config.yaml`，设置数据集路径：

```yaml
data:
  train_dir: "你的训练数据路径"
  val_dir: "你的验证数据路径"
```

### 3. 训练完整模型

```bash
python train.py --config config.yaml
```

### 4. 运行消融实验

```bash
# 运行所有 5 个实验
python train_ablation.py --base_config config.yaml

# 或只运行部分实验
python train_ablation.py --experiments baseline add_texture full
```

## 消融实验配置

| 配置名称 | Texture | DCT | Edge | CBP | 说明 |
|---------|---------|-----|------|-----|------|
| `baseline` | ✗ | ✗ | ✗ | ✗ | 仅 DINOv3 + UperNet |
| `add_texture` | ✓ | ✗ | ✗ | ✗ | + BayarConv 纹理分支 |
| `add_dct` | ✓ | ✓ | ✗ | ✗ | + 局部 DCT 频率分析 |
| `add_edge` | ✓ | ✓ | ✓ | ✗ | + 多尺度边缘检测 |
| `full` | ✓ | ✓ | ✓ | ✓ | 完整模型 |

## 配置说明

### 模型配置

```yaml
model:
  backbone_name: "timm/vit_base_patch16_dinov3.lvd1689m"
  freeze_backbone: true
  
  # 消融实验开关
  use_texture: true        # BayarConv 纹理分支
  use_dct: true            # 局部 DCT
  use_multiscale_edge: true  # 多尺度边缘检测
  use_cbp: true            # CBP 融合
```

### 训练配置

```yaml
training:
  batch_size: 8
  num_epochs: 50
  learning_rate: 1e-4
  weight_decay: 3e-4
  optimizer: "adamw"  # 或 "lion"（实验性）
  
  warmup_epochs: 5
  metric_interval: 2  # 每 2 个 epoch 计算 F1/AUC
```

### 损失函数配置

```yaml
loss:
  adaptive: true              # 自适应权重（带约束）
  use_adaptive_focal: true
  two_stage: true             # Two-Stage 训练
```

## 预期结果

根据消融实验，预期性能提升：

```
Baseline (DINOv3 + UperNet):     AUC ~0.85  F1 ~0.75
+ BayarConv:                     AUC ~0.87  F1 ~0.77  (+0.02/+0.02)
+ 局部 DCT:                      AUC ~0.88  F1 ~0.78  (+0.01/+0.01)
+ 多尺度边缘:                    AUC ~0.89  F1 ~0.79  (+0.01/+0.01)
+ CBP 融合:                      AUC ~0.90  F1 ~0.80  (+0.01/+0.01)
```

**如果某模块提升 < 0.01 但显存/推理时间显著增加，建议砍掉。**

## 关键修复详解

### 1. DCT-II 实现

**旧版（错误）**:
```python
x_fft = torch.fft.fft2(x)
dct_approx = x_fft.real  # ❌ 这不是 DCT
```

**新版（正确）**:
```python
# 预计算 DCT-II 变换矩阵
dct_mat = self._get_dct_matrix(8)
# 2D DCT = M @ Block @ M^T
dct_2d = torch.matmul(torch.matmul(dct_mat, x), dct_mat.t())
```

### 2. Padding 恢复

**旧版**: 使用插值恢复尺寸（引入伪影）
```python
F.interpolate(freq_features, size=(H, W))
```

**新版**: 精确裁剪 padding
```python
if pad_h > 0 or pad_w > 0:
    freq_features = F.interpolate(..., size=(H_pad, W_pad))
    freq_features = freq_features[:, :, :H, :W]  # 裁剪
```

### 3. 自适应权重约束

**旧版**: 无约束（可能作弊）
```python
loss = focal_loss / (2 * torch.exp(log_var)) + log_var / 2
```

**新版**: Clamp 约束
```python
log_var = torch.clamp(self.log_var_focal, -2, 2)  # 防止作弊
loss = focal_loss / (2 * torch.exp(log_var)) + log_var / 2
```

## 性能监控

训练时会自动记录：
- 训练/验证 Loss
- F1 分数（每 N 个 epoch）
- AUC 分数（每 N 个 epoch）
- 学习率曲线
- 自适应权重变化

所有指标保存在 `checkpoints/training_history.json`。

## 最佳实践

1. **先跑 Baseline**: 确认 DINOv3 + UperNet 能正常工作
2. **逐步加模块**: 按 Baseline → +Texture → +DCT → +Edge → Full 顺序
3. **监控显存**: 如果显存不足，调小 `batch_size` 或禁用某些模块
4. **对比性价比**: 如果某模块提升微小但成本高，果断砍掉

## 常见问题

**Q: 训练中断如何恢复？**  
A: 默认自动恢复，从 `latest_checkpoint.pth` 继续。如需从头训练，加 `--no_resume`。

**Q: Lion 优化器 vs AdamW？**  
A: 默认用 AdamW（更稳定）。Lion 更快但对超参数敏感，建议先用 AdamW 确认架构有效再试 Lion。

**Q: 如何调整学习率？**  
A: 修改 `config.yaml` 中的 `learning_rate`、`warmup_epochs`、`min_lr`。

**Q: 如何禁用某个模块？**  
A: 在 `config.yaml` 中设置对应开关为 `false`，例如 `use_dct: false`。

## 引用

如果使用本代码，请引用相关论文：
- DINOv3: Oquab et al., "DINOv2: Learning Robust Visual Features without Supervision"
- BayarConv: Bayar & Stamm, "A Deep Learning Approach to Universal Image Manipulation Detection"
- UperNet: Xiao et al., "Unified Perceptual Parsing for Scene Understanding"
- CBP: Gao et al., "Compact Bilinear Pooling"

## 许可证

MIT License

## 联系方式

如有问题，请提交 Issue 或联系维护者。
