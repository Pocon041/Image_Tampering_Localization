"""
消融实验自动化脚本
自动运行 5 个实验配置：Baseline → +Texture → +DCT → +Edge → Full
"""

import os
import yaml
import subprocess
import shutil
from pathlib import Path


def create_ablation_config(base_config: dict, ablation_name: str, ablation_settings: dict) -> dict:
    """创建消融实验配置"""
    config = base_config.copy()
    
    # 更新模型配置
    for key, value in ablation_settings.items():
        config['model'][key] = value
    
    # 更新输出目录
    config['output']['checkpoint_dir'] = f"./checkpoints_ablation/{ablation_name}"
    config['output']['log_dir'] = f"./logs_ablation/{ablation_name}"
    config['output']['result_dir'] = f"./results_ablation/{ablation_name}"
    
    return config


def run_ablation_experiment(config_path: str, exp_name: str, device: str = 'cuda'):
    """运行单个消融实验"""
    print(f"\n{'='*80}")
    print(f"开始消融实验: {exp_name}")
    print(f"{'='*80}\n")
    
    cmd = [
        'python', 'train.py',
        '--config', config_path,
        '--device', device,
        '--no_resume'  # 消融实验从头开始
    ]
    
    try:
        subprocess.run(cmd, check=True)
        print(f"\n✓ 实验 {exp_name} 完成")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n✗ 实验 {exp_name} 失败: {e}")
        return False
    except KeyboardInterrupt:
        print(f"\n实验 {exp_name} 被用户中断")
        return False


def summarize_results(ablation_configs: list):
    """汇总所有实验结果"""
    import json
    
    results_summary = []
    
    for config_name in ablation_configs:
        result_path = f"./checkpoints_ablation/{config_name}/training_history.json"
        if os.path.exists(result_path):
            with open(result_path, 'r') as f:
                history = json.load(f)
            
            # 提取最佳指标
            val_aucs = [x for x in history['val_auc'] if x is not None]
            val_f1s = [x for x in history['val_f1'] if x is not None]
            
            if val_aucs and val_f1s:
                best_auc = max(val_aucs)
                best_f1 = max(val_f1s)
                
                results_summary.append({
                    'config': config_name,
                    'best_auc': best_auc,
                    'best_f1': best_f1,
                    'final_epoch': len(history['train_loss'])
                })
    
    # 保存汇总结果
    summary_path = './results_ablation/summary.json'
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, 'w') as f:
        json.dump(results_summary, f, indent=4)
    
    # 打印汇总表格
    print(f"\n{'='*80}")
    print("消融实验结果汇总")
    print(f"{'='*80}")
    print(f"{'配置':<20} {'最佳 AUC':<12} {'最佳 F1':<12} {'训练轮数':<10}")
    print(f"{'-'*80}")
    
    for result in results_summary:
        print(f"{result['config']:<20} {result['best_auc']:<12.4f} {result['best_f1']:<12.4f} {result['final_epoch']:<10}")
    
    print(f"{'='*80}")
    print(f"汇总结果已保存到: {summary_path}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='消融实验自动化脚本')
    parser.add_argument('--base_config', type=str, default='config.yaml', help='基础配置文件')
    parser.add_argument('--device', type=str, default='cuda', help='设备')
    parser.add_argument('--experiments', type=str, nargs='+', 
                        default=['baseline', 'add_texture', 'add_dct', 'add_edge', 'full'],
                        help='要运行的实验列表')
    
    args = parser.parse_args()
    
    # 加载基础配置
    with open(args.base_config, 'r', encoding='utf-8') as f:
        base_config = yaml.safe_load(f)
    
    # 消融实验配置
    ablation_experiments = args.experiments
    
    # 创建临时配置目录
    temp_config_dir = './configs_ablation'
    os.makedirs(temp_config_dir, exist_ok=True)
    
    print(f"\n消融实验计划:")
    print(f"将运行以下 {len(ablation_experiments)} 个实验:")
    for exp in ablation_experiments:
        print(f"  - {exp}")
    print()
    
    # 依次运行每个实验
    completed_experiments = []
    
    for exp_name in ablation_experiments:
        if exp_name not in base_config['ablation']:
            print(f"警告: 配置中未找到实验 {exp_name}，跳过")
            continue
        
        # 创建实验配置
        ablation_settings = base_config['ablation'][exp_name]
        exp_config = create_ablation_config(base_config, exp_name, ablation_settings)
        
        # 保存实验配置
        exp_config_path = os.path.join(temp_config_dir, f'{exp_name}.yaml')
        with open(exp_config_path, 'w', encoding='utf-8') as f:
            yaml.dump(exp_config, f, indent=2, allow_unicode=True)
        
        # 运行实验
        success = run_ablation_experiment(exp_config_path, exp_name, args.device)
        
        if success:
            completed_experiments.append(exp_name)
        else:
            print(f"\n实验 {exp_name} 失败，是否继续？(y/n): ", end='')
            user_input = input().strip().lower()
            if user_input != 'y':
                print("消融实验中止")
                break
    
    # 汇总结果
    if completed_experiments:
        print(f"\n成功完成 {len(completed_experiments)}/{len(ablation_experiments)} 个实验")
        summarize_results(completed_experiments)
    else:
        print("\n没有成功完成的实验")


if __name__ == '__main__':
    main()
