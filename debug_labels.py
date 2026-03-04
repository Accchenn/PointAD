#!/usr/bin/env python3
"""
调试脚本：检查训练数据的实际标签分布
"""

import torch
from dataset import Dataset
from utils import get_transform

def check_labels():
    # 复制训练脚本的参数
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 创建args对象
    class Args:
        def __init__(self):
            self.dataset = "mvtec"
            self.image_size = 336
            self.point_size = 336

    args = Args()
    preprocess, target_transform, target_transform_pc = get_transform(args)

    train_data = Dataset(
        root="./data/mvtec_3d_anomaly_detection",
        transform=preprocess,
        target_transform=target_transform,
        target_transform_pc=target_transform_pc,
        dataset_name="mvtec",
        train_dataset_name="bagel",
        point_size=336
    )

    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=4, shuffle=True)

    print("="*70)
    print("训练数据标签检查")
    print("="*70)

    total_samples = 0
    normal_samples = 0
    abnormal_samples = 0

    anomaly_values = []
    d2_render_anomaly_values = []

    defect_types_count = {}

    for batch_idx, items in enumerate(train_dataloader):
        if batch_idx >= 100:  # 检查所有batch
            break

        label = items['anomaly']  # 图像级标签
        defect_type = items['defect_type']
        d2_render_anomaly = items['d2_render_anomaly']  # 每个view的标签

        batch_size = label.shape[0]
        total_samples += batch_size

        # 统计正常/异常样本
        normal_samples += (label == 0).sum().item()
        abnormal_samples += (label == 1).sum().item()

        # 收集标签值
        anomaly_values.extend(label.flatten().tolist())
        d2_render_anomaly_values.extend(d2_render_anomaly.flatten().tolist())

        # 统计缺陷类型
        for dt in defect_type:
            defect_types_count[dt] = defect_types_count.get(dt, 0) + 1

        # 打印前几个batch的详细信息
        if batch_idx < 3:
            print(f"\n[Batch {batch_idx}]")
            print(f"  label (图像级): {label.tolist()}")
            print(f"  defect_type: {defect_type}")
            print(f"  d2_render_anomaly (view级):\n    {d2_render_anomaly.tolist()}")

    print("\n" + "="*70)
    print("统计结果")
    print("="*70)
    print(f"\n总样本数: {total_samples}")
    print(f"正常样本 (label=0): {normal_samples}")
    print(f"异常样本 (label=1): {abnormal_samples}")
    print(f"正常样本占比: {normal_samples/total_samples*100:.1f}%")

    print(f"\n标签值分布 (anomaly):")
    print(f"  唯一值: {set(anomaly_values)}")
    print(f"  0的数量: {anomaly_values.count(0)}")
    print(f"  1的数量: {anomaly_values.count(1)}")

    print(f"\n标签值分布 (d2_render_anomaly):")
    print(f"  唯一值: {set(d2_render_anomaly_values)}")
    print(f"  0的数量: {d2_render_anomaly_values.count(0)}")
    print(f"  1的数量: {d2_render_anomaly_values.count(1)}")

    print(f"\n缺陷类型分布:")
    for dt, count in sorted(defect_types_count.items()):
        print(f"  {dt}: {count}")

    print("\n" + "="*70)
    print("结论")
    print("="*70)

    if abnormal_samples == 0:
        print("\n✗✗✗ 问题确认：训练数据没有异常样本！")
        print("    所有样本的 label 都是 0")
        print("    这就是为什么损失不下降且两个损失值相同的原因！")
        print("\n解决方案：")
        print("  1. 检查数据集生成脚本")
        print("  2. 确保 test/ 的异常样本被正确加载")
        print("  3. 检查 anomaly 字段的值")
    else:
        print(f"\n✓ 训练数据包含 {abnormal_samples} 个异常样本")
        print("  问题可能在别处，需要进一步调查")

    print("="*70)

if __name__ == "__main__":
    check_labels()
