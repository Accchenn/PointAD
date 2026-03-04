"""
MVTec-3D 数据集分析脚本
生成数据集统计报告
"""

import os
import json
from collections import defaultdict

def analyze_mvtec3d_dataset(root_path):
    """分析MVTec-3D数据集"""
    results = {}

    for product in sorted(os.listdir(root_path)):
        product_path = os.path.join(root_path, product)
        if not os.path.isdir(product_path):
            continue

        test_path = os.path.join(product_path, 'test')
        if not os.path.exists(test_path):
            continue

        # 获取所有缺陷类型
        defect_types = sorted(os.listdir(test_path))

        # 统计每个类型的样本数量
        sample_counts = {}
        for defect_type in defect_types:
            xyz_path = os.path.join(test_path, defect_type, 'xyz')
            if os.path.exists(xyz_path):
                sample_counts[defect_type] = len([f for f in os.listdir(xyz_path) if f.endswith('.txt')])

        results[product] = {
            'defect_types': defect_types,
            'num_classes': len(defect_types),
            'sample_counts': sample_counts,
            'total_samples': sum(sample_counts.values())
        }

    # 生成统计报告
    print("=" * 80)
    print("MVTec-3D 数据集分析报告")
    print("=" * 80)

    all_defect_types = set()
    for product, info in sorted(results.items()):
        print(f"\n【{product}】")
        print(f"  类别数量: {info['num_classes']}")
        print(f"  缺陷类型: {', '.join(info['defect_types'])}")
        print(f"  样本分布:")
        for defect, count in sorted(sample_counts.items()):
            print(f"    - {defect}: {count} 张")
        print(f"  总样本数: {info['total_samples']}")

        all_defect_types.update(info['defect_types'])

    print("\n" + "=" * 80)
    print("全局缺陷类型汇总")
    print("=" * 80)
    print(f"所有缺陷类型 (共{len(all_defect_types)}种):")
    for i, defect in enumerate(sorted(all_defect_types)):
        print(f"  {i}: {defect}")

    # 保存为JSON
    os.makedirs('docs', exist_ok=True)
    with open('docs/dataset_statistics.json', 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n统计结果已保存到: docs/dataset_statistics.json")

    return results


if __name__ == '__main__':
    analyze_mvtec3d_dataset('data/mvtec_3d_anomaly_detection')
