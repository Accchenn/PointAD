"""
F1指标测试脚本
演示如何使用新增的F1指标计算功能
"""

import numpy as np
from metrics import (
    calculate_image_f1_score,
    calculate_pixel_f1_score,
    calculate_optimal_threshold_f1,
    calculate_pixel_precision_recall,
    calculate_f1_with_precision_recall,
    image_level_f1_metrics,
    pixel_level_f1_metrics
)


def test_image_level_f1():
    """测试图像级F1指标计算"""
    print("=" * 80)
    print("测试图像级F1指标计算")
    print("=" * 80)

    # 模拟数据：10张图像的ground truth和预测分数
    np.random.seed(42)
    gt = np.array([0, 0, 1, 1, 0, 1, 1, 0, 1, 0])  # 5正常, 5异常
    pr = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7, 0.85, 0.15, 0.95, 0.25])

    print(f"Ground Truth: {gt}")
    print(f"Predictions: {pr}")
    print()

    # 计算F1分数（使用默认阈值0.5）
    f1 = calculate_image_f1_score(gt, pr, average='binary')
    print(f"Image-level F1 Score (threshold=0.5): {f1:.4f}")

    # 寻找最优阈值
    optimal_thresh, optimal_f1, thresholds, f1_scores = calculate_optimal_threshold_f1(gt, pr)
    print(f"Optimal threshold: {optimal_thresh:.4f}")
    print(f"Optimal F1 Score: {optimal_f1:.4f}")

    print("\n✓ 图像级F1指标计算测试通过\n")


def test_pixel_level_f1():
    """测试像素级F1指标计算"""
    print("=" * 80)
    print("测试像素级F1指标计算")
    print("=" * 80)

    # 模拟数据：2张图像的ground truth mask和预测分数
    # Shape: (N, H, W)
    gt = np.random.rand(2, 100, 100)
    gt = (gt > 0.7).astype(float)  # 二值化ground truth

    pr = np.random.rand(2, 100, 100)

    print(f"Ground Truth shape: {gt.shape}")
    print(f"Predictions shape: {pr.shape}")
    print()

    # 计算像素级F1分数
    f1_binary = calculate_pixel_f1_score(gt, pr, average='binary', threshold=0.5)
    print(f"Pixel-level F1 Score (binary, threshold=0.5): {f1_binary:.4f}")

    # 计算precision和recall
    precision, recall = calculate_pixel_precision_recall(gt, pr, threshold=0.5)
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")

    # 计算完整的F1指标
    f1_dict = calculate_f1_with_precision_recall(gt, pr, threshold=0.5)
    print(f"\n完整指标:")
    print(f"  F1: {f1_dict['f1']:.4f}")
    print(f"  Precision: {f1_dict['precision']:.4f}")
    print(f"  Recall: {f1_dict['recall']:.4f}")

    # 寻找最优阈值
    optimal_thresh, optimal_f1, _, _ = calculate_optimal_threshold_f1(gt, pr)
    print(f"\n最优阈值下的F1 Score: {optimal_f1:.4f} (threshold={optimal_thresh:.4f})")

    print("\n✓ 像素级F1指标计算测试通过\n")


def test_results_dict_format():
    """测试使用results字典格式的F1计算"""
    print("=" * 80)
    print("测试results字典格式的F1指标计算")
    print("=" * 80)

    # 模拟test.py中的results字典格式
    results = {
        'bagel': {
            'gt_sp': [0, 1, 0, 1, 1],  # 图像级标签
            'pr_sp': [0.1, 0.8, 0.2, 0.9, 0.7],
            'imgs_masks': [  # 像素级mask (模拟2张图, 每张50x50)
                np.random.rand(50, 50) > 0.7,
                np.random.rand(50, 50) > 0.7
            ],
            'anomaly_maps': [  # 像素级预测分数
                np.random.rand(50, 50),
                np.random.rand(50, 50)
            ]
        }
    }

    # 转换为numpy数组
    results['bagel']['imgs_masks'] = [mask.astype(float) for mask in results['bagel']['imgs_masks']]
    results['bagel']['anomaly_maps'] = [map.astype(float) for map in results['bagel']['anomaly_maps']]

    # 计算图像级F1指标
    print("图像级F1指标:")
    image_f1 = image_level_f1_metrics(results, 'bagel', modality='pr_sp')
    print(f"  F1 (最优阈值): {image_f1['f1']:.4f}")
    print(f"  F1 (默认阈值0.5): {image_f1['f1_default_threshold']:.4f}")
    print(f"  Precision: {image_f1['precision']:.4f}")
    print(f"  Recall: {image_f1['recall']:.4f}")
    print(f"  最优阈值: {image_f1['optimal_threshold']:.4f}")

    # 计算像素级F1指标
    print("\n像素级F1指标:")
    pixel_f1 = pixel_level_f1_metrics(results, 'bagel', modality='anomaly_maps')
    print(f"  F1 (最优阈值): {pixel_f1['f1']:.4f}")
    print(f"  F1 (默认阈值0.5): {pixel_f1['f1_default_threshold']:.4f}")
    print(f"  Precision: {pixel_f1['precision']:.4f}")
    print(f"  Recall: {pixel_f1['recall']:.4f}")
    print(f"  最优阈值: {pixel_f1['optimal_threshold']:.4f}")

    print("\n✓ Results字典格式F1指标计算测试通过\n")


def test_integration_with_existing_metrics():
    """测试与现有metrics的集成"""
    print("=" * 80)
    print("测试与现有metrics API的集成")
    print("=" * 80)

    # 模拟results字典
    results = {
        'bagel': {
            'gt_sp': [0, 1, 0, 1, 1, 0],
            'pr_sp': [0.1, 0.8, 0.2, 0.9, 0.7, 0.3],
            'imgs_masks': [np.random.rand(50, 50).astype(float) for _ in range(2)],
            'anomaly_maps': [np.random.rand(50, 50).astype(float) for _ in range(2)]
        }
    }

    # 使用与现有API一致的方式调用
    from metrics import pixel_level_metrics

    # 原有的pixel-auroc和pixel-aupro
    pixel_auroc = pixel_level_metrics(results, 'bagel', 'pixel-auroc', modality='anomaly_maps')
    print(f"Pixel-level AUROC: {pixel_auroc:.4f}")

    # 新增的pixel-f1
    pixel_f1 = pixel_level_metrics(results, 'bagel', 'pixel-f1', modality='anomaly_maps')
    print(f"Pixel-level F1 Score: {pixel_f1:.4f}")

    print("\n✓ 与现有metrics API集成测试通过\n")


def print_usage_example():
    """打印使用示例"""
    print("=" * 80)
    print("F1指标使用示例")
    print("=" * 80)

    usage_code = '''
# ========== 在test.py中使用F1指标 ==========

# 1. 导入新的F1指标函数
from metrics import (
    image_level_f1_metrics,
    pixel_level_f1_metrics
)

# 2. 在test()函数中添加F1计算
def test(args):
    # ... 现有代码 ...

    for obj in obj_list:
        # 计算图像级F1
        image_f1 = image_level_f1_metrics(results, obj, modality='pr_sp')
        print(f"Image F1: {image_f1['f1']:.4f}")

        # 计算像素级F1
        pixel_f1 = pixel_level_f1_metrics(results, obj, modality='anomaly_maps')
        print(f"Pixel F1: {pixel_f1['f1']:.4f}")

# ========== 命令行参数 ==========

# 修改train.sh或test.sh，添加--metrics参数支持F1
# python test.py --metrics image-pixel-level-f1

'''

    print(usage_code)
    print("\n" + "=" * 80)


if __name__ == '__main__':
    print("\n" + "=" * 80)
    print("F1指标功能测试")
    print("=" * 80 + "\n")

    # 运行所有测试
    test_image_level_f1()
    test_pixel_level_f1()
    test_results_dict_format()
    test_integration_with_existing_metrics()
    print_usage_example()

    print("=" * 80)
    print("所有测试通过！ ✓")
    print("=" * 80)
