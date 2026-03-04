"""
在test.py中集成F1指标的示例代码
展示如何修改test.py来添加F1指标计算
"""

# ========== 在test.py的import部分添加 ==========
# 原有:
# from metrics import image_level_metrics, pixel_level_metrics

# 添加:
from metrics import (
    image_level_metrics,
    pixel_level_metrics,
    image_level_f1_metrics,
    pixel_level_f1_metrics
)


# ========== 在test()函数的评估循环中添加F1计算 ==========

def test_with_f1(args):
    """集成了F1指标的测试函数"""

    # ... [前面的代码保持不变，直到评估循环] ...

    for obj in obj_list:
        table = []
        color_table = []
        integrate_table = []
        table.append(obj)
        color_table.append(obj)
        integrate_table.append(obj)

        # ===== 选择1：在现有metrics后添加F1列 =====
        if args.metrics == 'pixel-level':
            # 原有的AUROC和AUPRO
            pixel_auroc = pixel_level_metrics(results, obj, "pixel-auroc", modality='anomaly_maps')
            pixel_aupro = pixel_level_metrics(results, obj, "pixel-aupro", modality='anomaly_maps')
            table.append(str(np.round(pixel_auroc * 100, decimals=1)))
            table.append(str(np.round(pixel_aupro * 100, decimals=1)))

            # ===== 新增：F1指标 =====
            pixel_f1_dict = pixel_level_f1_metrics(results, obj, modality='anomaly_maps')
            table.append(str(np.round(pixel_f1_dict['f1'] * 100, decimals=1)))          # F1分数
            table.append(str(np.round(pixel_f1_dict['precision'] * 100, decimals=1)))  # Precision
            table.append(str(np.round(pixel_f1_dict['recall'] * 100, decimals=1)))     # Recall
            # ===== F1指标结束 =====

            # 同样处理color和integrate
            color_pixel_auroc = pixel_level_metrics(results, obj, "pixel-auroc", modality='color_anomaly_maps')
            color_pixel_aupro = pixel_level_metrics(results, obj, "pixel-aupro", modality='color_anomaly_maps')
            color_table.append(str(np.round(color_pixel_auroc * 100, decimals=1)))
            color_table.append(str(np.round(color_pixel_aupro * 100, decimals=1)))

            # ===== 新增：Color F1 =====
            color_f1_dict = pixel_level_f1_metrics(results, obj, modality='color_anomaly_maps')
            color_table.append(str(np.round(color_f1_dict['f1'] * 100, decimals=1)))
            color_table.append(str(np.round(color_f1_dict['precision'] * 100, decimals=1)))
            color_table.append(str(np.round(color_f1_dict['recall'] * 100, decimals=1)))
            # ===== Color F1结束 =====

            integrate_pixel_auroc = pixel_level_metrics(results, obj, "pixel-auroc", modality='integrate_anomaly_maps')
            integrate_pixel_aupro = pixel_level_metrics(results, obj, "pixel-aupro", modality='integrate_anomaly_maps')
            integrate_table.append(str(np.round(integrate_pixel_auroc * 100, decimals=1)))
            integrate_table.append(str(np.round(integrate_pixel_aupro * 100, decimals=1)))

            # ===== 新增：Integrate F1 =====
            integrate_f1_dict = pixel_level_f1_metrics(results, obj, modality='integrate_anomaly_maps')
            integrate_table.append(str(np.round(integrate_f1_dict['f1'] * 100, decimals=1)))
            integrate_table.append(str(np.round(integrate_f1_dict['precision'] * 100, decimals=1)))
            integrate_table.append(str(np.round(integrate_f1_dict['recall'] * 100, decimals=1)))
            # ===== Integrate F1结束 =====

        elif args.metrics == 'image-level':
            # 图像级评估
            image_auroc = image_level_metrics(results, obj, "image-auroc", modality='pr_sp')
            image_ap = image_level_metrics(results, obj, "image-ap", modality='pr_sp')
            table.append(str(np.round(image_auroc * 100, decimals=1)))
            table.append(str(np.round(image_ap * 100, decimals=1)))

            # ===== 新增：图像级F1 =====
            image_f1_dict = image_level_f1_metrics(results, obj, modality='pr_sp')
            table.append(str(np.round(image_f1_dict['f1'] * 100, decimals=1)))
            table.append(str(np.round(image_f1_dict['precision'] * 100, decimals=1)))
            table.append(str(np.round(image_f1_dict['recall'] * 100, decimals=1)))
            # ===== 图像级F1结束 =====

            # Color和Integrate类似...

    # ... [后续代码] ...


# ========== 选择2：添加新的metrics类型 ==========

def test_with_new_metrics_type(args):
    """添加新的F1专用metrics类型"""

    # ... [前面代码] ...

    for obj in obj_list:
        table = []
        table.append(obj)

        # ===== 新增：pixel-level-f1 =====
        if args.metrics == 'pixel-level-f1':
            # 点云F1
            f1_dict = pixel_level_f1_metrics(results, obj, modality='anomaly_maps')
            table.append(str(np.round(f1_dict['f1'] * 100, decimals=1)))
            table.append(str(np.round(f1_dict['f1_default_threshold'] * 100, decimals=1)))
            table.append(str(np.round(f1_dict['optimal_threshold'] * 100, decimals=1)))

            # 颜色F1
            color_f1_dict = pixel_level_f1_metrics(results, obj, modality='color_anomaly_maps')
            table.append(str(np.round(color_f1_dict['f1'] * 100, decimals=1)))

            # 集成F1
            integrate_f1_dict = pixel_level_f1_metrics(results, obj, modality='integrate_anomaly_maps')
            table.append(str(np.round(integrate_f1_dict['f1'] * 100, decimals=1)))

        # ===== 新增：image-level-f1 =====
        elif args.metrics == 'image-level-f1':
            f1_dict = image_level_f1_metrics(results, obj, modality='pr_sp')
            table.append(str(np.round(f1_dict['f1'] * 100, decimals=1)))
            table.append(str(np.round(f1_dict['precision'] * 100, decimals=1)))
            table.append(str(np.round(f1_dict['recall'] * 100, decimals=1)))

            # Color
            color_f1_dict = image_level_f1_metrics(results, obj, modality='color_pr_sp')
            table.append(str(np.round(color_f1_dict['f1'] * 100, decimals=1)))

            # Integrate
            integrate_f1_dict = image_level_f1_metrics(results, obj, modality='integrate_pr_sp')
            table.append(str(np.round(integrate_f1_dict['f1'] * 100, decimals=1)))

    # ... [后续代码] ...


# ========== 选择3：在表格打印部分添加表头 ==========

def print_table_with_f1():
    """打印包含F1指标的表格"""

    # 原有表头定义
    headers = ['Objects', 'Pixel-AUROC', 'Pixel-AUPRO']

    # 扩展表头以包含F1
    headers_extended = [
        'Objects',
        'Pixel-AUROC',
        'Pixel-AUPRO',
        'Pixel-F1',      # 新增
        'Precision',     # 新增
        'Recall'         # 新增
    ]

    # 打印表格
    from tabulate import tabulate

    # 使用扩展表头
    print(tabulate(table_rows, headers=headers_extended, tablefmt="pipe"))


# ========== 完整示例：最小化修改test.py ==========

MINIMAL_PATCH = """
# ========== 在test.py的评估循环部分添加以下代码 ==========

# 定位到test()函数中的评估循环
# 在约第322-343行之间找到：
# elif args.metrics == 'pixel-level':
#     pixel_auroc = pixel_level_metrics(results, obj, "pixel-auroc", modality='anomaly_maps')
#     ...

# 添加以下代码：
    elif args.metrics == 'pixel-level':
        pixel_auroc = pixel_level_metrics(results, obj, "pixel-auroc", modality='anomaly_maps')
        pixel_aupro = pixel_level_metrics(results, obj, "pixel-aupro", modality='anomaly_maps')
        table.append(str(np.round(pixel_auroc * 100, decimals=1)))
        table.append(str(np.round(pixel_aupro * 100, decimals=1)))

        # ===== 添加F1指标（开始）=====
        pixel_f1_dict = pixel_level_f1_metrics(results, obj, modality='anomaly_maps')
        table.append(str(np.round(pixel_f1_dict['f1'] * 100, decimals=1)))
        table.append(str(np.round(pixel_f1_dict['precision'] * 100, decimals=1)))
        table.append(str(np.round(pixel_f1_dict['recall'] * 100, decimals=1)))
        # ===== 添加F1指标（结束）=====

# 同时修改表头（约在第400+行）
# 找到：table = tabulate(table_ls, headers=['objects', 'auroc_px', 'aupro_px'], tablefmt="pipe")
# 改为：
        table = tabulate(table_ls, headers=['objects', 'auroc_px', 'aupro_px', 'f1_px', 'precision_px', 'recall_px'], tablefmt="pipe")
"""


# ========== 命令行使用示例 ==========

USAGE_EXAMPLES = """
# ========== 使用F1指标的命令示例 ==========

# 1. 原有的像素级评估（现在会自动包含F1）
python test.py \\
    --dataset mvtec_pc_3d_rgb \\
    --data_path data/mvtec_3d_anomaly_detection \\
    --checkpoint_path ./exps/bagel/epoch_1.pth \\
    --save_path ./results/bagel/ \\
    --metrics pixel-level

# 2. 原有的图像级评估（现在会自动包含F1）
python test.py \\
    --dataset mvtec_pc_3d_rgb \\
    --data_path data/mvtec_3d_anomaly_detection \\
    --checkpoint_path ./exps/bagel/epoch_1.pth \\
    --save_path ./results/bagel/ \\
    --metrics image-level

# 3. 如果实现了新的metrics类型：
python test.py \\
    --dataset mvtec_pc_3d_rgb \\
    --data_path data/mvtec_3d_anomaly_detection \\
    --checkpoint_path ./exps/bagel/epoch_1.pth \\
    --save_path ./results/bagel/ \\
    --metrics pixel-level-f1
"""


if __name__ == '__main__':
    print("=" * 80)
    print("test.py中集成F1指标的示例代码")
    print("=" * 80)

    print("\n【方案1：最小修改（推荐）】")
    print(MINIMAL_PATCH)

    print("\n【命令行使用示例】")
    print(USAGE_EXAMPLES)

    print("\n【详细集成指南】")
    print("请查看: docs/F1_Metrics_Usage_Guide.md")

    print("\n【测试F1功能】")
    print("运行: python tests/test_f1_metrics.py")

    print("\n" + "=" * 80)
