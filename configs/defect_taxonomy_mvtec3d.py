"""
MVTec-3D 数据集缺陷类型分类体系
基于实际数据集分析生成
生成日期: 2026-02-28
"""

# 全局缺陷类型定义（用于跨产品统计）
GLOBAL_DEFECT_TYPES = {
    0: 'good',            # 正常
    1: 'combined',        # 组合缺陷
    2: 'contamination',   # 污染
    3: 'crack',          # 裂纹
    4: 'cut',            # 切割
    5: 'hole',           # 孔洞
    6: 'bent',           # 弯曲
    7: 'thread',         # 螺纹问题
    8: 'color',          # 颜色异常
    9: 'open',           # 开口
}

# 产品类别特定的缺陷类型
PRODUCT_DEFECT_TAXONOMY = {
    'bagel': {
        'defect_types': ['good', 'combined', 'contamination', 'crack', 'hole'],
        'num_classes': 5,
        'class_names': {
            0: 'good',
            1: 'combined',
            2: 'contamination',
            3: 'crack',
            4: 'hole'
        },
        'class_names_inverse': {
            'good': 0,
            'combined': 1,
            'contamination': 2,
            'crack': 3,
            'hole': 4
        },
        'descriptions': {
            'good': 'flawless bagel, perfect bagel, unblemished bagel',
            'combined': 'bagel with combined defects, bagel with multiple defects',
            'contamination': 'bagel with contamination, dirty bagel, stained bagel',
            'crack': 'cracked bagel, bagel with crack defect',
            'hole': 'bagel with hole, bagel with holes'
        }
    },

    'cable_gland': {
        'defect_types': ['good', 'bent', 'cut', 'hole', 'thread'],
        'num_classes': 5,
        'class_names': {
            0: 'good',
            1: 'bent',
            2: 'cut',
            3: 'hole',
            4: 'thread'
        },
        'class_names_inverse': {
            'good': 0,
            'bent': 1,
            'cut': 2,
            'hole': 3,
            'thread': 4
        },
        'descriptions': {
            'good': 'flawless cable gland, perfect cable gland',
            'bent': 'bent cable gland, cable gland bent out of shape, deformed cable gland',
            'cut': 'cut cable gland, severed cable gland',
            'hole': 'cable gland with hole',
            'thread': 'cable gland with thread defect, damaged thread on cable gland'
        }
    },

    'carrot': {
        'defect_types': ['good', 'combined', 'contamination', 'crack', 'cut', 'hole'],
        'num_classes': 6,
        'class_names': {
            0: 'good',
            1: 'combined',
            2: 'contamination',
            3: 'crack',
            4: 'cut',
            5: 'hole'
        },
        'class_names_inverse': {
            'good': 0,
            'combined': 1,
            'contamination': 2,
            'crack': 3,
            'cut': 4,
            'hole': 5
        },
        'descriptions': {
            'good': 'flawless carrot, perfect carrot',
            'combined': 'carrot with combined defects',
            'contamination': 'carrot with contamination, dirty carrot',
            'crack': 'cracked carrot',
            'cut': 'cut carrot',
            'hole': 'carrot with hole'
        }
    },

    'cookie': {
        'defect_types': ['good', 'combined', 'contamination', 'crack', 'hole'],
        'num_classes': 5,
        'class_names': {
            0: 'good',
            1: 'combined',
            2: 'contamination',
            3: 'crack',
            4: 'hole'
        },
        'class_names_inverse': {
            'good': 0,
            'combined': 1,
            'contamination': 2,
            'crack': 3,
            'hole': 4
        },
        'descriptions': {
            'good': 'flawless cookie, perfect cookie',
            'combined': 'cookie with combined defects',
            'contamination': 'cookie with contamination',
            'crack': 'cracked cookie',
            'hole': 'cookie with hole'
        }
    },

    'dowel': {
        'defect_types': ['good', 'bent', 'combined', 'contamination', 'cut'],
        'num_classes': 5,
        'class_names': {
            0: 'good',
            1: 'bent',
            2: 'combined',
            3: 'contamination',
            4: 'cut'
        },
        'class_names_inverse': {
            'good': 0,
            'bent': 1,
            'combined': 2,
            'contamination': 3,
            'cut': 4
        },
        'descriptions': {
            'good': 'flawless dowel, perfect dowel',
            'bent': 'bent dowel',
            'combined': 'dowel with combined defects',
            'contamination': 'dowel with contamination',
            'cut': 'cut dowel'
        }
    },

    'foam': {
        'defect_types': ['good', 'color', 'combined', 'contamination', 'cut'],
        'num_classes': 5,
        'class_names': {
            0: 'good',
            1: 'color',
            2: 'combined',
            3: 'contamination',
            4: 'cut'
        },
        'class_names_inverse': {
            'good': 0,
            'color': 1,
            'combined': 2,
            'contamination': 3,
            'cut': 4
        },
        'descriptions': {
            'good': 'flawless foam, perfect foam',
            'color': 'foam with color defect, discolored foam',
            'combined': 'foam with combined defects',
            'contamination': 'foam with contamination',
            'cut': 'cut foam'
        }
    },

    'peach': {
        'defect_types': ['good', 'combined', 'contamination', 'cut', 'hole'],
        'num_classes': 5,
        'class_names': {
            0: 'good',
            1: 'combined',
            2: 'contamination',
            3: 'cut',
            4: 'hole'
        },
        'class_names_inverse': {
            'good': 0,
            'combined': 1,
            'contamination': 2,
            'cut': 3,
            'hole': 4
        },
        'descriptions': {
            'good': 'flawless peach, perfect peach',
            'combined': 'peach with combined defects',
            'contamination': 'peach with contamination',
            'cut': 'cut peach',
            'hole': 'peach with hole'
        }
    },

    'potato': {
        'defect_types': ['good', 'combined', 'contamination', 'cut', 'hole'],
        'num_classes': 5,
        'class_names': {
            0: 'good',
            1: 'combined',
            2: 'contamination',
            3: 'cut',
            4: 'hole'
        },
        'class_names_inverse': {
            'good': 0,
            'combined': 1,
            'contamination': 2,
            'cut': 3,
            'hole': 4
        },
        'descriptions': {
            'good': 'flawless potato, perfect potato',
            'combined': 'potato with combined defects',
            'contamination': 'potato with contamination',
            'cut': 'cut potato',
            'hole': 'potato with hole'
        }
    },

    'rope': {
        'defect_types': ['good', 'contamination', 'cut', 'open'],
        'num_classes': 4,
        'class_names': {
            0: 'good',
            1: 'contamination',
            2: 'cut',
            3: 'open'
        },
        'class_names_inverse': {
            'good': 0,
            'contamination': 1,
            'cut': 2,
            'open': 3
        },
        'descriptions': {
            'good': 'flawless rope, perfect rope',
            'contamination': 'rope with contamination, dirty rope',
            'cut': 'cut rope',
            'open': 'rope with open defect, opened rope'
        }
    },

    'tire': {
        'defect_types': ['good', 'combined', 'contamination', 'cut', 'hole'],
        'num_classes': 5,
        'class_names': {
            0: 'good',
            1: 'combined',
            2: 'contamination',
            3: 'cut',
            4: 'hole'
        },
        'class_names_inverse': {
            'good': 0,
            'combined': 1,
            'contamination': 2,
            'cut': 3,
            'hole': 4
        },
        'descriptions': {
            'good': 'flawless tire, perfect tire',
            'combined': 'tire with combined defects',
            'contamination': 'tire with contamination',
            'cut': 'cut tire',
            'hole': 'tire with hole'
        }
    }
}


def get_product_defect_info(product_name):
    """获取产品类别的缺陷信息"""
    if product_name not in PRODUCT_DEFECT_TAXONOMY:
        available = list(PRODUCT_DEFECT_TAXONOMY.keys())
        raise ValueError(f"Unknown product: {product_name}. Available products: {available}")
    return PRODUCT_DEFECT_TAXONOMY[product_name]


def get_all_products():
    """获取所有产品类别列表"""
    return list(PRODUCT_DEFECT_TAXONOMY.keys())


def get_defect_type_id(product_name, defect_name):
    """获取缺陷类型的ID"""
    info = get_product_defect_info(product_name)
    class_names_inverse = info['class_names_inverse']
    if defect_name not in class_names_inverse:
        available = list(class_names_inverse.keys())
        raise ValueError(f"Defect type '{defect_name}' not found in product '{product_name}'. Available: {available}")
    return class_names_inverse[defect_name]


def print_defect_summary():
    """打印缺陷类型摘要"""
    print("=" * 80)
    print("MVTec-3D 数据集缺陷类型分类体系")
    print("=" * 80)

    for product, info in sorted(PRODUCT_DEFECT_TAXONOMY.items()):
        print(f"\n【{product}】")
        print(f"  类别数量: {info['num_classes']}")
        print(f"  缺陷类型:")
        for idx, name in info['class_names'].items():
            print(f"    {idx}: {name}")


if __name__ == '__main__':
    print_defect_summary()
