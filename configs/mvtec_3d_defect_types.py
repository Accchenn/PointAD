# configs/mvtec_3d_defect_types.py
#
# MVTec-3D AD product to defect type mapping for multi-class anomaly detection
# Note: "combined" defect type is excluded per user requirement

# MVTec-3D AD product to defect type mapping
product_type2defect_type_mvtec_3d = {
    'bagel': ['good', 'contamination', 'crack', 'hole'],
    'cookie': ['good', 'contamination', 'crack', 'hole'],
    'cable_gland': ['good', 'bent', 'cut', 'hole', 'thread'],
    'carrot': ['good', 'contamination', 'crack', 'cut', 'hole'],
    'dowel': ['good', 'bent', 'contamination', 'cut'],
    'foam': ['good', 'color', 'contamination', 'cut'],
    'peach': ['good', 'contamination', 'cut', 'hole'],
    'potato': ['good', 'contamination', 'cut', 'hole'],
    'rope': ['good', 'contamination', 'cut', 'open'],
    'tire': ['good', 'contamination', 'cut', 'hole'],
}

# All unique defect types across all products
all_defect_types = ['good', 'contamination', 'crack', 'hole',
                    'bent', 'cut', 'thread', 'color', 'open']

# Defect type to index mapping (for ground truth encoding)
defect_type_to_idx = {
    'good': 0,
    'contamination': 1,
    'crack': 2,
    'hole': 3,
    'bent': 4,
    'cut': 5,
    'thread': 6,
    'color': 7,
    'open': 8,
}

# Index to defect type mapping
idx_to_defect_type = {v: k for k, v in defect_type_to_idx.items()}


def get_product_defect_types(product_name):
    """Get defect types for a specific product."""
    if product_name not in product_type2defect_type_mvtec_3d:
        raise ValueError(f"Unknown product: {product_name}. "
                        f"Available: {list(product_type2defect_type_mvtec_3d.keys())}")
    return product_type2defect_type_mvtec_3d[product_name]


def get_num_classes(product_name):
    """Get number of classes (including 'good') for a product."""
    return len(get_product_defect_types(product_name))


if __name__ == '__main__':
    # Print defect type summary
    print("MVTec-3D AD Defect Type Mapping")
    print("=" * 60)
    for product, defects in sorted(product_type2defect_type_mvtec_3d.items()):
        print(f"{product:15s}: {defects}")
    print("=" * 60)
    print(f"Total unique defect types: {len(all_defect_types)}")
    print(f"All defect types: {all_defect_types}")
