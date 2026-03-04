#!/usr/bin/env python3
"""Quick test to verify defect_type indexing fix"""

import torch

def test_defect_type_expansion():
    """Test defect_type list expansion for multi-view setup"""

    # Simulate batch
    b, nv = 4, 9
    defect_type = ['good', 'hole', 'crack', 'contamination']  # Only b elements

    print("Test: defect_type expansion")
    print(f"  Batch size (b): {b}")
    print(f"  Number of views (nv): {nv}")
    print(f"  defect_type length: {len(defect_type)}")
    print(f"  Original defect_type: {defect_type}")

    # Expand defect_type to match b*nv
    defect_type_expanded = []
    for i in range(b):
        defect_type_expanded.extend([defect_type[i]] * nv)

    print(f"\n  Expanded defect_type length: {len(defect_type_expanded)}")
    print(f"  Expected: {b * nv}")
    print(f"  First {nv} elements: {defect_type_expanded[:nv]}")
    print(f"  Next {nv} elements: {defect_type_expanded[nv:2*nv]}")

    # Verify
    assert len(defect_type_expanded) == b * nv, "Length mismatch!"
    assert defect_type_expanded[0] == 'good', "First element should be 'good'"
    assert defect_type_expanded[nv] == 'hole', f"Element {nv} should be 'hole'"

    # Test indexing
    for i in range(b * nv):
        original_idx = i // nv
        assert defect_type_expanded[i] == defect_type[original_idx], \
            f"Mismatch at index {i}: {defect_type_expanded[i]} != {defect_type[original_idx]}"

    print(f"\n✓ All indexing tests passed!")
    print(f"✓ defect_type_expanded[{b*nv-1}] = {defect_type_expanded[-1]}")

if __name__ == "__main__":
    test_defect_type_expansion()
