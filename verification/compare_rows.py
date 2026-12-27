"""Check the multiset of active Adam constraint rows independently of their storage order."""

import torch


def row_differences(a, b, delta):
    """Compare values in storage order, then as multisets with exact FP32 multiplicities."""
    diff = (a != b).any(-1)
    # Copy only unequal states to the host. Normalize signed zero before comparing bytes.
    pairs = torch.stack([a[diff], b[diff]], 1).reshape(-1, 2, 384, 35)
    pairs = (pairs + 0.0).cpu().numpy()

    def multiset(x):
        return sorted(row.tobytes() for row in x)

    return dict(reordered_or_changed=len(pairs),
                changed_multiset=sum(multiset(x) != multiset(y) for x, y in pairs),
                different_on_equal_rows={k: int(x[~diff].count_nonzero()) for k, x in delta.items()})
