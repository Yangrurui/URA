"""The row audit distinguishes a permutation from changed coefficients and multiplicities."""

from unittest import TestCase, main

import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from compare_rows import row_differences


class AssemblyComparison(TestCase):
    @settings(max_examples=60, deadline=None)
    @given(st.integers(0, 383), st.integers(1, 383), st.integers(0, 34))
    def test_only_the_multiset_matters(self, i, offset, field):
        j = (i + offset) % 384
        base = torch.zeros((4, 384, 35))
        base[:, i, field] = 1.0
        other = base.clone()
        other[0, [j, i]] = base[0, [i, j]]
        other[1, j] = base[1, i]
        other[2, i, field] = 1.0 + 2**-23
        other[3, j] = -0.0
        error = {"acc": torch.tensor([0, 1, 1, 1])}
        report = row_differences(base.flatten(1), other.flatten(1), error)
        self.assertEqual(report["reordered_or_changed"], 3)
        self.assertEqual(report["changed_multiset"], 2)
        self.assertEqual(report["different_on_equal_rows"], {"acc": 1})

    def test_identical_states(self):
        x = torch.zeros((3, 2, 384 * 35))
        report = row_differences(x, x, {"q": torch.zeros(3, 2)})
        self.assertEqual(report["reordered_or_changed"], 0)
        self.assertEqual(report["changed_multiset"], 0)


if __name__ == "__main__":
    main()
