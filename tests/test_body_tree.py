"""Check the exact parenthesization, not just the set of descendant bodies."""

from hypothesis import example, given, strategies as st

from ura.bench._body_tree import schedule


@given(st.lists(st.integers(min_value=0, max_value=31), max_size=31))
@example([0] * 31)
@example(list(range(31)))
@example([0, 0, 2, 3, 4, 5, 6, 7, 2, 9, 10, 11, 12, 13, 2, 15, 16, 17, 18, 19, 20, 21, 17, 23, 24, 25, 26])
def test_shuffle_schedule_preserves_order(choices):
    parents = [0] + [choice % i for i, choice in enumerate(choices, 1)]
    depths = [0]
    for p in parents[1:]:
        depths.append(depths[p] + 1)
    levels = [[i for i, d in enumerate(depths) if d == t] for t in range(max(depths) + 1)]
    moves = schedule(parents, levels)
    assert sum(mask.bit_count() for mask, _ in moves) == len(choices)
    for include_world in (False, True):
        expected = list(range(len(parents)))
        result = expected.copy()
        for children in reversed(levels[1:]):
            for child in children:
                p = parents[child]
                if p or include_world:
                    expected[p] = (expected[p], expected[child])
        for mask, offset in moves:
            before = result.copy()
            assert 0 < mask < (1 << len(parents))
            for p in range(int(not include_world), len(parents)):
                if mask & (1 << p):
                    result[p] = (before[p], before[p + offset])
        assert result == expected
