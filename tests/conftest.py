"""Deterministic generated tests. No wall-clock assertions on shared hosts."""

from hypothesis import settings

settings.register_profile("ura", deadline=None, max_examples=50, derandomize=True)
settings.load_profile("ura")
