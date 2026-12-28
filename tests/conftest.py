"""Deterministic generated tests. No wall-clock assertions on shared hosts."""

try:
    from hypothesis import settings
except ImportError:  # Allow lightweight non-hypothesis unit tests without dev extras.
    settings = None

if settings is not None:
    settings.register_profile("ura", deadline=None, max_examples=50, derandomize=True)
    settings.load_profile("ura")
