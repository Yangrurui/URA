"""Each check includes backward. Matching values alone misses residual-order drift."""

import pytest
import torch
from hypothesis import example, given, settings, strategies as st

from ura.model import _bf16
from ura.model.wav_transformer import RMSNorm, _apply_rope


@pytest.fixture(scope="module")
def kernels():
    if not torch.cuda.is_available() or not _bf16.supported(torch.device("cuda")):
        pytest.skip("specialized CUDA implementation unavailable")
    device = torch.device("cuda", torch.cuda.current_device())
    return tuple((device, op) for op in _bf16.compile_ops(device))


def check(x, actual, expected, grad):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    a, = torch.autograd.grad(actual, x, grad)
    b, = torch.autograd.grad(expected, x, grad)
    torch.testing.assert_close(a, b, rtol=0, atol=0)


@settings(max_examples=32)
@given(st.sampled_from([32, 64, 128, 256, 320, 512, 640]), st.integers(0, 65535), st.booleans())
def test_rms_residual_adjoint(kernels, rows, seed, residual):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    layer = RMSNorm(256).cuda().requires_grad_(False)
    layer.weight.normal_(generator=rng)
    x = torch.randn((rows, 1, 256), device="cuda", generator=rng, dtype=torch.bfloat16, requires_grad=True)
    expected = layer(x)
    layer._rms_op = kernels[0]
    actual = layer(x)
    assert actual.grad_fn.name().endswith("_RMSBackward")
    if residual:
        expected, actual = expected + x, actual + x
    grad = torch.randn(expected.shape, device="cuda", generator=rng)
    check(x, actual, expected, grad)


@settings(max_examples=24)
@given(st.sampled_from([32, 64, 128]), st.sampled_from([8, 10]), st.integers(0, 65535))
def test_rotary_strided_inputs(kernels, batch, length, seed):
    rng = torch.Generator(device="cuda").manual_seed(seed)

    def rand(*shape):
        return torch.randn(shape, device="cuda", generator=rng, dtype=torch.bfloat16)

    x = rand(batch, length, 4, 64).transpose(1, 2).requires_grad_()
    positions = tuple(rand(2, length, 32).float().unbind(0))
    grad = rand(batch, 4, 23, 64)[:, :, 4:4+length]
    actual = _bf16.rotate(kernels[1], x, positions)
    check(x, actual, _apply_rope(x, positions), grad)


def test_fused_ops_refuse_unvalidated_layouts(kernels):
    x = torch.ones(32, 256, device="cuda", dtype=torch.bfloat16)
    weight = torch.ones(256, device="cuda")
    assert _bf16.norm(kernels[0], x[:-1], weight, 1e-6) is None
    assert _bf16.norm(kernels[0], x.float(), weight, 1e-6) is None
    assert _bf16.norm(kernels[0], x, weight.requires_grad_(), 1e-6) is None
    pos = tuple(x[:, :32] for _ in range(2))
    assert _bf16.rotate(kernels[1], x.view(1, 4, 32, 64), pos) is None


@settings(max_examples=45)
@example(1, 2, 0, True)
@given(st.sampled_from([1, 4, 8, 10]), st.sampled_from([2, 3]), st.integers(0, 65535), st.booleans())
def test_packed_projection_keeps_per_branch_reductions(kernels, length, parts, seed, leaf):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    width = 1024 if parts == 2 else 256
    matrix = torch.randn((parts * width, 256), device="cuda", generator=rng).bfloat16()
    x = torch.randn((32, length, 256), device="cuda", generator=rng, dtype=torch.bfloat16, requires_grad=True)
    if not leaf:
        x = x.clone()
    norm = RMSNorm(256).cuda().requires_grad_(False)
    norm.weight.normal_(generator=rng)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = norm(x)
        expected = tuple(torch.nn.functional.linear(h, w) for w in matrix.chunk(parts))
    norm._rms_op = kernels[0]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        actual = norm(x, matrix, parts)
    assert actual[0].grad_fn.name().endswith("_RMSBackward")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    grad = torch.randn((32, length, parts * width), device="cuda", generator=rng).bfloat16()
    grads = grad.chunk(parts, -1)
    baseline, = torch.autograd.grad(expected, x, grads)
    result, = torch.autograd.grad(actual, x, grads)
    torch.testing.assert_close(result, baseline, rtol=0, atol=0)


@pytest.fixture(scope="module")
def rotation(kernels):
    from ura._rotations import compile_rotation
    return compile_rotation(kernels[0][0])


@settings(max_examples=48)
@given(st.sampled_from([32, 128, 256, 320]), st.integers(0, 65535), st.sampled_from([0.01, 1, 4, 16, 50]))
def test_packed_gate_and_two_adjoints(kernels, rows, seed, scale):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn((rows, 2048), generator=rng, device="cuda") * scale).bfloat16().requires_grad_()
    gate, up = x.chunk(2, -1)
    grad = torch.randn((rows, 2052), generator=rng, device="cuda").bfloat16()[:, :1024]
    actual = _bf16.gate(kernels[2], gate, up)
    check(x, actual, torch.nn.functional.silu(gate) * up, grad)


@settings(max_examples=64)
@example(49, 1)
@given(st.integers(1, 1025), st.integers(0, 65535))
def test_rotation_values_and_adjoint(rotation, count, seed):
    from ura import _rotations
    from ura.interfaces import mat_to_quat, quat_to_mat, yaw_mat

    rng = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((count, 4), generator=rng, device="cuda")
    edge = x.new_tensor([[1,0,0,0], [0,1,0,0], [0,0,-1,0], [0,0,0,1], [1,1,1,1], [1,0,1,0], [0,0,0,0]])
    x = torch.cat((x, edge)).requires_grad_()
    matrix = quat_to_mat(x).detach().requires_grad_()
    for fn, value in ((quat_to_mat, x), (yaw_mat, matrix), (mat_to_quat, matrix)):
        expected = fn(value)
        with _rotations.using(rotation):
            actual = fn(value)
        check(value, actual, expected, torch.randn(expected.shape, generator=rng, device="cuda"))
    assert _rotations.transform(matrix, _rotations.HEADING) is None
