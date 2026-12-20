import infini.ops
import pytest
import torch

from tests.utils import get_stream


def _apply(
    q, qw, k, kw, v, table, positions, kc, vc, offset, out, device, implementation_index
):
    infini.ops.fused_qkv_norm_rope_cache(
        q,
        qw,
        k,
        kw,
        v,
        table,
        positions,
        1e-6,
        offset,
        kc,
        vc,
        out,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )


def _rms(x, weight=None):
    y = x.float() * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + 1e-6)
    if weight is not None:
        y = y * weight.float()
    return y.to(x.dtype)


def _rotate(x, table, positions):
    cos, sin = table.index_select(0, positions).unsqueeze(1).chunk(2, dim=-1)
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).to(x.dtype)


@pytest.mark.parametrize(
    "tokens,dim,share", [(1, 64, False), (3, 256, False), (5, 512, True)]
)
@pytest.mark.parametrize(
    "dtype,atol",
    [(torch.float32, 3e-6), (torch.bfloat16, 0.032), (torch.float16, 0.004)],
)
def test_fused_qkv_norm_rope_cache(
    tokens, dim, share, dtype, atol, device, implementation_index
):
    packed = torch.randn((tokens, 8, dim), device=device, dtype=dtype)
    q, k, v = packed.split((4, 2, 2), dim=1)
    qw, kw = torch.randn((2, dim), device=device, dtype=dtype)
    phases = torch.randn((tokens + 2, dim // 2), device=device)
    table = torch.cat([phases.cos(), phases.sin()], dim=1).to(dtype)
    positions = torch.arange(tokens + 1, 1, -1, device=device, dtype=torch.int64)
    storage = torch.full((2, 2, tokens + 3, dim + 2), -7.0, device=device, dtype=dtype)
    kc, vc = storage[:, :, :, :dim]
    expected = storage.clone()
    if share:
        k = kw = v = kc = vc = None
    else:
        expected[0, :, 3:, :dim] = _rotate(_rms(k, kw), table, positions).transpose(
            0, 1
        )
        expected[1, :, 3:, :dim] = _rms(v).transpose(0, 1)
    q_out = torch.empty_like(q)
    _apply(
        q,
        qw,
        k,
        kw,
        v,
        table,
        positions,
        kc,
        vc,
        3,
        q_out,
        device,
        implementation_index,
    )
    torch.testing.assert_close(
        q_out, _rotate(_rms(q, qw), table, positions), rtol=0, atol=atol
    )
    torch.testing.assert_close(storage, expected, rtol=0, atol=atol)


@pytest.mark.parametrize(
    "bad",
    [
        "past_end",
        "negative",
        "wrong_dtype",
        "bad_positions",
        "missing_cache",
        "wrong_rank",
        "odd_dim",
        "empty_table",
    ],
)
def test_rejects_invalid_metadata_before_writing(bad, device, implementation_index):
    dim = 7 if bad == "odd_dim" else 8
    q = torch.ones((2, 1, dim), device=device)
    w = torch.ones(dim, device=device)
    pos = torch.tensor(
        [0, 1],
        device=device,
        dtype=torch.int32 if bad == "bad_positions" else torch.int64,
    )
    table = torch.ones((0 if bad == "empty_table" else 2, dim), device=device)
    store = torch.full((2, 1, 6, dim), -7.0, device=device)
    kc, vc = store[:, :, 1:5]
    offset = {"past_end": 3, "negative": -1}.get(bad, 2)
    if bad == "wrong_dtype":
        vc = vc.double()
    if bad == "missing_cache":
        kc = None
    if bad == "wrong_rank":
        q = q.flatten()
    out = torch.full_like(q, -7)
    with pytest.raises((ValueError, RuntimeError), match="support"):
        _apply(
            q, w, q, w, q, table, pos, kc, vc, offset, out, device, implementation_index
        )
    assert (store == -7).all() and (out == -7).all()


@pytest.mark.parametrize("tokens", [65535, 65536])
def test_long_prefill_grid(tokens, device, implementation_index):
    # At 65536 tokens a CUDA grid with one y block per token cannot launch.
    q = torch.ones((tokens, 1, 8), device=device)
    table = q.new_tensor([[1.0] * 4 + [0.0] * 4])
    pos = torch.zeros(tokens, device=device, dtype=torch.int64)
    out = torch.full_like(q, -7)
    _apply(
        q,
        q[0, 0],
        None,
        None,
        None,
        table,
        pos,
        None,
        None,
        0,
        out,
        device,
        implementation_index,
    )
    torch.testing.assert_close(out, _rms(q), rtol=0, atol=1e-6)


def test_position_values_are_checked_on_each_call(device, implementation_index):
    q = torch.ones((3, 1, 8), device=device)
    table = q.new_tensor([[1.0] * 4 + [0.0] * 4, [0.0] * 4 + [1.0] * 4])
    storage = torch.full((2, 1, 3, 8), -7.0, device=device)
    kc, vc = storage
    out = torch.full_like(q, -7)
    pos = torch.zeros(3, device=device, dtype=torch.int64)
    w = q[0, 0]
    for values in ([0, 0, 0], [-1, 1, 2]):
        storage.fill_(-7)
        out.fill_(-7)
        pos.copy_(pos.new_tensor(values))
        _apply(q, w, q, w, q, table, pos, kc, vc, 0, out, device, implementation_index)
        valid = (pos >= 0) & (pos < len(table))
        expected = torch.full_like(q, -7)
        expected[valid] = _rotate(_rms(q[valid]), table, pos[valid])
        torch.testing.assert_close(out, expected)
        torch.testing.assert_close(kc, expected.transpose(0, 1))
        expected[valid] = _rms(q[valid])
        torch.testing.assert_close(vc, expected.transpose(0, 1))


def test_double_normalization(device, implementation_index):
    q = torch.tensor([[[1.0, 1.000000001]]], dtype=torch.float64, device=device)
    pos = torch.zeros(1, device=device, dtype=torch.int64)
    out = torch.full_like(q, -7)
    args = (
        q,
        torch.ones_like(q[0, 0]),
        None,
        None,
        None,
        q.new_tensor([[1, 0]]),
        pos,
        None,
        None,
        0,
        out,
        device,
        implementation_index,
    )
    if device == "cpu":
        _apply(*args)
        expected = q * torch.rsqrt(
            q.square().mean(-1, keepdim=True) + float(torch.tensor(1e-6))
        )
        torch.testing.assert_close(out, expected, atol=1e-13, rtol=1e-13)
    else:
        with pytest.raises((RuntimeError, ValueError), match="support"):
            _apply(*args)
        assert (out == -7).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_round_products_before_rotary_add(dtype, device, implementation_index):
    # Eager Transformers 5.20.2 stores each product in the input dtype.
    # The two possible orders differ even with a one-token, one-head input.
    q = torch.ones((1, 1, 2), device=device, dtype=dtype)
    w = q.new_tensor([1.125, 0.875])
    angle = torch.tensor(0.25, device=device)
    table = torch.stack((angle.cos(), angle.sin())).view(1, 2).to(dtype)
    pos = torch.zeros(1, device=device, dtype=torch.int64)
    out = torch.empty_like(q)
    _apply(
        q,
        w,
        None,
        None,
        None,
        table,
        pos,
        None,
        None,
        0,
        out,
        device,
        implementation_index,
    )
    expected = _rotate(_rms(q, w), table, pos)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
