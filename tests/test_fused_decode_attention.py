import infini.ops
import pytest
import torch

from tests.utils import get_stream


def _decode(q, key, value, scale, out, device, implementation_index):
    infini.ops.fused_decode_attention(
        q,
        key,
        value,
        scale,
        out,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )


@pytest.mark.parametrize(
    "heads,kv_heads,dim,length",
    [(1, 1, 8, 1), (6, 2, 64, 19), (4, 1, 256, 513), (2, 1, 512, 4096)],
)
@pytest.mark.parametrize(
    "dtype,rtol,atol",
    [
        (torch.float32, 2e-5, 2e-5),
        (torch.float16, 3e-3, 1e-3),
        (torch.bfloat16, 2e-2, 7e-3),
    ],
)
def test_fused_decode_attention(
    heads, kv_heads, dim, length, dtype, rtol, atol, device, implementation_index
):
    # Sliced views preserve padding between heads and between cache rows.
    q = torch.randn((heads, dim + 4), device=device, dtype=dtype)[:, :dim]
    k, v = torch.randn((2, kv_heads, length + 2, dim + 4), device=device, dtype=dtype)[
        :, :, 1:-1, :dim
    ]
    storage = torch.full((heads, dim + 4), -7.0, device=device, dtype=dtype)
    scale = dim**-0.5
    _decode(q, k, v, scale, storage[:, :dim], device, implementation_index)
    groups = heads // kv_heads
    scores = (q.float()[:, None, :] * k.repeat_interleave(groups, dim=0).float()).sum(
        -1
    )
    scores = (scores * scale).to(dtype)
    weights = torch.softmax(scores.float(), dim=-1).to(dtype)
    expected = (
        (weights.float().unsqueeze(-1) * v.repeat_interleave(groups, dim=0).float())
        .sum(1)
        .to(dtype)
    )
    torch.testing.assert_close(storage[:, :dim], expected, rtol=rtol, atol=atol)
    assert (storage[:, dim:] == -7).all()


def test_preserves_double_logits(device, implementation_index):
    if device != "cpu":
        q = torch.ones((1, 1), device=device, dtype=torch.float64)
        k = q.view(1, 1, 1)
        with pytest.raises((RuntimeError, ValueError), match="support"):
            _decode(q, k, k, 1.0, torch.empty_like(q), device, implementation_index)
        return
    q = torch.ones((1, 1), device=device, dtype=torch.float64)
    # These logits differ in FP64 and round to the same value in FP32.
    k = q.new_tensor([2**24, 2**24 + 1]).view(1, 2, 1)
    v = q.new_tensor([0, 1]).view(1, 2, 1)
    out = torch.empty_like(q)
    _decode(q, k, v, 1.0, out, device, implementation_index)
    expected = torch.softmax(k, dim=1)[:, -1, :]
    torch.testing.assert_close(out, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("length", [0, 4097])
def test_unsupported_cache_length(length, device, implementation_index):
    q = torch.ones((2, 8), device=device)
    cache = torch.ones((1, length, 8), device=device)
    out = torch.full_like(q, -7)
    with pytest.raises((ValueError, RuntimeError), match="support"):
        _decode(q, cache, cache, 1.0, out, device, implementation_index)
    assert (out == -7).all()


@pytest.mark.parametrize(
    "bad", ["gqa", "key_dim", "value_dtype", "last_axis", "overlap", "output_shape"]
)
def test_invalid_metadata(bad, device, implementation_index):
    q = torch.ones((4, 8), device=device)
    k = torch.ones(
        (3 if bad == "gqa" else 2, 3, 9 if bad == "key_dim" else 8), device=device
    )
    v = k.half() if bad == "value_dtype" else k
    if bad == "last_axis":
        q = torch.ones((4, 16), device=device)[:, ::2]
    out = torch.full_like(q, -7)
    if bad == "overlap":
        out = out[:1].expand_as(q)
    if bad == "output_shape":
        out = out.flatten()
    with pytest.raises((RuntimeError, ValueError), match="support"):
        _decode(q, k, v, 1.0, out, device, implementation_index)
    assert (out == -7).all()


@pytest.mark.parametrize(
    "dtype,gap", [(torch.float16, 0.3125), (torch.bfloat16, 0.0625)]
)
def test_normalize_before_rounding(dtype, gap, device, implementation_index):
    # Choose logits for which rounding the exponent and then normalizing
    # changes the last bit of the probability.
    q = torch.ones((1, 1), dtype=dtype, device=device)
    k = q.new_tensor([0.0, -gap]).view(1, 2, 1)
    v = q.new_tensor([0.0, 1.0]).view(1, 2, 1)
    out = torch.empty_like(q)
    _decode(q, k, v, 1.0, out, device, implementation_index)
    expected = torch.softmax(k.float(), dim=1)[:, 1, :].to(dtype)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
