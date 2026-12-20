import infini.ops
import pytest
import torch
import torch.nn.functional as F

from tests.utils import get_stream


@pytest.mark.parametrize("tokens", [1, 2, 3, 16, 17, 33, 257])
def test_routed_experts(tokens, device, implementation_index):
    """Exercise direct and packed dispatch, partial tiles and skewed routing."""
    hidden, intermediate, experts, k = 64, 32, 8, 3
    options = dict(dtype=torch.bfloat16, device=device)
    x = torch.randn(tokens, hidden, **options)
    gu = torch.randn(experts, 2 * intermediate, hidden, **options) / 8
    down = torch.randn(experts, hidden, intermediate, **options) / 8
    ids = torch.tensor([[5, 0, 3]] * tokens, device=device, dtype=torch.int32)
    ids[1::2, 2] = 6
    scores = torch.rand(tokens, k, device=device, dtype=torch.float32)
    out = torch.empty_like(x)
    infini.ops.routed_experts(
        x,
        gu,
        down,
        scores,
        ids,
        None,
        "gelu_tanh",
        out,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    expected = torch.zeros_like(x, dtype=torch.float32)

    for expert in range(experts):
        gate, up = F.linear(x, gu[expert]).chunk(2, dim=-1)
        y = F.linear(F.gelu(gate, approximate="tanh") * up, down[expert])
        weight = (scores * (ids == expert)).sum(dim=-1, keepdim=True)
        expected += y.float() * weight

    torch.testing.assert_close(out, expected.bfloat16(), atol=0.02, rtol=0.02)


@pytest.mark.parametrize("tokens", [16, 17, 2048])
def test_gemma_routing_boundary(tokens, device, implementation_index):
    """Use distinguishable token and expert values across the direct cutoff."""
    experts, k, hidden = 128, 8, 32
    options = dict(device=device, dtype=torch.bfloat16)
    x = torch.zeros(tokens, hidden, **options)
    x[:, 0] = 1
    x[:, 1] = torch.arange(tokens, device=device) % 31 + 1
    gu = torch.zeros(experts, 2 * hidden, hidden, **options)
    gu[:, 0, 0] = 8
    gu[:, hidden, 1] = 1
    down = torch.zeros(experts, hidden, hidden, **options)
    down[:, 0, 0] = torch.arange(experts, device=device) + 1
    ids = (
        torch.arange(tokens * k, device=device, dtype=torch.int32).view(tokens, k)
        % experts
    )
    scores = (
        torch.arange(1, k + 1, device=device, dtype=torch.float32).repeat(tokens, 1)
        / 64
    )
    out = torch.empty_like(x)
    infini.ops.routed_experts(
        x,
        gu,
        down,
        scores,
        ids,
        None,
        "gelu_tanh",
        out,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    expected = torch.zeros_like(x)
    projected = (8 * x[:, 1:2].float() * (ids.float() + 1)).bfloat16()
    expected[:, 0] = (projected.float() * scores).sum(dim=1).bfloat16()
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.parametrize("tokens", [1, 2, 3, 33, 257])
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_routed_experts_local_map(tokens, rank, dtype, device, implementation_index):
    """Check mixed ownership, all-remote tokens and both dispatch layouts."""
    e, k, h = 8, 4, 32
    opts = dict(device=device, dtype=torch.bfloat16)
    x = torch.ones(tokens, h, **opts)
    gu = torch.zeros(e, 2 * h, h, **opts)
    gu[:, 0, 0] = 8
    gu[:, h, 0] = 1
    down = torch.zeros(e, h, h, **opts)
    down[:, 0, 0] = torch.arange(1, e + 1, device=device) + e * rank
    ids = torch.tensor(
        [[0, 7, 8, 15], [0, 1, 2, 3], [8, 9, 10, 11]], device=device, dtype=torch.int32
    ).repeat((tokens + 2) // 3, 1)[:tokens]
    scores = (
        torch.arange(1, k + 1, device=device, dtype=torch.float32).repeat(tokens, 1)
        / 16
    )
    mapping = torch.full((2 * e,), -1, device=device, dtype=torch.int32)
    mapping[rank * e : (rank + 1) * e] = torch.arange(
        e, device=device, dtype=torch.int32
    )
    out = torch.empty_like(x, dtype=dtype)
    infini.ops.routed_experts(
        x,
        gu,
        down,
        scores,
        ids,
        mapping,
        "gelu_tanh",
        out,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    expected = torch.zeros_like(out)
    expected[:, 0] = (
        (scores * (ids.float() + 1) * 8 * ((ids >= e * rank) & (ids < e * (rank + 1))))
        .sum(1)
        .to(dtype)
    )
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.parametrize("tokens", [1, 5])
@pytest.mark.parametrize("first_id", [1, 0, -1, 4])
def test_local_partial_precision_and_invalid_ids(
    tokens, first_id, device, implementation_index
):
    """Keep the local sum in FP32 and distinguish remote from invalid IDs."""
    h = 32
    options = dict(device=device, dtype=torch.bfloat16)
    x = torch.ones(tokens, h, **options)
    gu = torch.zeros(2, 2 * h, h, **options)
    gu[:, 0, 0] = 8
    gu[:, h, 0] = 1
    down = torch.zeros(2, h, h, **options)
    down[:, 0, 0] = 1
    mapping = torch.tensor([-1, 0, 1, -1], device=device, dtype=torch.int32)
    ids = torch.tensor([[1, 3]] * tokens, device=device, dtype=torch.int32)
    ids[0, 0] = first_id
    scores = torch.full(
        (tokens, 2), 0.25 + 1 / 4096, device=device, dtype=torch.float32
    )
    out = torch.empty_like(x, dtype=torch.float32)
    infini.ops.routed_experts(
        x,
        gu,
        down,
        scores,
        ids,
        mapping,
        "gelu_tanh",
        out,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    expected = torch.zeros_like(out)
    expected[:, 0] = 2 + 1 / 512

    if first_id == 0:
        expected[0] = 0
    elif first_id in (-1, 4):
        expected[0] = float("nan")

    torch.testing.assert_close(out, expected, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize("tokens", [1, 33])
@pytest.mark.parametrize("partial", ["bf16", "tp", "ep"])
def test_routed_experts_round_weighted_product(
    tokens, partial, device, implementation_index
):
    """The FP32 products 0.3 * 8 and 0.1 * (-24) must cancel exactly."""
    h = 32
    options = dict(device=device, dtype=torch.bfloat16)
    x = torch.ones(tokens, h, **options)
    gu = torch.zeros(2, 2 * h, h, **options)
    gu[:, 0, 0] = 8
    gu[:, h, 0] = 1
    down = torch.zeros(2, h, h, **options)
    down[0, 0, 0], down[1, 0, 0] = 1, -3
    ids = torch.tensor([[0, 1]] * tokens, device=device, dtype=torch.int32)
    scores = torch.tensor([[0.3, 0.1]] * tokens, device=device, dtype=torch.float32)
    mapping = (
        torch.arange(2, device=device, dtype=torch.int32) if partial == "ep" else None
    )
    out = torch.empty_like(x, dtype=torch.float32 if partial != "bf16" else x.dtype)
    infini.ops.routed_experts(
        x,
        gu,
        down,
        scores,
        ids,
        mapping,
        "gelu_tanh",
        out,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    torch.testing.assert_close(out, torch.zeros_like(out), atol=0, rtol=0)


@pytest.mark.parametrize("tokens", [1, 33])
def test_routed_experts_width_partial(tokens, device, implementation_index):
    """Unmapped TP must preserve contributions smaller than one BF16 ULP."""
    h = 32
    opts = dict(device=device, dtype=torch.bfloat16)
    x = torch.ones(tokens, h, **opts)
    gu = torch.zeros(2, 2 * h, h, **opts)
    gu[:, 0, 0] = 8
    gu[:, h, 0] = 1
    down = torch.zeros(2, h, h, **opts)
    down[:, 0, 0] = 1
    ids = torch.tensor([[0, 1]] * tokens, device=device, dtype=torch.int32)
    scores = torch.tensor(
        [[0.25, 1 / 4096]] * tokens, device=device, dtype=torch.float32
    )
    out = torch.empty_like(x, dtype=torch.float32)
    infini.ops.routed_experts(
        x,
        gu,
        down,
        scores,
        ids,
        None,
        "gelu_tanh",
        out,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    expected = torch.zeros_like(out)
    expected[:, 0] = 2 + 1 / 512
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
