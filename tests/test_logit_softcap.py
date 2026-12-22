import infini.ops
import pytest

import torch
from tests.utils import get_stream


@pytest.mark.parametrize("cap", [7.25, 16.0, 30.0])
@pytest.mark.parametrize("n", [1, 255, 256, 257, 65280])
def test_logit_softcap(device, implementation_index, n, cap):
    """Compare every finite BF16 bit pattern and guard both sides of the view."""
    bits = torch.arange(-32768, 32768, dtype=torch.int32).short()
    finite = bits.view(torch.bfloat16)
    finite = finite[torch.isfinite(finite)]
    assert len(finite) == 65280
    buf = torch.full((n + 2,), 3.5, dtype=torch.bfloat16, device=device)
    x = buf[1:-1].view(1, 1, n)
    x.copy_(finite[:n].to(device))
    expected = torch.tanh(x / cap) * cap
    infini.ops.logit_softcap(
        x, cap, x, stream=get_stream(device), implementation_index=implementation_index
    )
    torch.testing.assert_close(x, expected, atol=0, rtol=0)
    assert buf[0].item() == buf[-1].item() == 3.5
