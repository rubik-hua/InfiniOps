import infini.ops
import pytest
import torch
import torch.nn.functional as F

from tests.utils import get_stream

if not hasattr(infini.ops, "CausalConv1dDecodeTiled"):
    pytest.skip("CausalConv1dDecodeTiled is unavailable", allow_module_level=True)


def _reference(x, weight, state, bias, indices, apply_silu):
    rows = x.shape[0]
    dim = x.shape[1]
    width = weight.shape[0]
    expected = torch.empty((rows, dim), dtype=x.dtype, device=x.device)
    captured = state.clone()
    for r in range(rows):
        slot = int(indices[r].item())
        window = torch.cat((captured[slot], x[r].unsqueeze(0)), dim=0)
        y = (window.float() * weight.float()).sum(dim=0)
        if bias is not None:
            y = y + bias.float()
        expected[r] = (F.silu(y) if apply_silu else y).to(x.dtype)
        captured[slot] = window[-(width - 1):]
    return expected, captured


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("apply_silu", [False, True])
@pytest.mark.smoke
def test_causal_conv1d_decode_tiled(device, implementation_index, dtype, rows, apply_silu):
    torch.manual_seed(0)
    dim, width, pool = 64, 4, 6
    x = torch.randn((rows, dim), dtype=dtype, device=device) * 0.5
    weight = torch.randn((width, dim), dtype=dtype, device=device) * 0.5
    state = torch.randn((pool, width - 1, dim), dtype=dtype, device=device) * 0.5
    bias = torch.randn((dim,), dtype=dtype, device=device) * 0.5
    indices = torch.tensor([3, 1, 5][:rows], dtype=torch.int32, device=device)
    initial = state.clone()
    out = torch.empty((rows, dim), dtype=dtype, device=device)

    def run():
        infini.ops.causal_conv1d_decode_tiled(
            x,
            weight,
            state,
            bias,
            indices,
            apply_silu,
            out,
            stream=get_stream(device),
            implementation_index=implementation_index,
        )

    expected, captured = _reference(x, weight, initial, bias, indices, apply_silu)
    run()
    torch.cuda.synchronize()
    atol = 2e-2 if dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(out, expected, atol=atol, rtol=atol)
    torch.testing.assert_close(state, captured, atol=atol, rtol=atol)

    if device == "cuda" and torch.version.cuda:
        state.copy_(initial)
        out.zero_()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, expected, atol=atol, rtol=atol)
        torch.testing.assert_close(state, captured, atol=atol, rtol=atol)
