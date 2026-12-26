"""Numerical test for the fused packed GDN decode operator."""

import infini.ops
import pytest
import torch

from tests.utils import get_stream

if not hasattr(infini.ops, "fused_recurrent_gated_delta_rule_packed_decode"):
    pytest.skip(
        "`fused_recurrent_gated_delta_rule_packed_decode` is not available "
        "on this platform",
        allow_module_level=True,
    )


def _reference(mixed_qkv, a, b, A_log, dt_bias, state_matrix, scale,
               softplus_beta=1.0, softplus_threshold=20.0, use_qk_l2norm=True):
    # state_matrix: [HV, V, K] float64.
    qkv_dim = mixed_qkv.shape[-1]
    HV, V, K = state_matrix.shape
    H = (qkv_dim - HV * V) // (2 * K)
    q = mixed_qkv[0, 0, : H * K].reshape(H, K).double()
    k = mixed_qkv[0, 0, H * K : 2 * H * K].reshape(H, K).double()
    v = mixed_qkv[0, 0, 2 * H * K :].reshape(HV, V).double()
    x = a[0, 0].double() + dt_bias.double()
    bx = softplus_beta * x
    softplus = torch.where(
        bx <= softplus_threshold,
        torch.log1p(torch.exp(bx)) / softplus_beta,
        x,
    )
    g = -torch.exp(A_log.double()) * softplus
    beta = torch.sigmoid(b[0, 0].double())
    decay = torch.exp(g)
    out = torch.zeros(HV, V, dtype=torch.float64, device=mixed_qkv.device)
    updated = state_matrix.double().clone()
    ratio = HV // H
    for hv in range(HV):
        hk = hv // ratio
        if use_qk_l2norm:
            qh = q[hk] * torch.rsqrt(q[hk].square().sum() + 1e-6) * scale
            kh = k[hk] * torch.rsqrt(k[hk].square().sum() + 1e-6)
        else:
            qh = q[hk] * scale
            kh = k[hk]
        s = updated[hv] * decay[hv]
        kv = s @ kh
        delta = (v[hv] - kv) * beta[hv]
        out[hv] = s @ qh + delta * (kh @ qh)
        updated[hv] = s + torch.outer(delta, kh)
    return out, updated


@pytest.mark.parametrize("dtype,state_dtype,rtol,atol", (
    (torch.bfloat16, torch.float32, 4e-2, 4e-2),
    (torch.float16, torch.float32, 2e-2, 2e-2),
    (torch.bfloat16, torch.float16, 4e-2, 4e-2),
))
@pytest.mark.parametrize("is_h0_transposed", (True, False))
def test_fused_recurrent_gated_delta_rule_packed_decode(
        dtype, state_dtype, rtol, atol, is_h0_transposed, device):
    if device != "cuda":
        pytest.skip("packed decode provider is only active on kunlun")
    H, HV, K, V, pool = 2, 4, 128, 128, 3
    torch.manual_seed(0)
    mixed_qkv = torch.randn(
        1, 1, 2 * H * K + HV * V, dtype=dtype, device=device) * 0.5
    a = torch.randn(1, 1, HV, dtype=dtype, device=device) * 0.5
    b = torch.randn(1, 1, HV, dtype=dtype, device=device)
    A_log = torch.randn(HV, dtype=torch.float32, device=device) * 0.5
    dt_bias = torch.randn(HV, dtype=dtype, device=device) * 0.5
    state_shape = (
        (pool, HV, V, K) if is_h0_transposed else (pool, HV, K, V))
    state = torch.randn(*state_shape, dtype=state_dtype, device=device) * 0.5
    initial = state.clone()
    state_indices = torch.tensor((1,), dtype=torch.int32, device=device)
    out = torch.empty(1, 1, HV, V, dtype=dtype, device=device)
    scale = K ** -0.5
    infini.ops.fused_recurrent_gated_delta_rule_packed_decode(
        mixed_qkv, a, b, A_log, dt_bias, state, state_indices,
        1.0, 20.0, scale, True, is_h0_transposed, out,
        stream=get_stream(device))
    torch.cuda.synchronize()
    initial_matrix = (
        initial[1] if is_h0_transposed else initial[1].transpose(-1, -2))
    state_matrix = (
        state[1] if is_h0_transposed else state[1].transpose(-1, -2))
    ref_out, ref_state = _reference(
        mixed_qkv, a, b, A_log, dt_bias, initial_matrix, scale)
    torch.testing.assert_close(
        out[0, 0], ref_out.to(dtype), rtol=rtol, atol=atol)
    torch.testing.assert_close(
        state_matrix, ref_state.to(state_dtype), rtol=rtol, atol=atol)
    torch.testing.assert_close(state[0], initial[0], rtol=0, atol=0)
    torch.testing.assert_close(state[2], initial[2], rtol=0, atol=0)
