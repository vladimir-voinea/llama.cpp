#!/usr/bin/env python3
"""GPU + PyTorch Autograd STE Parity Test for Meta-Native Split Q4_1 Global + F16 SWA KV in sovereign-llama-cpp.

Verifies 1:1 bit-exact compatibility across:
  1. `volta_quantize_f32_to_q4_1` (C++ Baton)
  2. `ggml/src/ggml-cuda/cpy-utils.cuh::quantize_f32_q4_1_block` (llama-server rollout KV write)
  3. `ink_rl/kernels/kv4_global_triton.py::quantize_kv_q4_1_ref` (PyTorch/Triton Glimmer engine)
AND verifies 3-leg Baton forward + STE backward (`O`, `LSE`, `dQ`, `dK_leg`, `dV_leg`) for BOTH
Global `Q4_1` (`window=0`) and SWA `F16` (`window=256`) against exact PyTorch FP32 autograd STE!
"""
from __future__ import annotations

import ctypes
import math
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

WRAPPER_CU = r'''
#include "volta-rl-bwd-fattn.cuh"
#include "ggml-common.h"
#include "cpy-utils.cuh"

static __global__ void k_test_ggml_cpy_q4_1(const float * src, block_q4_1 * dst, int64_t n_blocks) {
    const int64_t ib = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (ib >= n_blocks) return;
    quantize_f32_q4_1_block(src + ib * 32, dst + ib);
}

extern "C" {

void c_quant_volta_q4_1(const float * src, void * dst, int64_t n_blocks) {
    volta_quantize_f32_to_q4_1(src, reinterpret_cast<volta_block_q4_1 *>(dst), n_blocks, 0);
    cudaDeviceSynchronize();
}

void c_quant_ggml_q4_1(const float * src, void * dst, int64_t n_blocks) {
    k_test_ggml_cpy_q4_1<<<(int)((n_blocks + 255) / 256), 256, 0, 0>>>(
        src, reinterpret_cast<block_q4_1 *>(dst), n_blocks);
    cudaDeviceSynchronize();
}

void c_dequant_volta_q4_1_f16(const void * src, void * dst, int64_t n_blocks) {
    volta_dequantize_q4_1_to_f16(reinterpret_cast<const volta_block_q4_1 *>(src), reinterpret_cast<half *>(dst), n_blocks, 0);
    cudaDeviceSynchronize();
}

void c_fattn_q4_1_fwd_lse(
    const void * Q, const void * K, const void * V, float * O, float * LSE,
    int T, int L_kv, int s_pos, int H, int H_kv, int window, float scale) {
    volta_fattn_q4_1_fwd_lse(
        reinterpret_cast<const half *>(Q),
        reinterpret_cast<const volta_block_q4_1 *>(K),
        reinterpret_cast<const volta_block_q4_1 *>(V),
        O, LSE, T, L_kv, s_pos, H, H_kv, window, scale, 0);
    cudaDeviceSynchronize();
}

void c_fattn_f16_fwd_lse(
    const void * Q, const void * K, const void * V, float * O, float * LSE,
    int T, int L_kv, int s_pos, int H, int H_kv, int window, float scale) {
    volta_fattn_f16_fwd_lse(
        reinterpret_cast<const half *>(Q),
        reinterpret_cast<const half *>(K),
        reinterpret_cast<const half *>(V),
        O, LSE, T, L_kv, s_pos, H, H_kv, window, scale, 0);
    cudaDeviceSynchronize();
}

void c_fattn_bwd_prep_d(const float * O, const float * dO, float * D, int T, int H) {
    volta_fattn_bwd_prep_d(O, dO, D, T, H, 0);
    cudaDeviceSynchronize();
}

void c_fattn_q4_1_bwd_dq(
    const void * Q, const void * K, const void * V,
    const float * dO, const float * LSE, const float * D, float * dQ,
    int T, int L_kv, int s_pos, int H, int H_kv, int window, float scale) {
    volta_fattn_q4_1_bwd_dq(
        reinterpret_cast<const half *>(Q),
        reinterpret_cast<const volta_block_q4_1 *>(K),
        reinterpret_cast<const volta_block_q4_1 *>(V),
        dO, LSE, D, dQ, T, L_kv, s_pos, H, H_kv, window, scale, 0);
    cudaDeviceSynchronize();
}

void c_fattn_f16_bwd_dq(
    const void * Q, const void * K, const void * V,
    const float * dO, const float * LSE, const float * D, float * dQ,
    int T, int L_kv, int s_pos, int H, int H_kv, int window, float scale) {
    volta_fattn_f16_bwd_dq(
        reinterpret_cast<const half *>(Q),
        reinterpret_cast<const half *>(K),
        reinterpret_cast<const half *>(V),
        dO, LSE, D, dQ, T, L_kv, s_pos, H, H_kv, window, scale, 0);
    cudaDeviceSynchronize();
}

void c_fattn_bwd_dkv_leg(
    const void * Q, const void * K_leg, const void * V_leg,
    const float * dO, const float * LSE, const float * D,
    float * dK_leg, float * dV_leg,
    int T, int s_pos, int H, int H_kv, int window, float scale) {
    volta_fattn_bwd_dkv_leg(
        reinterpret_cast<const half *>(Q),
        reinterpret_cast<const half *>(K_leg),
        reinterpret_cast<const half *>(V_leg),
        dO, LSE, D, dK_leg, dV_leg, T, s_pos, H, H_kv, window, scale, 0);
    cudaDeviceSynchronize();
}

} // extern "C"
'''


def quantize_kv_q4_1_ref_inline(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact spec from ink_rl/kernels/kv4_global_triton.py."""
    nb = x.shape[-1] // 32
    lead = x.shape[:-1]
    xf = x.detach().float().reshape(*lead, nb, 32)
    xmin = xf.amin(dim=-1).clamp(-65504.0, 65504.0)
    xmax = xf.amax(dim=-1).clamp(-65504.0, 65504.0)
    d_f16 = ((xmax - xmin) * (1.0 / 15.0)).clamp(0.0, 65504.0).to(torch.float16)
    m_f16 = xmin.to(torch.float16)
    d32 = d_f16.float().unsqueeze(-1)
    m32 = m_f16.float().unsqueeze(-1)
    inv_d = torch.where(d32 > 0.0, 1.0 / d32, torch.zeros_like(d32))
    q = torch.floor(((xf - m32) * inv_d).clamp(0.0, 15.0) + 0.5).to(torch.uint8)
    qs = (q[..., :16] | (q[..., 16:] << 4)).reshape(*lead, x.shape[-1] // 2).contiguous()
    dm = torch.stack((d_f16, m_f16), dim=-1).contiguous().view(torch.int32).squeeze(-1)
    return qs, dm


def dequant_q4_1_ref(qs: torch.Tensor, dm: torch.Tensor) -> torch.Tensor:
    lead = qs.shape[:-1]
    nb = dm.shape[-1]
    dm16 = dm.view(torch.float16).reshape(*lead, nb, 2)
    d = dm16[..., 0].float().unsqueeze(-1)
    m = dm16[..., 1].float().unsqueeze(-1)
    q = qs.reshape(*lead, nb, 16)
    lo = (q & 0x0F).float() * d + m
    hi = (q >> 4).float() * d + m
    return torch.cat([lo, hi], dim=-1).reshape(*lead, nb * 32)


def pack_aos_q4_1(qs: torch.Tensor, dm: torch.Tensor) -> np.ndarray:
    """Pack SoA (qs[..., nb*16], dm[..., nb]) -> GGML AoS block_q4_1 bytes [..., nb, 20]."""
    nb = dm.shape[-1]
    dm_u8 = dm.detach().cpu().numpy().view(np.uint8).reshape(-1, 4)
    qs_u8 = qs.detach().cpu().numpy().reshape(-1, 16)
    return np.concatenate([dm_u8, qs_u8], axis=-1).reshape(-1)


def compile_test_so(repo_root: str, arch: str) -> ctypes.CDLL:
    td = tempfile.mkdtemp(prefix="test_kv4_")
    wrap_cu = os.path.join(td, "wrap.cu")
    so_path = os.path.join(td, "libtest_volta_kv4.so")
    with open(wrap_cu, "w") as fp:
        fp.write(WRAPPER_CU)
    cuda_dir = os.path.join(repo_root, "ggml", "src", "ggml-cuda")
    cmd = [
        "/usr/local/cuda/bin/nvcc",
        "-O3", "-std=c++17", "--shared", "-Xcompiler", "-fPIC",
        f"-arch={arch}",
        f"-I{cuda_dir}",
        f"-I{os.path.join(repo_root, 'ggml', 'src')}",
        f"-I{os.path.join(repo_root, 'ggml', 'include')}",
        "-DGGML_USE_CUDA",
        os.path.join(cuda_dir, "volta-rl-bwd-fattn.cu"),
        wrap_cu,
        "-o", so_path,
    ]
    subprocess.check_call(cmd)
    lib = ctypes.CDLL(so_path)
    lib.c_quant_volta_q4_1.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib.c_quant_ggml_q4_1.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib.c_dequant_volta_q4_1_f16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    for fn in (lib.c_fattn_q4_1_fwd_lse, lib.c_fattn_f16_fwd_lse):
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ]
    lib.c_fattn_bwd_prep_d.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    for fn in (lib.c_fattn_q4_1_bwd_dq, lib.c_fattn_f16_bwd_dq):
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ]
    lib.c_fattn_bwd_dkv_leg.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
    ]
    return lib


def pytorch_ref_leg_ste(
    Q_leg: torch.Tensor,         # [T, H, 128] fp16
    K_all_f32: torch.Tensor,     # [L_kv, H_kv, 128] fp32
    V_all_f32: torch.Tensor,     # [L_kv, H_kv, 128] fp32
    dO_leg: torch.Tensor,        # [T, H, 128] fp32
    s_pos: int,
    window: int,
    use_q4_1: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact PyTorch FP32 autograd STE reference for one Baton leg [s_pos, s_pos + T)."""
    T, H, Hd = Q_leg.shape
    L_kv, H_kv, _ = K_all_f32.shape
    gqa = H // H_kv
    scale = 1.0 / math.sqrt(Hd)

    q_in = Q_leg.detach().float().requires_grad_(True)
    k_pre = K_all_f32[:s_pos].detach()
    v_pre = V_all_f32[:s_pos].detach()
    k_leg = K_all_f32[s_pos:s_pos + T].detach().clone().requires_grad_(True)
    v_leg = V_all_f32[s_pos:s_pos + T].detach().clone().requires_grad_(True)

    if use_q4_1:
        def ste_q4(x: torch.Tensor) -> torch.Tensor:
            qs, dm = quantize_kv_q4_1_ref_inline(x)
            xh = dequant_q4_1_ref(qs, dm).to(x.dtype)
            return x + (xh - x).detach()
        k_cat = torch.cat([ste_q4(k_pre).detach(), ste_q4(k_leg)], dim=0)
        v_cat = torch.cat([ste_q4(v_pre).detach(), ste_q4(v_leg)], dim=0)
    else:
        k_cat = torch.cat([k_pre.half().float().detach(), k_leg.half().float().detach() + (k_leg - k_leg.detach())], dim=0)
        v_cat = torch.cat([v_pre.half().float().detach(), v_leg.half().float().detach() + (v_leg - v_leg.detach())], dim=0)

    k_rep = k_cat.repeat_interleave(gqa, dim=1)  # [L_kv, H, 128]
    v_rep = v_cat.repeat_interleave(gqa, dim=1)

    # [H, T, L_kv]
    scores = torch.einsum("thd,lhd->htl", q_in, k_rep) * scale
    q_pos = torch.arange(s_pos, s_pos + T, device=Q_leg.device)[:, None]
    k_pos = torch.arange(0, L_kv, device=Q_leg.device)[None, :]
    mask = k_pos > q_pos
    if window > 0:
        mask = mask | ((q_pos - k_pos) >= window)
    scores = scores.masked_fill(mask[None, :, :], float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)  # [H, T]
    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum("htl,lhd->thd", probs, v_rep)
    loss = (out * dO_leg.float()).sum()
    dq, dk_leg, dv_leg = torch.autograd.grad(loss, (q_in, k_leg, v_leg))
    return out.detach(), lse.detach(), dq.detach(), dk_leg.detach(), dv_leg.detach()


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm().item() / max(b.float().norm().item(), 1e-8))


def main() -> None:
    repo = os.path.expanduser("~/sovereign-llama-cpp")
    cap = torch.cuda.get_device_capability(0)
    arch = f"sm_{cap[0]}{cap[1]}" + ("a" if cap[0] >= 9 else "")
    print(f"[kv4-test] compiling test wrapper for {arch} ({torch.cuda.get_device_name(0)})...", flush=True)
    lib = compile_test_so(repo, arch)

    # Gate 1: Bit-exact Q4_1 quantization across ALL 3 implementations
    torch.manual_seed(1234)
    T_q, H_kv, Hd = 1024, 2, 128
    x = torch.randn(T_q, H_kv, Hd, device="cuda", dtype=torch.float32) * 2.5
    x[0] = 0.0                          # zero block
    x[1] = 3.14159                      # constant non-zero block
    x[2, 0, :32] = torch.linspace(-70000.0, 70000.0, 32, device="cuda")  # FP16 clamp extremes
    x[3, 0, :32] = torch.arange(32, device="cuda", dtype=torch.float32) * 0.5  # exact .5 boundaries

    n_blocks = T_q * H_kv * (Hd // 32)
    buf_volta = torch.empty(n_blocks * 20, device="cuda", dtype=torch.uint8)
    buf_ggml = torch.empty(n_blocks * 20, device="cuda", dtype=torch.uint8)
    lib.c_quant_volta_q4_1(x.data_ptr(), buf_volta.data_ptr(), n_blocks)
    lib.c_quant_ggml_q4_1(x.data_ptr(), buf_ggml.data_ptr(), n_blocks)

    qs_ref, dm_ref = quantize_kv_q4_1_ref_inline(x)
    ref_aos = pack_aos_q4_1(qs_ref, dm_ref)
    v_aos = buf_volta.cpu().numpy()
    g_aos = buf_ggml.cpu().numpy()
    diff_v_g = int(np.sum(v_aos != g_aos))
    diff_v_r = int(np.sum(v_aos != ref_aos))
    print(f"[Gate 1] Q4_1 bit-exact quant ({n_blocks} blocks): volta_vs_ggml={diff_v_g} bytes, volta_vs_triton_ref={diff_v_r} bytes", flush=True)
    assert diff_v_g == 0, f"volta vs ggml cpy mismatch: {diff_v_g} bytes!"
    assert diff_v_r == 0, f"volta vs ink_rl kv4_global_triton ref mismatch: {diff_v_r} bytes!"

    # Gate 2: Bit-exact dequantize_q4_1 -> FP16 (clamped to FP16 max to prevent +INF when d rounds up at extremes)
    dq_f16 = torch.empty(T_q, H_kv, Hd, device="cuda", dtype=torch.float16)
    lib.c_dequant_volta_q4_1_f16(buf_volta.data_ptr(), dq_f16.data_ptr(), n_blocks)
    dq_ref = dequant_q4_1_ref(qs_ref, dm_ref).clamp(-65504.0, 65504.0).half()
    assert torch.isfinite(dq_f16).all().item(), "volta dequant produced non-finite value!"
    dq_diff = float((dq_f16.float() - dq_ref.float()).abs().max().item())
    print(f"[Gate 2] Q4_1 dequant->FP16 max_abs={dq_diff:.8f} (all_finite=True)", flush=True)
    assert dq_diff == 0.0, f"dequant mismatch: {dq_diff}"

    # Gate 3 & 4: 3-leg Baton Forward + STE Backward for Global Q4_1 (window=0) AND SWA F16 (window=256)
    H = 32
    L_tot = 1536
    leg_len = 512
    scale = 1.0 / math.sqrt(Hd)
    Q_all = (torch.randn(L_tot, H, Hd, device="cuda", dtype=torch.float32) * 0.5).half()
    K_all = torch.randn(L_tot, H_kv, Hd, device="cuda", dtype=torch.float32) * 0.5
    V_all = torch.randn(L_tot, H_kv, Hd, device="cuda", dtype=torch.float32) * 0.5
    dO_all = torch.randn(L_tot, H, Hd, device="cuda", dtype=torch.float32) * 0.5

    for mode_name, use_q4, window in [("Global_Q4_1_STE", True, 0), ("SWA_F16_W256", False, 256)]:
        if use_q4:
            k_cache = torch.empty(L_tot * H_kv * 4 * 20, device="cuda", dtype=torch.uint8)
            v_cache = torch.empty(L_tot * H_kv * 4 * 20, device="cuda", dtype=torch.uint8)
        else:
            k_cache = K_all.half().contiguous()
            v_cache = V_all.half().contiguous()

        max_o, max_lse, max_dq, max_dk, max_dv = 0.0, 0.0, 0.0, 0.0, 0.0
        for s_pos in (0, 512, 1024):
            T = leg_len
            L_kv = s_pos + T
            Q_leg = Q_all[s_pos:L_kv].contiguous()
            dO_leg = dO_all[s_pos:L_kv].contiguous()
            O_c = torch.empty(T, H, Hd, device="cuda", dtype=torch.float32)
            LSE_c = torch.empty(H, T, device="cuda", dtype=torch.float32)
            D_c = torch.empty(H, T, device="cuda", dtype=torch.float32)
            dQ_c = torch.empty(T, H, Hd, device="cuda", dtype=torch.float32)
            dK_c = torch.empty(T, H_kv, Hd, device="cuda", dtype=torch.float32)
            dV_c = torch.empty(T, H_kv, Hd, device="cuda", dtype=torch.float32)

            if use_q4:
                n_b = T * H_kv * 4
                off_b = s_pos * H_kv * 4 * 20
                lib.c_quant_volta_q4_1(K_all[s_pos:L_kv].contiguous().data_ptr(), k_cache.data_ptr() + off_b, n_b)
                lib.c_quant_volta_q4_1(V_all[s_pos:L_kv].contiguous().data_ptr(), v_cache.data_ptr() + off_b, n_b)
                lib.c_fattn_q4_1_fwd_lse(Q_leg.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), O_c.data_ptr(), LSE_c.data_ptr(), T, L_kv, s_pos, H, H_kv, window, scale)
                lib.c_fattn_bwd_prep_d(O_c.data_ptr(), dO_leg.data_ptr(), D_c.data_ptr(), T, H)
                lib.c_fattn_q4_1_bwd_dq(Q_leg.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), dO_leg.data_ptr(), LSE_c.data_ptr(), D_c.data_ptr(), dQ_c.data_ptr(), T, L_kv, s_pos, H, H_kv, window, scale)
                # STE: dequantize ONLY current leg's T tokens into FP16 scratch -> dK_leg, dV_leg
                K_leg_hat = torch.empty(T, H_kv, Hd, device="cuda", dtype=torch.float16)
                V_leg_hat = torch.empty(T, H_kv, Hd, device="cuda", dtype=torch.float16)
                lib.c_dequant_volta_q4_1_f16(k_cache.data_ptr() + off_b, K_leg_hat.data_ptr(), n_b)
                lib.c_dequant_volta_q4_1_f16(v_cache.data_ptr() + off_b, V_leg_hat.data_ptr(), n_b)
                lib.c_fattn_bwd_dkv_leg(Q_leg.data_ptr(), K_leg_hat.data_ptr(), V_leg_hat.data_ptr(), dO_leg.data_ptr(), LSE_c.data_ptr(), D_c.data_ptr(), dK_c.data_ptr(), dV_c.data_ptr(), T, s_pos, H, H_kv, window, scale)
            else:
                lib.c_fattn_f16_fwd_lse(Q_leg.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), O_c.data_ptr(), LSE_c.data_ptr(), T, L_kv, s_pos, H, H_kv, window, scale)
                lib.c_fattn_bwd_prep_d(O_c.data_ptr(), dO_leg.data_ptr(), D_c.data_ptr(), T, H)
                lib.c_fattn_f16_bwd_dq(Q_leg.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), dO_leg.data_ptr(), LSE_c.data_ptr(), D_c.data_ptr(), dQ_c.data_ptr(), T, L_kv, s_pos, H, H_kv, window, scale)
                lib.c_fattn_bwd_dkv_leg(Q_leg.data_ptr(), k_cache[s_pos:L_kv].contiguous().data_ptr(), v_cache[s_pos:L_kv].contiguous().data_ptr(), dO_leg.data_ptr(), LSE_c.data_ptr(), D_c.data_ptr(), dK_c.data_ptr(), dV_c.data_ptr(), T, s_pos, H, H_kv, window, scale)

            O_r, LSE_r, dQ_r, dK_r, dV_r = pytorch_ref_leg_ste(Q_leg, K_all[:L_kv], V_all[:L_kv], dO_leg, s_pos, window, use_q4)
            max_o = max(max_o, float((O_c - O_r).abs().max().item()))
            max_lse = max(max_lse, float((LSE_c - LSE_r).abs().max().item()))
            max_dq = max(max_dq, rel_err(dQ_c, dQ_r))
            max_dk = max(max_dk, rel_err(dK_c, dK_r))
            max_dv = max(max_dv, rel_err(dV_c, dV_r))

        print(
            f"[Gate 3/4] {mode_name:16s} (3 legs x 512, L=1536): "
            f"O_max={max_o:.2e} LSE_max={max_lse:.2e} dQ_rel={max_dq:.2e} dK_ste_rel={max_dk:.2e} dV_ste_rel={max_dv:.2e}",
            flush=True,
        )
        assert max_o < 5e-4, f"{mode_name} O mismatch: {max_o}"
        assert max_lse < 1e-4, f"{mode_name} LSE mismatch: {max_lse}"
        assert max_dq < 1e-3, f"{mode_name} dQ mismatch: {max_dq}"
        assert max_dk < 1e-3, f"{mode_name} dK_ste mismatch: {max_dk}"
        assert max_dv < 1e-3, f"{mode_name} dV_ste mismatch: {max_dv}"

    # Gate 5: Global KV memory reduction calculation
    b_f16 = 13 * 2 * 2 * 128 * 2
    b_q4 = 13 * 2 * 2 * 4 * 20
    print(f"[Gate 5] 13L Global KV footprint: F16={b_f16} B/tok vs Q4_1={b_q4} B/tok ({b_f16 / b_q4:.2f}x reduction!)", flush=True)
    print("ALL_GLIMMER_SPLIT_KV4_GATES_PASSED!", flush=True)


if __name__ == "__main__":
    main()
