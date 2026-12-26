#!/usr/bin/env python3
"""
Apples-to-apples throughput & UMA memory benchmark for NemoChonk-Nano-95B-MXFP4 Baton RL on dgx5 (sm_121a).
Measures:
  - T=256  (leg_len=256)
  - T=1024 (leg_len=512 and leg_len=1024)
  - T=4096 (leg_len=512 and leg_len=1024)
  - g=4 prefix-shared group (4 x T=1024 with 768-tok shared prompt + 256-tok unique completion)
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llama_cpp_baton_client import BatonEpisode, LlamaCppBatonClient


def make_synthetic_ep(base_ids: list[int], total_len: int, prompt_len: int) -> BatonEpisode:
    # Repeat realistic token IDs so MoE routing & activations are 100% realistic
    ids = []
    while len(ids) < total_len + 1:
        ids.extend(base_ids)
    ids = ids[: total_len + 1]
    n_comp = total_len - prompt_len
    mask = [0] * prompt_len + [1] * n_comp
    lp_dummy = [-1.0] * n_comp
    adv = [1.0] * n_comp
    return BatonEpisode(ids=ids, train_mask=mask, lp_pol=lp_dummy, lp_smp=lp_dummy, adv=adv)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8549")
    ap.add_argument("--r-att", type=int, default=16)
    ap.add_argument("--r-ffn", type=int, default=16)
    ap.add_argument("--r-exp", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="Skip T=4096 for fast iteration")
    args = ap.parse_args()

    cli = LlamaCppBatonClient(args.url, timeout=1800.0)
    init = cli.init_lora(r_att=args.r_att, r_ffn=args.r_ffn, r_exp=args.r_exp, alpha=16.0, seed=42)
    print(f"[bench] lora/init: n_tensors={init['n_tensors']} n_params={init['n_params']} vram_mib={init['vram_mib']:.1f}")

    # Generate a real 128-token seed sequence for realistic MoE routing distribution
    ro = cli.rollout(
        prompt=(
            "Write a thorough technical overview of GPU memory hierarchies, Tensor Core matrix "
            "multiplication pipelines, warp-level reductions, and shared-memory bank conflict avoidance."
        ),
        max_tokens=128,
        temperature=0.7,
        top_p=0.95,
        seed=42,
    )
    seed_ids = ro.prompt_ids + ro.comp_ids
    print(f"[bench] realistic seed length={len(seed_ids)}")

    # Warmup small step
    ep_w = make_synthetic_ep(seed_ids, 64, 32)
    cli.baton_step([ep_w], lr=0.0, do_step=False, use_is=False, leg_len=64)

    cases = [
        ("T=256  leg=256 ", [make_synthetic_ep(seed_ids, 256, 64)], 256),
        ("T=1024 leg=512 ", [make_synthetic_ep(seed_ids, 1024, 256)], 512),
        ("T=1024 leg=1024", [make_synthetic_ep(seed_ids, 1024, 256)], 1024),
    ]
    if not args.quick:
        # Build true 768-token shared prompt + 256-token unique completion per rollout
        shared_prompt = []
        while len(shared_prompt) < 768:
            shared_prompt.extend(seed_ids)
        shared_prompt = shared_prompt[:768]
        g4_eps = []
        for i in range(4):
            comp = []
            rot = seed_ids[(i * 31) % len(seed_ids) :] + seed_ids[: (i * 31) % len(seed_ids)]
            while len(comp) < 257:
                comp.extend(rot)
            ids = shared_prompt + comp[:257]
            mask = [0] * 768 + [1] * 256
            g4_eps.append(BatonEpisode(ids=ids, train_mask=mask, lp_pol=[-1.0] * 256, lp_smp=[-1.0] * 256, adv=[1.0] * 256))
        cases.extend([
            ("T=4096 leg=512 ", [make_synthetic_ep(seed_ids, 4096, 1024)], 512),
            ("T=4096 leg=1024", [make_synthetic_ep(seed_ids, 4096, 1024)], 1024),
            ("g=4x1024 (768p+256c) leg=512", g4_eps, 512),
        ])

    for name, eps, leg_len in cases:
        tot_toks = sum(len(e.ids) - 1 for e in eps)
        t0 = time.perf_counter()
        res = cli.baton_step(eps, lr=1e-5, do_step=True, use_is=False, leg_len=leg_len)
        dt = time.perf_counter() - t0
        eff_tok_s = tot_toks / dt
        print(
            f"[bench] {name:30s} | tot_toks={tot_toks:5d} | bwd_tok_s={res['bwd_tok_s']:7.2f} | "
            f"wall_tok_s={eff_tok_s:7.2f} | elapsed_ms={res['elapsed_ms']:9.1f} | "
            f"legs_grad={res['legs_grad']} legs_nograd={res['legs_nograd']} | "
            f"grad_norm={res['grad_norm']:.4f} | found_inf={res['found_inf']}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
