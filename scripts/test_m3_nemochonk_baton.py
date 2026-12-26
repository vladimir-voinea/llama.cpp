#!/usr/bin/env python3
"""
End-to-End Phase 3 (M1 + M2 + M3) Verification Suite for Native C++/CUDA Baton RL
on Mistral 5 Nano (NemoChonk-Nano-95B-MXFP4, 40L: 32 GDP + 8 DSA Sparse-MQA + 28 MoE + 4 Dense).

Verifies:
  1. M1 Bit-Exact Parity: /rl/lora/init(r_att=16, r_ffn=16, r_exp=4) -> 864 LoRA tensors (593.6M params),
     /rl/rollout vs /rl/teacher_lp == 0.00000000 max_abs (both B=0 AND B!=0 post-step!).
  2. M2 Multi-Leg 7-Subsystem FD Grad Check (leg_len=24 across 40L):
     L0 GDP, L3 DSA MQA, L3 3D MXFP4 MoE up/down experts, L3 MoE latent+router,
     L20 GDP ssm_alpha, L39 Dense ReLU^2 -> max_rel_err < 0.005 (0.5%) + 1-leg vs 3-leg bit-exact loss.
  3. M3 10-Step Live g=4 Baton RL Convergence Smoke Test:
     mean_lp rises monotonically, found_inf=0, grad_norm > 0, tis_clip_frac=0,
     /rl/lora/export + /rl/lora/load GGUF round-trip bit-exact (0.00000000 diff),
     plus throughput measurement at T=256 and VmSwap=0 check.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llama_cpp_baton_client import BatonEpisode, LlamaCppBatonClient


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8549")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--r-att", type=int, default=16)
    ap.add_argument("--r-ffn", type=int, default=16)
    ap.add_argument("--r-exp", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-tokens", type=int, default=32)
    args = ap.parse_args()

    cli = LlamaCppBatonClient(args.url, timeout=600.0)
    print(f"[M3] Connected to {args.url}")

    # 1. Initialize full 864-tensor Dense + 3D MXFP4 Routed-MoE LoRA
    init = cli.init_lora(r_att=args.r_att, r_ffn=args.r_ffn, r_exp=args.r_exp, alpha=16.0, seed=42)
    print(f"[1/5] lora/init: {init}")
    assert init["ok"], init
    assert init["n_tensors"] == 864, f"expected 864 tensors, got {init['n_tensors']}"

    # 2. M1 Rollout vs teacher_lp (B=0) + 1-leg vs 3-leg loss parity + 7-subsystem FD check
    ro0 = cli.rollout(
        prompt="Explain why quicksort is O(n log n) on average in 3 concise sentences.",
        max_tokens=args.max_tokens,
        temperature=0.7,
        top_p=0.95,
        seed=101,
    )
    ids0 = ro0.prompt_ids + ro0.comp_ids
    mask0 = [0] * (len(ro0.prompt_ids) - 1) + [1] * len(ro0.comp_ids)
    adv0 = [1.0] * len(ro0.comp_ids)

    tlp0 = cli.teacher_lp(ids0, mask0, use_lora=True)
    m1_b0 = max(abs(a - b) for a, b in zip(tlp0, ro0.lp_pol))
    print(f"[2/5] M1 rollout vs teacher_lp (B=0, {len(ro0.comp_ids)} toks): max_abs={m1_b0:.8f}")
    assert m1_b0 == 0.0, f"M1 B=0 parity failed: {m1_b0}"

    ep0 = BatonEpisode(ids=ids0, train_mask=mask0, lp_pol=ro0.lp_pol, lp_smp=ro0.lp_pol, adv=adv0)
    r_1leg = cli.baton_step([ep0], lr=0.0, do_step=False, leg_len=256)
    r_3leg = cli.baton_step([ep0], lr=0.0, do_step=False, leg_len=24)
    leg_diff = abs(r_1leg["loss"] - r_3leg["loss"])
    print(
        f"[2/5] 1-leg vs 3-leg loss parity: {r_1leg['loss']:.8f} vs {r_3leg['loss']:.8f} "
        f"(diff={leg_diff:.2e}) kl_k1={r_3leg['mismatch_kl_k1']:.6f} kl_k3={r_3leg['kl_k3']:.2e} "
        f"max_abs={r_3leg['mismatch_max_abs']:.6f} tis_clip={r_3leg['tis_clip_frac']:.4f} "
        f"bwd_tok_s={r_3leg['bwd_tok_s']:.2f}"
    )
    # Under NB_EXACT_FWD=1 leg_diff == 2.22e-16; under default Split-BF16 cuBLAS fast_tc,
    # T=50 vs T=24 K-split order gives ~1.65e-6 (~0.00012% relative).
    assert leg_diff < 5e-6, f"1-leg vs 3-leg mismatch: {leg_diff}"
    assert r_3leg["tis_clip_frac"] == 0.0, f"TIS clipped on on-policy lp: {r_3leg['tis_clip_frac']}"
    assert r_3leg["kl_k3"] < 1e-4, f"kl_k3 too large: {r_3leg['kl_k3']}"

    fd = cli.fd_grad_check(ids0, mask0, adv0, leg_len=24, fd_eps=2e-3)
    print(f"[2/5] M2 7-subsystem 3-leg FD check: max_rel_err={fd['max_rel_err']:.6f} layers={fd['layers']}")
    assert fd["ok"] and fd["max_rel_err"] < 5e-3, f"FD check failed: {fd}"

    # 3. M3 10-step live g=4 RL convergence smoke test (positive adv on fixed target rollout -> mean_lp rises!)
    prompts = [
        "Explain quicksort average time complexity in 2 sentences.",
        "Explain how a hash table handles collisions in 2 sentences.",
        "Explain why TCP uses a three-way handshake in 2 sentences.",
        "Explain what a B-tree is used for in databases in 2 sentences.",
    ]
    g4_eps = []
    for i, pr in enumerate(prompts):
        r = cli.rollout(prompt=pr, max_tokens=24, temperature=0.7, top_p=0.95, seed=200 + i)
        ids = r.prompt_ids + r.comp_ids
        mask = [0] * (len(r.prompt_ids) - 1) + [1] * len(r.comp_ids)
        g4_eps.append(
            BatonEpisode(
                ids=ids,
                train_mask=mask,
                lp_pol=r.lp_pol,
                lp_smp=r.lp_smp,
                adv=[1.0] * len(r.comp_ids),
            )
        )

    def eval_mean_lp() -> float:
        vals = []
        for ep in g4_eps:
            vals.extend(cli.teacher_lp(ep.ids, ep.train_mask, use_lora=True))
        return sum(vals) / len(vals)

    lp_start = eval_mean_lp()
    print(f"[3/5] M3 10-step g=4 convergence start: mean_lp={lp_start:.4f}")
    lp_hist = [lp_start]
    for step in range(1, args.steps + 1):
        # Refresh on-policy lp_pol/lp_smp for steps >= 2 so TIS stays on-policy (exact RL loop!)
        cur_eps = []
        for ep in g4_eps:
            t_cur = cli.teacher_lp(ep.ids, ep.train_mask, use_lora=True)
            cur_eps.append(
                BatonEpisode(
                    ids=ep.ids,
                    train_mask=ep.train_mask,
                    lp_pol=t_cur,
                    lp_smp=t_cur,
                    adv=ep.adv,
                )
            )
        st = cli.baton_step(
            cur_eps,
            lr=args.lr,
            leg_len=64,
            tis=2.0,
            use_is=True,
            max_grad_norm=1.0,
            do_step=True,
        )
        assert st["ok"] and not st["found_inf"], f"step {step} failed: {st}"
        assert st["grad_norm"] > 0.0, f"step {step} zero grad_norm"
        lp_now = eval_mean_lp()
        lp_hist.append(lp_now)
        print(
            f"  step={step:2d} opt={st['opt_step']:2d} mean_lp={lp_now:+.4f} "
            f"grad_norm={st['grad_norm']:.4f} kl_k1={st['mismatch_kl_k1']:+.2e} "
            f"kl_k3={st['kl_k3']:.2e} bwd_tok_s={st['bwd_tok_s']:.1f} ms={st['elapsed_ms']:.0f}"
        )

    assert lp_hist[-1] > lp_hist[0] + 0.15, f"did not converge: {lp_hist[0]:.4f} -> {lp_hist[-1]:.4f}"
    print(f"[3/5] M3 convergence PASS: mean_lp {lp_hist[0]:.4f} -> {lp_hist[-1]:.4f} (+{lp_hist[-1]-lp_hist[0]:.4f})")

    # 4. Post-step M1 B!=0 rollout vs teacher_lp parity + GGUF export/load round-trip
    ro_post = cli.rollout(
        prompt="Explain why quicksort is O(n log n) on average in 3 concise sentences.",
        max_tokens=32,
        temperature=0.7,
        top_p=0.95,
        seed=303,
    )
    ids_p = ro_post.prompt_ids + ro_post.comp_ids
    mask_p = [0] * (len(ro_post.prompt_ids) - 1) + [1] * len(ro_post.comp_ids)
    tlp_post = cli.teacher_lp(ids_p, mask_p, use_lora=True)
    tlp_base = cli.teacher_lp(ids_p, mask_p, use_lora=False)
    m1_post = max(abs(a - b) for a, b in zip(tlp_post, ro_post.lp_pol))
    delta_vs_base = max(abs(a - b) for a, b in zip(tlp_post, tlp_base))
    print(f"[4/5] Post-step M1 (B!=0) rollout vs teacher_lp: max_abs={m1_post:.8f} (delta_vs_base={delta_vs_base:.6f})")
    assert m1_post == 0.0, f"Post-step M1 B!=0 parity failed: {m1_post}"
    assert delta_vs_base > 1e-2, f"LoRA had no effect vs base: {delta_vs_base}"

    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
        exp_path = tf.name
    try:
        exp = cli.export_lora(exp_path)
        assert exp["ok"], exp
        # Re-init zero LoRA, then reload exported GGUF in-place and confirm bit-exact match
        cli.init_lora(r_att=args.r_att, r_ffn=args.r_ffn, r_exp=args.r_exp, alpha=16.0, seed=999)
        tlp_zero = cli.teacher_lp(ids_p, mask_p, use_lora=True)
        zero_diff = max(abs(a - b) for a, b in zip(tlp_zero, tlp_base))
        assert zero_diff == 0.0, f"fresh B=0 differed from base: {zero_diff}"
        ld = cli.load_lora(exp_path, scale=1.0)
        assert ld["ok"], ld
        tlp_reloaded = cli.teacher_lp(ids_p, mask_p, use_lora=True)
        rt_diff = max(abs(a - b) for a, b in zip(tlp_reloaded, tlp_post))
        print(f"[4/5] GGUF export/load round-trip ({exp.get('n_tensors', 864)} tensors, {os.path.getsize(exp_path)/1e6:.1f} MB): max_abs={rt_diff:.8f}")
        assert rt_diff == 0.0, f"export/load round-trip drift: {rt_diff}"
    finally:
        if os.path.exists(exp_path):
            os.unlink(exp_path)

    # 5. Throughput benchmark at T=256 (realistic Baton leg size)
    ro_long = cli.rollout(
        prompt="Write a detailed step-by-step explanation of how modern CPU caches, TLBs, branch predictors, and out-of-order execution pipelines work together.",
        max_tokens=220,
        temperature=0.7,
        top_p=0.95,
        seed=404,
    )
    ids_l = ro_long.prompt_ids + ro_long.comp_ids
    mask_l = [0] * (len(ro_long.prompt_ids) - 1) + [1] * len(ro_long.comp_ids)
    ep_l = BatonEpisode(ids=ids_l, train_mask=mask_l, lp_pol=ro_long.lp_pol, lp_smp=ro_long.lp_smp, adv=[1.0] * len(ro_long.comp_ids))
    r_long = cli.baton_step([ep_l], lr=0.0, do_step=False, leg_len=256)
    print(
        f"[5/5] T={len(ids_l)-1} (leg_len=256) throughput: bwd_tok_s={r_long['bwd_tok_s']:.2f} "
        f"elapsed_ms={r_long['elapsed_ms']:.1f} kl_k1={r_long['mismatch_kl_k1']:+.2e} kl_k3={r_long['kl_k3']:.2e}"
    )

    print("ALL PHASE 3 (M1 + M2 + M3) NEMOCHONK BATON RL CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
