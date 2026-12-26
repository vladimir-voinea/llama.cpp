#!/usr/bin/env python3
"""Inference Hillclimb Benchmark, Zero-Quality-Loss Gate & Parity Probe for Mistral 5 Nano 95B MXFP4.

Measures:
  - B=1 and B=8 decode tok/s, aggregate tok/s, step latency (ms/step), MTP acceptance rate
  - LoRA=OFF vs LoRA=ON (r_att=32, r_exp=4, non-zero B for real RL step!)
  - Parity gate: greedy token exact match against golden reference + /rl/rollout vs /rl/teacher_lp kl_k1/kl_max
  - Clean separation of prefill vs decode wall time via concurrent /rl/rollout calls
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import math
import os
import signal
import subprocess
import sys
import time
import urllib.request
from typing import Any

import numpy as np

# Diverse prompts (code, math, 3D vr::engine scene, prose) - non-repeating so no cache inflation!
PROMPTS_TEXT = [
    "Write a complete C++17 lock-free MPMC ring buffer using std::atomic with acquire/release ordering and explain every memory barrier.",
    "Solve step by step: find all real solutions to x^4 - 5x^3 + 6x^2 + 4x - 8 = 0 and verify each root by substitution.",
    "Design a procedural basalt sea-cliff terrain heightfield generator in C++ with domain-warped ridged multifractal noise and hydraulic erosion.",
    "Explain the thermodynamic efficiency limits of supercritical CO2 Brayton cycles compared to Rankine steam turbines in geothermal plants.",
    "Implement a compact Red-Black tree in Rust using arena indices instead of Box pointers, supporting insert, search, and in-order traversal.",
    "Derive the exact backward pass for grouped-query flash attention with sliding window masking and straight-through Q4_1 KV quantization.",
    "Write a Python script that parses ELF64 dynamic symbol tables without external libraries and prints all undefined glibc versioned symbols.",
    "Analyze how L2 cache associativity and LPDDR5X bank group conflicts affect sparse MoE matrix-vector bandwidth on unified-memory GPUs.",
]


class Client:
    def __init__(self, url: str, timeout: float = 600.0):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def get(self, path: str) -> dict[str, Any]:
        req = urllib.request.Request(self.url + path, method="GET")
        with self.opener.open(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.url + path,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.opener.open(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def health(self) -> bool:
        try:
            r = self.get("/health")
            return r.get("status") == "ok"
        except Exception:
            return False


def tokenize_prompts(cli: Client, texts: list[str]) -> list[list[int]]:
    out: list[list[int]] = []
    for t in texts:
        r = cli.post("/tokenize", {"content": f"<s>[INST] {t} [/INST]", "add_special": False})
        toks = r.get("tokens") or []
        out.append([int(x) for x in toks])
    return out


def run_wave(
    cli: Client,
    prompts: list[list[int]],
    *,
    b: int,
    max_tokens: int,
    temperature: float,
    use_lora: bool,
    seed_base: int,
) -> dict[str, Any]:
    def _one(idx: int) -> dict[str, Any]:
        p = prompts[idx % len(prompts)]
        t0 = time.monotonic()
        r = cli.post("/rl/rollout", {
            "prompt_ids": p,
            "n": 1,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 0.95,
            "top_k": 0,
            "min_p": 0.0,
            "seed": seed_base + idx * 1009,
            "save_cache": False,
            "id_slot": idx,
            "use_lora": use_lora,
        })
        wall = time.monotonic() - t0
        assert r.get("ok"), f"rollout failed: {r}"
        c = r["completions"][0]
        c["_wall_s"] = wall
        c["_prompt_ids"] = p
        return c

    t_wave0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=b) as ex:
        futs = [ex.submit(_one, i) for i in range(b)]
        results = [f.result() for f in futs]
    t_wave = time.monotonic() - t_wave0

    tot_tok = sum(len(c["comp_ids"]) for c in results)
    tot_draft = sum(int(c.get("n_drafted", 0)) for c in results)
    tot_acc = sum(int(c.get("n_accepted", 0)) for c in results)
    # Use timings.predicted_ms (pure decode time excluding prompt prefill!)
    pred_ms_list = [float((c.get("timings") or {}).get("predicted_ms", 0.0)) for c in results]
    prompt_ms_list = [float((c.get("timings") or {}).get("prompt_ms", 0.0)) for c in results]
    max_pred_s = max(pred_ms_list) * 1e-3 if any(pred_ms_list) else t_wave
    mean_pred_s = (sum(pred_ms_list) / len(pred_ms_list)) * 1e-3 if any(pred_ms_list) else t_wave
    # Estimate steps: each forward pass emits 1 + accepted_drafts tokens per active slot.
    # For B=1 exact steps = tot_tok - tot_acc; for B>1 approximate steps = mean(tok - acc)
    steps_per_slot = [max(1, len(c["comp_ids"]) - int(c.get("n_accepted", 0))) for c in results]
    mean_steps = sum(steps_per_slot) / len(steps_per_slot)
    max_steps = max(steps_per_slot)
    acc_rate = (tot_acc / tot_draft) if tot_draft > 0 else 0.0
    tok_per_step_slot = (tot_tok / sum(steps_per_slot)) if sum(steps_per_slot) > 0 else 1.0

    return {
        "b": b,
        "use_lora": use_lora,
        "temperature": temperature,
        "tot_tok": tot_tok,
        "wall_s": round(t_wave, 4),
        "max_pred_s": round(max_pred_s, 4),
        "max_prompt_ms": round(max(prompt_ms_list) if prompt_ms_list else 0.0, 1),
        "wall_agg_tok_s": round(tot_tok / max(t_wave, 1e-6), 2),
        "decode_agg_tok_s": round(tot_tok / max(max_pred_s, 1e-6), 2),
        "per_slot_decode_tok_s": round((tot_tok / b) / max(mean_pred_s, 1e-6), 2),
        "ms_per_step": round((max_pred_s * 1000.0) / max(max_steps, 1), 2),
        "mean_steps": round(mean_steps, 1),
        "tot_draft": tot_draft,
        "tot_acc": tot_acc,
        "acc_rate": round(acc_rate, 4),
        "tok_per_step_slot": round(tok_per_step_slot, 3),
        "results": results,
    }


def check_parity(cli: Client, comp: dict[str, Any], *, use_lora: bool) -> dict[str, float]:
    p_ids = comp["_prompt_ids"]
    c_ids = [int(x) for x in comp["comp_ids"]]
    lp_pol = np.frombuffer(base64.b64decode(comp["lp_pol_f32_b64"]), dtype=np.float32)
    ids = p_ids + c_ids
    mask = [0] * (len(p_ids) - 1) + [1] * len(c_ids)
    mask = mask[: len(ids) - 1]
    r = cli.post("/rl/teacher_lp", {
        "ids": ids,
        "train_mask_b64": base64.b64encode(bytes(mask)).decode("ascii"),
        "use_lora": use_lora,
        "leg_len": 512,
    })
    assert r.get("ok"), f"teacher_lp failed: {r}"
    lp_ref = np.frombuffer(base64.b64decode(r["teacher_lp_f32_b64"]), dtype=np.float32)
    n = min(len(lp_pol), len(lp_ref))
    diff = lp_pol[:n] - lp_ref[:n]
    return {
        "n_tok": int(n),
        "kl_k1": float(np.mean(diff)),
        "kl_abs_mean": float(np.mean(np.abs(diff))),
        "kl_max": float(np.max(np.abs(diff))),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-bin", default=os.path.expanduser("~/sovereign-llama-cpp/build/bin/llama-server"))
    ap.add_argument("--gguf", default=os.path.expanduser("~/models/NemoChonk-Nano-95B-MXFP4-GGUF/NemoChonk-Nano-95B-MXFP4.gguf"))
    ap.add_argument("--port", type=int, default=19820)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--np", type=int, default=8)
    ap.add_argument("--mtp-k", type=int, default=2)
    ap.add_argument("--spec-p-min", type=float, default=-1.0, help="If >=0, pass --spec-draft-p-min")
    ap.add_argument("--rl-exact-k", default="2")
    ap.add_argument("--pack12", type=int, default=1)
    ap.add_argument("--draft-q4", type=int, default=1)
    ap.add_argument("--ctk", default="f8_e4m3")
    ap.add_argument("--ctv", default="f8_e4m3")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--graph-debug", action="store_true")
    ap.add_argument("--nsys-out", default="")
    ap.add_argument("--only-b", type=int, default=0, help="If >0, run only this batch size with LoRA=ON (for focused nsys profile)")
    ap.add_argument("--only-lora", type=int, default=-1, help="0=OFF only, 1=ON only, -1=both")
    ap.add_argument("--golden-save", default="")
    ap.add_argument("--golden-check", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--log-file", default="/tmp/m5_hillclimb_server.log")
    args = ap.parse_args()

    cmd = [
        args.server_bin,
        "-m", args.gguf,
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "-c", str(args.ctx),
        "-np", str(args.np),
        "-ngl", "999",
        "--flash-attn", "on",
        "-b", "2048",
        "-ub", "512",
        "-ctk", args.ctk,
        "-ctv", args.ctv,
    ]
    if args.mtp_k > 0:
        cmd.extend(["--spec-type", "draft-mtp", "--spec-draft-n-max", str(args.mtp_k)])
        if args.spec_p_min >= 0.0:
            cmd.extend(["--spec-draft-p-min", str(args.spec_p_min)])

    if args.nsys_out:
        cmd = [
            "nsys", "profile",
            "-o", args.nsys_out,
            "--force-overwrite=true",
            "--trace=cuda,nvtx,osrt",
            "--cuda-graph-trace=node",
            "--stats=false",
        ] + cmd

    env = dict(os.environ)
    env["CUDA_MPS_PIPE_DIRECTORY"] = "/tmp/nomps"
    if args.rl_exact_k and args.rl_exact_k != "0":
        env["RL_EXACT_K"] = str(args.rl_exact_k)
    else:
        env.pop("RL_EXACT_K", None)
    if args.pack12:
        env["SM121_BF16_PACK12"] = "1"
    else:
        env.pop("SM121_BF16_PACK12", None)
    if args.draft_q4:
        env["MTP_DRAFT_LM_HEAD_Q4"] = "1"
    else:
        env.pop("MTP_DRAFT_LM_HEAD_Q4", None)
    if args.graph_debug:
        env["GGML_CUDA_GRAPH_DEBUG"] = "1"

    log_fp = open(args.log_file, "wb")
    t_boot0 = time.monotonic()
    print(f"[bench] launching: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, env=env, stdout=log_fp, stderr=subprocess.STDOUT, start_new_session=True)
    cli = Client(f"http://127.0.0.1:{args.port}", timeout=600.0)

    try:
        deadline = time.monotonic() + 240.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited rc={proc.returncode} (see {args.log_file})")
            if cli.health():
                break
            time.sleep(0.5)
        else:
            raise TimeoutError("server failed to boot")
        boot_s = time.monotonic() - t_boot0
        print(f"[bench] healthy in {boot_s:.1f}s (rl_exact_k={args.rl_exact_k}, mtp_k={args.mtp_k}, pack12={args.pack12})", flush=True)

        prompts = tokenize_prompts(cli, PROMPTS_TEXT)

        # Warmup
        _ = run_wave(cli, prompts, b=1, max_tokens=8, temperature=0.0, use_lora=False, seed_base=11)

        report: dict[str, Any] = {
            "config": {
                "rl_exact_k": args.rl_exact_k,
                "mtp_k": args.mtp_k,
                "pack12": args.pack12,
                "draft_q4": args.draft_q4,
                "ctx": args.ctx,
                "np": args.np,
                "ctk": args.ctk,
                "ctv": args.ctv,
                "boot_s": round(boot_s, 2),
            },
            "waves": [],
        }

        # Check LoRA modes
        lora_modes = [False, True] if args.only_lora < 0 else [bool(args.only_lora)]
        b_list = [args.only_b] if args.only_b > 0 else [1, args.np]

        lora_inited = False
        for use_lora in lora_modes:
            if use_lora and not lora_inited:
                r = cli.post("/rl/lora/init", {
                    "r": 32,
                    "r_exp": 4,
                    "alpha": 32.0,
                    "seed": 42,
                    "scale": 1.0,
                    "init_b_std": 0.002,
                })
                assert r.get("ok"), f"lora/init failed: {r}"
                print(f"[bench] LoRA initialized: {r}", flush=True)
                lora_inited = True
                # Warmup with LoRA
                _ = run_wave(cli, prompts, b=1, max_tokens=8, temperature=0.0, use_lora=True, seed_base=13)

            for b in b_list:
                # Greedy diagnostic wave
                w_g = run_wave(cli, prompts, b=b, max_tokens=args.max_tokens, temperature=0.0, use_lora=use_lora, seed_base=100)
                parity = None
                if b == 1 and not args.nsys_out:
                    parity = check_parity(cli, w_g["results"][0], use_lora=use_lora)
                w_summary = {k: v for k, v in w_g.items() if k != "results"}
                if parity is not None:
                    w_summary["parity"] = parity
                if b == 1 and not use_lora:
                    w_summary["greedy_tok_ids_0"] = w_g["results"][0]["comp_ids"][:64]
                report["waves"].append(w_summary)
                p_str = ""
                if parity:
                    p_str = f" | kl_k1={parity['kl_k1']:+.6f} kl_max={parity['kl_max']:.6f}"
                print(
                    f"[wave] LoRA={'ON ' if use_lora else 'OFF'} B={b} temp=0.0: "
                    f"decode_agg={w_summary['decode_agg_tok_s']:6.2f} tok/s | "
                    f"per_slot={w_summary['per_slot_decode_tok_s']:5.2f} tok/s | "
                    f"ms/step={w_summary['ms_per_step']:6.2f} | "
                    f"tok/step={w_summary['tok_per_step_slot']:.3f} (acc={w_summary['acc_rate']:.3f}){p_str}",
                    flush=True,
                )

                # Also measure temp=0.7 real sampling wave when not nsys-profiling
                if not args.nsys_out and b == args.np:
                    w_s = run_wave(cli, prompts, b=b, max_tokens=args.max_tokens, temperature=0.7, use_lora=use_lora, seed_base=500)
                    ws_sum = {k: v for k, v in w_s.items() if k != "results"}
                    report["waves"].append(ws_sum)
                    print(
                        f"[wave] LoRA={'ON ' if use_lora else 'OFF'} B={b} temp=0.7: "
                        f"decode_agg={ws_sum['decode_agg_tok_s']:6.2f} tok/s | "
                        f"per_slot={ws_sum['per_slot_decode_tok_s']:5.2f} tok/s | "
                        f"ms/step={ws_sum['ms_per_step']:6.2f} | "
                        f"tok/step={ws_sum['tok_per_step_slot']:.3f} (acc={ws_sum['acc_rate']:.3f})",
                        flush=True,
                    )

        if args.golden_save:
            for w in report["waves"]:
                if w["b"] == 1 and not w["use_lora"] and "greedy_tok_ids_0" in w:
                    with open(args.golden_save, "w") as fp:
                        json.dump({"greedy_tok_ids_0": w["greedy_tok_ids_0"]}, fp, indent=2)
                    print(f"[gate] saved golden ref -> {args.golden_save}", flush=True)
                    break

        if args.golden_check:
            with open(args.golden_check) as fp:
                ref = json.load(fp)["greedy_tok_ids_0"]
            for w in report["waves"]:
                if w["b"] == 1 and not w["use_lora"] and "greedy_tok_ids_0" in w:
                    got = w["greedy_tok_ids_0"]
                    mism = sum(1 for a, b_ in zip(ref, got) if a != b_)
                    print(f"[gate] golden greedy match: {len(ref) - mism}/{len(ref)} exact", flush=True)
                    assert mism == 0, f"GOLDEN GREEDY MISMATCH: {mism} tokens differ!"

        if args.out_json:
            with open(args.out_json, "w") as fp:
                json.dump(report, fp, indent=2)
    finally:
        # Cleanly SIGTERM so nsys flushes its qdrep/nsys-rep report!
        try:
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=20.0)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        log_fp.close()


if __name__ == "__main__":
    main()
