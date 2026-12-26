#!/usr/bin/env python3
"""
Long-Context + Multi-Session Mixed-Length + Long-Ctx Prefill Hillclimb Harness
for Mistral 5 Nano (NemoChonk-Nano-95B-MXFP4) on dgx5 (GB10 sm_121a).

Covers:
  - Regime A (Long-ctx solo serving): B=1 at 64K, 128K, 200K, (optional 300K)
    with non-repeating unique tokens + exact 200K needle-in-a-haystack check
  - Regime B (Multi-session mixed-length & uniform long RL):
    B=4 mixed [8K, 32K, 96K, 200K] and B=8 mixed [8K, 16K, 32K, 48K, 64K, 96K, 128K, 192K]
    plus uniform 64K x 8 (RL_EXACT_K=2 LoRA=ON)
  - Regime C (Long-ctx cold prefill & incremental +2K/+8K tool-result prefill on 200K cached KV)
  - Optional nsys profiling of 200K solo decode, 200K+4K incremental prefill, and B=4 mixed decode
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import subprocess
import sys
import time
import urllib.request
from typing import Any

import numpy as np


def _opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 900.0) -> Any:
    op = _opener()
    if payload is None:
        with op.open(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with op.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_healthy(base: str, timeout_s: float = 240.0) -> float:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            r = http_json(f"{base}/health", timeout=2.0)
            if r.get("status") == "ok":
                return time.monotonic() - t0
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("llama-server did not become healthy")


def tokenize(base: str, text: str, add_special: bool = False) -> list[int]:
    r = http_json(f"{base}/tokenize", {"content": text, "add_special": add_special, "parse_special": True})
    return [int(t) for t in r["tokens"]]


def make_nonrepeating_haystack(base: str, target_tokens: int, seed: int, needle: str | None = None, needle_frac: float = 0.45) -> list[int]:
    """Generate a non-repeating varied token sequence of exact target_tokens length (no prefix/repetition artifacts)."""
    # Build a pool of ~64 varied short sentences tokenized once per call (fast, ~5ms)
    vocab_bank = [
        "Module telemetry confirmed nominal pressure across turbine stage alpha during thermal soak.",
        "The compiler pass folds constant stride expressions before scheduling vector loads into shared memory.",
        "Archival logs from the southern observatory note clear atmospheric seeing above three thousand meters.",
        "Inventory ledger entry updated with calibrated torque values and stainless fastener batch identifiers.",
        "Distributed consensus converged after four heartbeat intervals without triggering a leader re-election.",
        "Hydrological gauges along the upper basin recorded steady snowmelt discharge through late afternoon.",
        "Kernel profiling highlighted uncoalesced global memory transactions on strided matrix transposes.",
        "Botanical field notes cataloged alpine sedge colonies thriving along granite scree slopes.",
        "Acoustic interferometry detected subtle harmonic drift in the secondary magnetic bearing assembly.",
        "Maritime navigation charts mark submerged basalt shoals two nautical miles southwest of the headland.",
        "Photometric calibration curves remained linear across six orders of magnitude in exposure time.",
        "Structural finite-element meshes refined around the flanged joint lowered peak von Mises stress.",
        "Packet capture analysis isolated transient retransmission bursts correlated with bufferbloat queues.",
        "Geochemical assays of the drill core revealed elevated magnesium silicate concentrations at depth.",
        "Scheduling heuristics balanced memory-bandwidth-bound kernels alongside compute-heavy tensor tiles.",
        "Seismic stations across the ridge registered low-frequency tremors preceding the pressure drop.",
    ]
    rng = random.Random(seed)
    sent_toks = [tokenize(base, " " + s, add_special=False) for s in vocab_bank]
    # Also sprinkle unique numeric record tags so no 32-token window repeats across 300K!
    tag_prefix = tokenize(base, " [REC-", add_special=False)
    tag_suffix = tokenize(base, "]", add_special=False)
    digit_toks = [tokenize(base, str(d), add_special=False) for d in range(10)]

    prefix = tokenize(base, "[INST] Read the archival records below carefully and answer the final question concisely.\n", add_special=True)
    suffix = tokenize(
        base,
        "\nQuestion: What is the exact calibration code hidden in the archival records? Reply with just the code and a 2-sentence technical summary. [/INST]",
        add_special=False,
    )
    needle_toks = tokenize(base, f"\nCRITICAL RECORD: The exact calibration code is {needle}. Remember {needle}.\n", add_special=False) if needle else []

    body_budget = max(64, target_tokens - len(prefix) - len(suffix) - len(needle_toks))
    needle_pos = int(body_budget * needle_frac) if needle else -1

    body: list[int] = []
    rec_id = seed * 100000 + 1
    inserted = False
    while len(body) < body_budget:
        if needle and not inserted and len(body) >= needle_pos:
            body.extend(needle_toks)
            inserted = True
        # Unique tag
        body.extend(tag_prefix)
        for ch in str(rec_id):
            body.extend(digit_toks[int(ch)])
        body.extend(tag_suffix)
        rec_id += 1
        body.extend(sent_toks[rng.randrange(len(sent_toks))])
    body = body[:body_budget]
    if needle and not inserted:
        mid = len(body) // 2
        body = body[:mid] + needle_toks + body[mid:body_budget - len(needle_toks)]
    return prefix + body + suffix


def make_tool_append(base: str, n_new_tokens: int, seed: int) -> list[int]:
    """Generate unique incremental tokens (simulating a large tool result appended on top of cached KV)."""
    chunk = tokenize(
        base,
        " Tool output line: verified register allocation, cache line utilization, warp occupancy, and DMA descriptor alignment for batch shard ",
        add_special=False,
    )
    rng = random.Random(seed)
    digits = [tokenize(base, str(d), add_special=False) for d in range(10)]
    out: list[int] = []
    idx = seed * 10000 + 1
    while len(out) < n_new_tokens:
        out.extend(chunk)
        for ch in str(idx):
            out.extend(digits[int(ch)])
        idx += 1
        if rng.random() < 0.3:
            out.extend(digits[rng.randrange(10)])
    return out[:n_new_tokens]


def launch_server(args, *, nsys_out: str | None = None) -> tuple[subprocess.Popen, Any]:
    env = os.environ.copy()
    env["RL_EXACT_K"] = str(args.rl_exact_k)
    env["SM121_BF16_PACK12"] = str(args.pack12)
    env["MTP_DRAFT_LM_HEAD_Q4"] = str(args.draft_q4)
    if args.env_extra:
        for kv in args.env_extra.split(","):
            if "=" in kv:
                k, v = kv.split("=", 1)
                env[k.strip()] = v.strip()

    cmd: list[str] = []
    if nsys_out:
        cmd += [
            "nsys", "profile",
            "-o", nsys_out,
            "--force-overwrite=true",
            "--trace=cuda",
            "--cuda-graph-trace=node",
            "--sample=none",
            "--stats=false",
        ]
    cmd += [
        args.server_bin,
        "-m", args.gguf,
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "-ngl", "999",
        "--flash-attn", "on",
        "-np", str(args.np),
        "-c", str(args.ctx),
        "-ctk", args.ctk,
        "-ctv", args.ctv,
        "-b", str(args.batch),
        "-ub", str(args.ubatch),
        "--slots",
    ]
    if args.kv_unified:
        cmd += ["--kv-unified"]
        if args.per_slot_ctx > 0:
            cmd += ["--kv-unified-per-slot", str(args.per_slot_ctx)]
    if args.mmproj:
        cmd += ["--mmproj", args.mmproj]
    if args.mtp_k > 0:
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(args.mtp_k), "--spec-draft-p-min", str(args.spec_p_min)]

    print(f"[bench] launching: {' '.join(cmd)}", flush=True)
    logf = open(args.log_file, "wb")
    p = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
    boot_s = wait_healthy(f"http://127.0.0.1:{args.port}")
    print(f"[bench] healthy in {boot_s:.1f}s (rl_exact_k={args.rl_exact_k}, mtp={args.mtp_k}, ub={args.ubatch}, np={args.np}, kv_unified={args.kv_unified})", flush=True)
    return p, logf


def run_rollout(base: str, prompt_ids: list[int], *, max_tokens: int, temperature: float, seed: int, id_slot: int, save_cache: bool, use_lora: bool) -> dict[str, Any]:
    return http_json(f"{base}/rl/rollout", {
        "prompt_ids": prompt_ids,
        "n": 1,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": 1.0 if temperature >= 1.0 else 0.95,
        "top_k": 0 if temperature >= 1.0 else 64,
        "min_p": 0.005 if temperature >= 1.0 else 0.0,
        "seed": int(seed),
        "save_cache": bool(save_cache),
        "id_slot": int(id_slot),
        "use_lora": bool(use_lora),
        "stream": False,
    })


def summarize_cmpl(c: dict[str, Any]) -> dict[str, float]:
    t = c.get("timings", {})
    n_p = t.get("prompt_n", 0)
    p_ms = t.get("prompt_ms", 0.0)
    n_g = t.get("predicted_n", len(c.get("comp_ids", [])))
    g_ms = t.get("predicted_ms", 0.0)
    nd = c.get("n_drafted", 0)
    na = c.get("n_accepted", 0)
    # Approximate steps: for mtp, steps = max(1, n_g - na)
    steps = max(1, n_g - na)
    return {
        "prompt_n": n_p,
        "prompt_tps": (n_p / (p_ms / 1000.0)) if p_ms > 0 else 0.0,
        "prompt_ms": p_ms,
        "gen_n": n_g,
        "gen_tps": (n_g / (g_ms / 1000.0)) if g_ms > 0 else 0.0,
        "gen_ms": g_ms,
        "ms_per_step": g_ms / steps if g_ms > 0 else 0.0,
        "tok_per_step": n_g / steps,
        "acc": (na / nd) if nd > 0 else 0.0,
        "kv_reused": c.get("kv_reused", 0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-bin", default=os.path.expanduser("~/sovereign-llama-cpp/build/bin/llama-server"))
    ap.add_argument("--gguf", default=os.path.expanduser("~/models/NemoChonk-Nano-95B-MXFP4-GGUF/NemoChonk-Nano-95B-MXFP4.gguf"))
    ap.add_argument("--mmproj", default="")
    ap.add_argument("--port", type=int, default=19830)
    ap.add_argument("--np", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=1048576)
    ap.add_argument("--per-slot-ctx", type=int, default=327680)
    ap.add_argument("--kv-unified", action="store_true", default=True)
    ap.add_argument("--no-kv-unified", dest="kv_unified", action="store_false")
    ap.add_argument("--ctk", default="f8_e4m3")
    ap.add_argument("--ctv", default="f8_e4m3")
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--ubatch", type=int, default=512)
    ap.add_argument("--mtp-k", type=int, default=2)
    ap.add_argument("--spec-p-min", type=float, default=0.0)
    ap.add_argument("--rl-exact-k", type=int, default=0)
    ap.add_argument("--pack12", type=int, default=1)
    ap.add_argument("--draft-q4", type=int, default=1)
    ap.add_argument("--lora", action="store_true", default=False)
    ap.add_argument("--mode", choices=["solo", "mixed4", "mixed8", "uniform8", "prefill", "nsys_solo200k", "nsys_prefill200k", "nsys_mixed4"], required=True)
    ap.add_argument("--lengths", default="65536,131072,204800")
    ap.add_argument("--gen-tokens", type=int, default=128)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--nsys-out", default="")
    ap.add_argument("--log-file", default="/tmp/m5_lc/server.log")
    ap.add_argument("--env-extra", default="")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.log_file), exist_ok=True)
    base = f"http://127.0.0.1:{args.port}"
    proc, logf = launch_server(args, nsys_out=(args.nsys_out or None))
    try:
        if args.lora:
            lr = http_json(f"{base}/rl/lora/init", {
                "r_att": 32, "r_ffn": 32, "r_exp": 4, "alpha": 32.0, "seed": 42, "scale": 1.0, "dtype": "f16",
            })
            assert lr.get("ok"), lr
            print(f"[bench] LoRA init ok ({lr['n_tensors']} tensors, {lr['vram_mib']:.1f} MiB)", flush=True)

        # Warmup 8 tokens on slot 0 to build pack12/draft_q4 caches cleanly
        warm_ids = tokenize(base, "[INST] Hello world. [/INST]", add_special=True)
        run_rollout(base, warm_ids, max_tokens=8, temperature=0.0, seed=1, id_slot=0, save_cache=False, use_lora=args.lora)

        if args.mode == "solo":
            lens = [int(x) for x in args.lengths.split(",") if x.strip()]
            max_L = max(lens)
            needle = "ORBIT-4927-SIGMA"
            # Build ONE continuous non-repeating haystack up to max_L with needle placed at ~25% of min(lens)
            # so 64K -> 128K -> 200K extends the cached KV prefix cleanly (measuring cold 64K + incremental 64K->128K->200K)
            base_body_full = make_nonrepeating_haystack(base, max_L, seed=100, needle=needle, needle_frac=min(0.15, 24000.0 / max_L))
            suffix = tokenize(
                base,
                "\nQuestion: What is the exact calibration code hidden in the archival records? Reply with just the code and a 2-sentence technical summary. [/INST]",
                add_special=False,
            )
            body_only = base_body_full[:-len(suffix)]
            for idx, L in enumerate(lens):
                pids = body_only[: max(64, L - len(suffix))] + suffix
                r = run_rollout(base, pids, max_tokens=args.gen_tokens, temperature=args.temp, seed=42 + idx, id_slot=0, save_cache=True, use_lora=args.lora)
                c = r["completions"][0]
                st = summarize_cmpl(c)
                hit = needle in c.get("text", "")
                print(
                    f"[SOLO B=1 ctx={len(pids):6d} reused={st['kv_reused']:6d}] prefill={st['prompt_tps']:7.1f} tok/s ({st['prompt_n']} tok / {st['prompt_ms']/1e3:5.2f}s) | "
                    f"decode={st['gen_tps']:5.2f} tok/s | ms/step={st['ms_per_step']:6.2f} | tok/step={st['tok_per_step']:.2f} (acc={st['acc']:.2f}) | needle={'PASS' if hit else 'MISS'}",
                    flush=True,
                )
                if L >= 190000:
                    # Regime C: incremental +2048 and +8192 tool-result prefill on top of cached 200K KV!
                    # Note: save_cache=True is required in llama-server for cache_prompt=true (reusing slot KV prefix!).
                    cur_prefix = body_only[: max(64, L - len(suffix))]
                    for add_n in (2048, 8192):
                        ext_ids = cur_prefix + make_tool_append(base, add_n, seed=500 + add_n) + suffix
                        r2 = run_rollout(base, ext_ids, max_tokens=args.gen_tokens, temperature=args.temp, seed=99 + add_n, id_slot=0, save_cache=True, use_lora=args.lora)
                        st2 = summarize_cmpl(r2["completions"][0])
                        print(
                            f"  [INCR +{add_n:4d} on {L:6d} (reused={st2['kv_reused']:6d})] prefill={st2['prompt_tps']:7.1f} tok/s ({st2['prompt_n']} tok / {st2['prompt_ms']/1e3:5.2f}s) | "
                            f"decode={st2['gen_tps']:5.2f} tok/s | ms/step={st2['ms_per_step']:6.2f} | tok/step={st2['tok_per_step']:.2f}",
                            flush=True,
                        )

        elif args.mode in ("mixed4", "mixed8", "uniform8", "nsys_mixed4"):
            if args.mode in ("mixed4", "nsys_mixed4"):
                lens = [8192, 32768, 98304, 204800]
            elif args.mode == "mixed8":
                lens = [8192, 16384, 32768, 49152, 65536, 98304, 131072, 196608]
            else:
                lens = [65536] * 8
            B = len(lens)
            # Phase 1: pre-populate each slot's KV cache with its unique haystack (1-token generate)
            slot_prompts: list[list[int]] = []
            t_pre = time.monotonic()
            for i, L in enumerate(lens):
                pids = make_nonrepeating_haystack(base, L, seed=200 + i)
                slot_prompts.append(pids)
                r0 = run_rollout(base, pids, max_tokens=1, temperature=0.0, seed=10 + i, id_slot=i, save_cache=True, use_lora=args.lora)
                st0 = summarize_cmpl(r0["completions"][0])
                print(f"  [preload slot={i} ctx={len(pids):6d}] prefill={st0['prompt_tps']:7.1f} tok/s ({st0['prompt_ms']/1e3:5.2f}s)", flush=True)
            print(f"[bench] preloaded {B} slots (total_kv={sum(len(p) for p in slot_prompts):,} toks) in {time.monotonic()-t_pre:.1f}s", flush=True)

            # Phase 2: concurrent decode wave on cached KV (+16 new prompt tokens each to start cleanly)
            wave_prompts = [p + make_tool_append(base, 16, seed=900 + i) for i, p in enumerate(slot_prompts)]
            gen_n = 48 if args.mode == "nsys_mixed4" else args.gen_tokens

            def _one(i: int):
                return run_rollout(base, wave_prompts[i], max_tokens=gen_n, temperature=args.temp, seed=300 + i, id_slot=i, save_cache=True, use_lora=args.lora)

            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=B) as ex:
                res_list = list(ex.map(_one, range(B)))
            wall_s = time.monotonic() - t0
            stats = [summarize_cmpl(r["completions"][0]) for r in res_list]
            tot_gen = sum(s["gen_n"] for s in stats)
            avg_slot = float(np.mean([s["gen_tps"] for s in stats]))
            avg_ms = float(np.mean([s["ms_per_step"] for s in stats]))
            avg_tps = float(np.mean([s["tok_per_step"] for s in stats]))
            print(
                f"[{args.mode.upper()} B={B} total_kv={sum(lens):,}] wall_agg={tot_gen/wall_s:6.2f} tok/s | "
                f"per_slot_mean={avg_slot:5.2f} tok/s | ms/step={avg_ms:6.2f} | tok/step={avg_tps:.2f} | wall={wall_s:.2f}s",
                flush=True,
            )
            for i, s in enumerate(stats):
                print(f"    slot {i} (ctx={lens[i]:6d}, reused={s['kv_reused']:6d}): decode={s['gen_tps']:5.2f} tok/s | ms/step={s['ms_per_step']:6.2f} | tok/step={s['tok_per_step']:.2f}", flush=True)

        elif args.mode in ("nsys_solo200k", "nsys_prefill200k"):
            L = 204800
            pids = make_nonrepeating_haystack(base, L, seed=777, needle="ORBIT-9912-DELTA")
            # Preload 200K KV cache
            r0 = run_rollout(base, pids, max_tokens=1, temperature=0.0, seed=1, id_slot=0, save_cache=True, use_lora=args.lora)
            st0 = summarize_cmpl(r0["completions"][0])
            print(f"[nsys preload ctx={len(pids)}] prefill={st0['prompt_tps']:.1f} tok/s ({st0['prompt_ms']/1e3:.2f}s)", flush=True)
            if args.mode == "nsys_solo200k":
                ext = pids + make_tool_append(base, 8, seed=888)
                r1 = run_rollout(base, ext, max_tokens=48, temperature=0.0, seed=2, id_slot=0, save_cache=True, use_lora=args.lora)
                st1 = summarize_cmpl(r1["completions"][0])
                print(f"[nsys solo200k decode] decode={st1['gen_tps']:.2f} tok/s | ms/step={st1['ms_per_step']:.2f} | tok/step={st1['tok_per_step']:.2f} | reused={st1['kv_reused']}", flush=True)
            else:
                ext = pids + make_tool_append(base, 4096, seed=889)
                r1 = run_rollout(base, ext, max_tokens=8, temperature=0.0, seed=2, id_slot=0, save_cache=True, use_lora=args.lora)
                st1 = summarize_cmpl(r1["completions"][0])
                print(f"[nsys prefill +4096 on 200K] prefill={st1['prompt_tps']:.1f} tok/s ({st1['prompt_ms']/1e3:.2f}s) | reused={st1['kv_reused']}", flush=True)

        elif args.mode == "prefill":
            L = 204800
            pids = make_nonrepeating_haystack(base, L, seed=333)
            r0 = run_rollout(base, pids, max_tokens=1, temperature=0.0, seed=1, id_slot=0, save_cache=True, use_lora=args.lora)
            st0 = summarize_cmpl(r0["completions"][0])
            print(f"[PREFILL cold 200K ub={args.ubatch}] prefill={st0['prompt_tps']:.1f} tok/s ({st0['prompt_ms']/1e3:.2f}s)", flush=True)
            for add_n in (2048, 8192, 24576):
                ext = pids + make_tool_append(base, add_n, seed=600 + add_n)
                r1 = run_rollout(base, ext, max_tokens=16, temperature=0.0, seed=2, id_slot=0, save_cache=True, use_lora=args.lora)
                st1 = summarize_cmpl(r1["completions"][0])
                print(f"[PREFILL +{add_n} on 200K ub={args.ubatch} reused={st1['kv_reused']}] prefill={st1['prompt_tps']:.1f} tok/s ({st1['prompt_ms']/1e3:.2f}s) | decode={st1['gen_tps']:.2f} tok/s ({st1['ms_per_step']:.2f} ms/step)", flush=True)

        # Print memory high-water check (both host MemAvailable and llama-server VmRSS/VmSwap)
        with open("/proc/meminfo") as f:
            mi = {line.split(":")[0]: int(line.split()[1]) for line in f if ":" in line and len(line.split()) >= 2}
        rss_gib = swap_mib = 0.0
        try:
            with open(f"/proc/{proc.pid}/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        rss_gib = int(line.split()[1]) / 1048576.0
                    elif line.startswith("VmSwap:"):
                        swap_mib = int(line.split()[1]) / 1024.0
        except Exception:
            pass
        print(f"[mem] server VmRSS={rss_gib:.2f} GiB | server VmSwap={swap_mib:.1f} MiB | host MemAvailable={mi.get('MemAvailable',0)/1048576:.1f} GiB", flush=True)
    finally:
        if args.nsys_out:
            # Signal llama-server child directly so nsys flushes .nsys-rep cleanly
            subprocess.run(["pkill", "-INT", "-P", str(proc.pid)], check=False)
            try:
                proc.wait(timeout=90)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=20)
        else:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
        logf.close()


if __name__ == "__main__":
    main()
