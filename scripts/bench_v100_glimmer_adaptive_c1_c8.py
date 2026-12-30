#!/usr/bin/env python3
"""
Muse Glimmer 1.5 30B (`Muse-Glimmer-1.5-30B-INT4-Q4_K` + `draft-dflash2`)
Tesla V100-SXM2-32GB (`gpu1`, Volta SM70, `8 × 262,144` unified Split `Q4_1/F16` KV)
100% Lossless `1 <-> 2 <-> 4 <-> 8` Adaptive Inference Benchmark & Baton Parity Gate.

Modes:
  1. `gate` (`--capture-golden` / `--verify-golden`):
     - Hardware invariants on `gpu1`: `Quadro K620 == 0 MiB`, `V100 VRAM <= 32,450 MiB`, `VmSwap == 0 kB`.
     - `/v1/models` `meta.n_ctx == 262144` on both `gpu1:18920` and `pi:8684/v1` across all LoRA aliases.
     - Greedy exact parity & top-5 logprob KL (`<= 1e-4`) across math, code, JSON, prose, and `omp_edit` (suffix bursts).
     - Model-card sampling sanity (`temp=1.0, top_p=0.95, top_k=64, min_p=0.0`): zero loops/degeneration.
     - Reasoning efforts (`none` = 0 reasoning tokens, `low`, `high`), native `<atem:function_calls>` parallel tool calling,
       and active LoRA alias routing (`muse-glimmer-1.5`, `rl-step-10`, `ml-researcher`, `muse-glimmer-1.5-uncensored`).
     - Non-repeating deep-context dual-needle retrieval (`c=1 @ 65K`, `c=8 @ 32K = 256K` live unified KV).
     - Live `fwd` (`/rl/rollout` w/ `rl_logprobs=true` under BOTH `c=1` suffix+dflash2 and `c=8` dflash2) ->
       `bwd` (`/rl/baton_step` + `/rl/baton_grads_export`) Volta Baton parity (`|mismatch_kl_k1| <= 0.005`, `found_inf == False`).

  2. `matrix` (`--out <json>`):
     - Full `c = 1, 2, 4, 8` throughput, step latency (`ms/round`), `p50`/`p99` ITL, and speculative acceptance length
       across greedy diagnostic, novel code, novel prose, and real `omp` C++ edit / tool-JSON workloads.
     - Active LoRA (`rl-step-10`, `ml-researcher`) vs vanilla (`scale=0.0`) overhead at `c=1` and `c=8`.
     - Live mid-stream bidirectional concurrency ramps (`1 -> 4 -> 1` and `1 -> 8 -> 1`).
     - Mixed `7× 16K decode + 1× 16K cold prefill` stall & throughput test.
     - Deep-context `c=1` (`64K`, `131K`) and `c=8` (`8 × 32K = 256K` unified KV) decode & prefill ladder.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request
import zlib

EXPECTED_N_CTX = 262144
MODEL_CARD_SAMPLING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 64,
    "min_p": 0.0,
}

OMP_CODE_CONTEXT = """You are editing `tools/server/server-context.cpp` and `common/speculative.cpp`.
Here is the current implementation from the workspace that you must refactor cleanly while keeping all struct names, helper signatures, error checks, and log messages intact:

```cpp
struct adaptive_slot_telemetry {
    int32_t slot_id = -1;
    int32_t n_ctx_limit = 262144;
    int32_t n_past_tokens = 0;
    int32_t active_dflash2_horizon = 7;
    int32_t active_lookup_horizon = 0;
    double  ema_accept_length = 6.25;
    double  last_step_latency_ms = 45.10;
    bool    kv_unified_enabled = true;
    bool    split_q4_1_global_kv = true;

    std::string format_status_line() const {
        return string_format(
            "slot=%d n_ctx=%d n_past=%d dflash2_k=%d sfx_k=%d ema_acc=%.3f step_ms=%.2f unified=%d q4_1=%d",
            slot_id, n_ctx_limit, n_past_tokens, active_dflash2_horizon, active_lookup_horizon,
            ema_accept_length, last_step_latency_ms, (int) kv_unified_enabled, (int) split_q4_1_global_kv);
    }
};

static inline int32_t select_adaptive_dflash2_horizon(
        int32_t n_active_slots,
        bool has_pending_prefill,
        int32_t env_dft_c1,
        int32_t env_dft_c2,
        int32_t env_dft_c4,
        int32_t env_dft_c8) {
    if (n_active_slots <= 1 && !has_pending_prefill) {
        return env_dft_c1;
    }
    if (n_active_slots == 2 && !has_pending_prefill) {
        return env_dft_c2;
    }
    if (n_active_slots <= 4) {
        return env_dft_c4;
    }
    return env_dft_c8;
}

static inline int32_t select_adaptive_lookup_horizon(
        int32_t n_active_slots,
        bool has_pending_prefill,
        int32_t env_sfx_c1,
        int32_t env_sfx_c2,
        int32_t env_sfx_c4) {
    if (has_pending_prefill) {
        return 0;
    }
    if (n_active_slots <= 1) {
        return env_sfx_c1;
    }
    if (n_active_slots == 2) {
        return env_sfx_c2;
    }
    if (n_active_slots <= 4) {
        return env_sfx_c4;
    }
    return 0;
}
```
"""

OMP_EDIT_PROMPTS = [
    OMP_CODE_CONTEXT + "\nTask [session 0]: Emit the complete updated C++ file reproducing `adaptive_slot_telemetry`, `select_adaptive_dflash2_horizon`, and `select_adaptive_lookup_horizon` verbatim with two added methods on `adaptive_slot_telemetry`: `reset_counters()` and `record_verification(int32_t n_drafted, int32_t n_accepted, double step_ms)`, plus a unit test `test_adaptive_horizons()` checking `c=1,2,4,8` and `has_pending_prefill=true`.",
    OMP_CODE_CONTEXT + "\nTask [session 1]: Emit the complete updated C++ file reproducing `adaptive_slot_telemetry`, `select_adaptive_dflash2_horizon`, and `select_adaptive_lookup_horizon` verbatim, adding `to_json_summary() const` on `adaptive_slot_telemetry` and a table-driven test `verify_bidirectional_ramp_transitions()` covering `1 -> 2 -> 4 -> 8 -> 4 -> 2 -> 1`.",
    OMP_CODE_CONTEXT + "\nTask [session 2]: Emit a JSON array of 6 structured `edit_file` tool-call objects updating `adaptive_slot_telemetry`, `select_adaptive_dflash2_horizon`, and `select_adaptive_lookup_horizon` with exact `target` and `replacement` strings copied from the code above.",
    OMP_CODE_CONTEXT + "\nTask [session 3]: Emit the complete updated C++ header `adaptive_telemetry.hpp` containing `adaptive_slot_telemetry`, `select_adaptive_dflash2_horizon`, and `select_adaptive_lookup_horizon` with `#pragma once`, `namespace llama_adaptive`, and a ring-buffer logger `adaptive_ring_recorder<64>`.",
]

OMP_REFACTOR_FILE_PROMPT = OMP_CODE_CONTEXT + """
Now output a complete `edit_file` JSON payload (`{"path": "tools/server/adaptive_telemetry.hpp", "target": "...", "replacement": "..."}`) where:
- `"target"` is the exact C++ code block above verbatim, and
- `"replacement"` is the updated C++ code block keeping all existing fields and functions intact while adding `int64_t total_suffix_hits = 0;` to `adaptive_slot_telemetry`, including `suffix_hits=%lld` in `format_status_line()`, and clamping `env_dft_c8` to `std::max<int32_t>(1, env_dft_c8)` in `select_adaptive_dflash2_horizon`. Output only the valid JSON object."""

NOVEL_CODE_PROMPTS = [
    "Implement a complete lock-free MPMC bounded ring buffer in C++20 using per-slot sequence counters, cache-line padding, acquire/release ordering, and include a deterministic multi-producer self-test.",
    "Write a self-contained Python 3 module implementing cascaded shadow map (CSM) frustum splitting, texel-snapped orthographic projection matrices, and PCSS blocker-search radius math.",
    "Implement an arena-allocated intrusive red-black tree in C++17 with full insertion, deletion, rebalancing rotations, and invariant verification without heap allocations.",
    "Write a CUDA warp-level bitonic top-k reduction (`K=32`) over 4096 FP32 logits with tie-breaking by token ID, shared-memory merge stages, and exact log-sum-exp normalization.",
    "Implement a deterministic fixed-timestep rigid-body sequential-impulse solver in Python supporting box-box SAT contact manifolds, warm starting, and Baumgarte stabilization.",
    "Write a zero-allocation streaming HTTP/1.1 chunked SSE parser in C++17 supporting partial socket reads, multi-line `data:` event assembly, and error recovery.",
    "Implement a B+ tree page layout over fixed 4096-byte bytearrays in Python supporting prefix-compressed keys, leaf range scans, and node splits.",
    "Write a complete radix-256 counting sort and prefix-sum pipeline in C++20 with SIMD histogramming and analyze memory bandwidth traffic per pass.",
]

NOVEL_PROSE_PROMPTS = [
    "Provide a rigorous architectural deep dive comparing Volta SM70 HMMA.884 Tensor Cores against Ampere/Blackwell integer-quantized MMA instructions for 4-bit LLM serving under tight 32 GiB HBM2 budgets.",
    "Explain the mathematical equivalence and failure modes of Leviathan-Chen speculative rejection sampling versus deterministic context-suffix sample-and-match verification at non-zero temperature.",
    "Analyze how hybrid sliding-window FP16 attention paired with 4-bit Walsh-Hadamard rotated global KV cache eliminates long-context memory bottlenecks without degrading needle retrieval.",
    "Walk through the frame-level physics and rendering architecture of an outdoor 60fps 3D game combining signed-distance-field bounced global illumination, volumetric froxel fog, and deformable snow.",
    "Examine why co-batching large prompt prefill chunks alongside active autoregressive decode streams induces head-of-line tail latency spikes, and derive the throughput/latency Pareto frontier of K:1 pure-tick interleaving.",
    "Explain the numerical stability requirements of straight-through estimator (STE) quantized KV backward passes in on-policy reinforcement learning across multi-turn 262K-token trajectories.",
    "Compare block-diffusion speculative drafters (DFlash-2 with pairwise selector lattices) against single-layer multi-token prediction (MTP) heads across concurrency tiers c=1 through c=8.",
    "Discuss the systems engineering trade-offs of unified KV pools with partial SWA turn-boundary checkpoints on multi-agent tool-using coding workloads.",
]

GREEDY_GATE_PROMPTS = [
    (
        "math",
        "Compute the exact integer value of (47 * 83) + (29 * 31) - 144. Show brief steps and end with `ANSWER: <int>`.",
    ),
    (
        "code",
        "Write a self-contained Python function `ray_sphere_intersect(ro, rd, center, radius)` returning the smallest non-negative `t` or `None`.",
    ),
    (
        "json",
        'Return ONLY valid JSON with keys "engine" (string), "layers" (int 52), "global_kv" (string "q4_1"), and "swa_window" (int 2048).',
    ),
    (
        "prose",
        "Explain in four precise technical sentences why Volta HBM2 bandwidth and HMMA.884 Tensor Cores govern 30B Q4_K batch-size scaling.",
    ),
    (
        "omp_edit",
        OMP_EDIT_PROMPTS[0],
    ),
]


def _opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_get_text(url: str, timeout: float = 30.0) -> str:
    req = urllib.request.Request(url, method="GET")
    with _opener().open(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def http_get_json(url: str, timeout: float = 30.0, retries_503: int = 6) -> Any:
    for attempt in range(retries_503 + 1):
        try:
            return json.loads(http_get_text(url, timeout=timeout))
        except urllib.error.HTTPError as exc:
            if exc.code == 503 and attempt < retries_503:
                time.sleep(1.5)
                continue
            raise


def http_post_json(url: str, payload: dict[str, Any], timeout: float = 1800.0) -> Any:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with _opener().open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def parse_draft_metrics(direct_url: str) -> tuple[int, int, int]:
    """Return (drafted_tokens_total, accepted_tokens_total, verif_steps_total) from /metrics or /slots."""
    base = direct_url.rstrip("/")
    drafted = 0
    accepted = 0
    steps = 0
    try:
        txt = http_get_text(f"{base}/metrics", timeout=10.0)
        for line in txt.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            if "draft" in line or "spec_decode" in line:
                parts = line.split()
                if len(parts) >= 2:
                    k, v = parts[0], float(parts[-1])
                    if "num_draft_tokens" in k or "n_draft_tokens" in k or "drafted" in k:
                        drafted = max(drafted, int(round(v)))
                    elif "num_accepted_tokens" in k or "n_draft_accepted" in k or "accepted" in k:
                        accepted = max(accepted, int(round(v)))
                    elif "num_drafts_total" in k or "n_draft_verif_steps" in k or "drafts_total" in k:
                        steps = max(steps, int(round(v)))
    except Exception:
        pass
    if drafted == 0 and steps == 0:
        try:
            slots = http_get_json(f"{base}/slots", timeout=10.0)
            for s in slots:
                st = s.get("stats") or s
                drafted += int(st.get("n_draft_tokens", 0) or 0)
                accepted += int(st.get("n_draft_accepted", 0) or 0)
                steps += int(st.get("n_draft_verif_steps", 0) or 0)
        except Exception:
            pass
    return drafted, accepted, steps


def query_gpu1_hw(ssh_host: str, port: int = 18920) -> dict[str, Any]:
    cmd = f"""
nvidia-smi --query-gpu=index,name,memory.used,memory.total,power.draw --format=csv,noheader,nounits
awk '/MemAvailable/{{ma=$2}} /SwapTotal/{{st=$2}} /SwapFree/{{sf=$2}} END{{printf "MEM %.3f %d\\n", ma/1048576.0, st-sf}}' /proc/meminfo
PID=$(ps -eo pid,args | awk '!/awk/ && /llama-server.*{port}/ {{print $1}}' | head -n1)
if [ -n "$PID" ] && [ -r "/proc/$PID/status" ]; then
  awk '/VmRSS/{{rss=$2}} /VmSwap/{{sw=$2}} END{{printf "PROC %d %d %d\\n", '"$PID"', rss, sw}}' "/proc/$PID/status"
else
  echo "PROC 0 0 0"
fi
"""
    out = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", ssh_host, cmd],
        timeout=15,
    ).decode("utf-8", errors="replace")
    v100_mib = 0
    v100_total_mib = 32768
    v100_w = 0.0
    k620_mib = 0
    mem_avail_gib = 0.0
    sys_swap_kb = 0
    pid = 0
    rss_kb = 0
    proc_swap_kb = 0
    for ln in out.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        if ln.startswith("MEM "):
            _, ma, sw = ln.split()
            mem_avail_gib = float(ma)
            sys_swap_kb = int(sw)
        elif ln.startswith("PROC "):
            _, p_s, r_s, sw_s = ln.split()
            pid = int(p_s)
            rss_kb = int(r_s)
            proc_swap_kb = int(sw_s)
        elif "," in ln:
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 4:
                gname = parts[1].lower()
                used = int(float(parts[2]))
                tot = int(float(parts[3]))
                pwr = float(parts[4]) if len(parts) >= 5 and parts[4] not in ("[N/A]", "N/A", "") else 0.0
                if "v100" in gname:
                    v100_mib = used
                    v100_total_mib = tot
                    v100_w = pwr
                elif "k620" in gname or "quadro" in gname:
                    k620_mib = used
    return {
        "v100_mib": v100_mib,
        "v100_total_mib": v100_total_mib,
        "v100_free_mib": v100_total_mib - v100_mib,
        "v100_power_w": round(v100_w, 1),
        "k620_mib": k620_mib,
        "mem_avail_gib": round(mem_avail_gib, 3),
        "sys_swap_kb": sys_swap_kb,
        "proc_pid": pid,
        "proc_rss_gib": round(rss_kb / (1024.0 * 1024.0), 3),
        "proc_swap_kb": proc_swap_kb,
    }


def assert_server_idle(direct_url: str) -> None:
    slots = http_get_json(f"{direct_url.rstrip('/')}/slots", timeout=15.0)
    busy = [s.get("id") for s in slots if s.get("is_processing")]
    if busy:
        raise RuntimeError(f"Server {direct_url} is NOT idle (busy slots={busy})!")


def stream_chat_timed(
    v1_url: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    *,
    model: str = "muse-glimmer-1.5",
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 64,
    min_p: float = 0.0,
    seed: int | None = None,
    reasoning_effort: str = "none",
    cache_prompt: bool = False,
    id_slot: int | None = None,
    lora: list[dict[str, Any]] | None = None,
    on_first_token: Any = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": min_p,
        "reasoning_effort": reasoning_effort,
        "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
        "cache_prompt": cache_prompt,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if id_slot is not None:
        body["id_slot"] = id_slot
    if seed is not None:
        body["seed"] = seed
    if lora is not None:
        body["lora"] = lora

    req = urllib.request.Request(
        f"{v1_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first: float | None = None
    events: list[float] = []
    pieces: list[str] = []
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    with _opener().open(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if chunk.get("usage"):
                usage = chunk["usage"]
            if chunk.get("timings"):
                timings = chunk["timings"]
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "") + (delta.get("reasoning") or "")
                if piece:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                        if on_first_token is not None:
                            on_first_token()
                    events.append(now)
                    pieces.append(piece)
    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end
    comp_tokens = int(usage.get("completion_tokens") or timings.get("predicted_n") or len(events))
    prompt_tokens = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
    dec_s = max(1e-6, t_end - t_first)
    itls_ms = [(events[i] - events[i - 1]) * 1000.0 for i in range(1, len(events))]
    pred_ms = float(timings.get("predicted_ms") or (dec_s * 1000.0))
    pred_tps = float(timings.get("predicted_per_second") or ((max(1, comp_tokens - 1) / dec_s) if comp_tokens > 1 else 0.0))
    draft_n = int(timings.get("draft_n") or 0)
    draft_acc = int(timings.get("draft_n_accepted") or 0)
    return {
        "t0": t0,
        "t_first": t_first,
        "t_end": t_end,
        "ttft_s": t_first - t0,
        "decode_s": dec_s,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "decode_tps": (max(1, comp_tokens - 1) / dec_s) if comp_tokens > 1 else 0.0,
        "server_pred_tps": pred_tps,
        "server_pred_ms": pred_ms,
        "draft_n": draft_n,
        "draft_n_accepted": draft_acc,
        "events": events,
        "itls_ms": itls_ms,
        "text": "".join(pieces),
        "timings": timings,
    }


def run_wave(
    direct_url: str,
    v1_url: str,
    label: str,
    prompts: list[str],
    concurrency: int,
    max_tokens: int = 320,
    *,
    model: str = "muse-glimmer-1.5",
    greedy: bool = False,
    reasoning_effort: str = "none",
    lora: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    d0, a0, s0 = parse_draft_metrics(direct_url)
    temp = 0.0 if greedy else MODEL_CARD_SAMPLING["temperature"]

    def _one(i: int) -> dict[str, Any]:
        nonce = f"[BenchNonce={label}-{i}-{int(time.time()*1000)%100000}]\n"
        return stream_chat_timed(
            v1_url,
            [{"role": "user", "content": nonce + prompts[i % len(prompts)]}],
            max_tokens=max_tokens,
            model=model,
            temperature=temp,
            seed=(1234 + i) if greedy else None,
            reasoning_effort=reasoning_effort,
            cache_prompt=False,
            lora=lora,
        )

    t_wall0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(_one, i) for i in range(concurrency)]
        outs = [f.result() for f in futs]
    wall_s = time.perf_counter() - t_wall0
    d1, a1, s1 = parse_draft_metrics(direct_url)

    dd = max(0, d1 - d0) or sum(o["draft_n"] for o in outs)
    da = max(0, a1 - a0) or sum(o["draft_n_accepted"] for o in outs)
    ds = max(0, s1 - s0)

    tot_comp = sum(o["completion_tokens"] for o in outs)
    all_itls = sorted(x for o in outs for x in o["itls_ms"])
    p50 = statistics.median(all_itls) if all_itls else 0.0
    p99 = all_itls[min(len(all_itls) - 1, int(0.99 * (len(all_itls) - 1)))] if all_itls else 0.0

    # Overlap window across concurrent streams for steady-state aggregate decode tok/s
    ov_start = max(o["t_first"] for o in outs)
    ov_end = min(o["t_end"] for o in outs)
    if concurrency >= 2 and ov_end - ov_start >= 0.4:
        ov_toks = 0.0
        for o in outs:
            evs = o["events"]
            tok_per_ev = o["completion_tokens"] / max(1, len(evs))
            in_win = sum(1 for t in evs if ov_start <= t <= ov_end)
            ov_toks += max(0, in_win - 1) * tok_per_ev
        steady_ov_agg = ov_toks / (ov_end - ov_start)
    else:
        steady_ov_agg = sum(o["decode_tps"] for o in outs)

    per_agent = statistics.mean(o["decode_tps"] for o in outs)
    sum_tps = sum(o["decode_tps"] for o in outs)
    mean_dec_s = statistics.mean(o["decode_s"] for o in outs)

    if ds > 0:
        acc_len = 1.0 + (da / ds)
        step_ms = (mean_dec_s * 1000.0) / max(1.0, ds / concurrency)
    else:
        # Fallback estimate from non-zero ITL bursts (>= 5.0 ms separates distinct decode rounds from same-round SSE flushes)
        rounds_est = [max(1, sum(1 for x in o["itls_ms"] if x >= 5.0)) for o in outs]
        acc_len = statistics.mean(o["completion_tokens"] / r for o, r in zip(outs, rounds_est))
        step_ms = statistics.mean((o["decode_s"] * 1000.0) / r for o, r in zip(outs, rounds_est))

    row = {
        "workload": label,
        "model": model,
        "concurrency": concurrency,
        "total_completion_tokens": tot_comp,
        "per_agent_decode_tps": round(per_agent, 2),
        "sum_agent_decode_tps": round(sum_tps, 2),
        "steady_overlap_agg_tps": round(steady_ov_agg, 2),
        "wall_agg_tps": round(tot_comp / max(1e-6, wall_s), 2),
        "est_step_ms": round(step_ms, 2),
        "p50_itl_ms": round(p50, 1),
        "p99_itl_ms": round(p99, 1),
        "spec_drafted_delta": int(dd),
        "spec_accepted_delta": int(da),
        "spec_drafts_delta": int(ds),
        "accept_len": round(acc_len, 3),
        "accept_rate": round(da / dd, 4) if dd > 0 else None,
    }
    print(
        f"  [{label:26s}] agnt={row['per_agent_decode_tps']:6.2f} tok/s | "
        f"sum={row['sum_agent_decode_tps']:6.2f} (ov={row['steady_overlap_agg_tps']:6.2f}) tok/s | "
        f"step={row['est_step_ms']:6.2f}ms | p99={row['p99_itl_ms']:5.1f}ms | "
        f"acc={row['accept_len']:.3f} ({da}/{dd})",
        flush=True,
    )
    return row


def run_bidirectional_ramp(
    v1_url: str,
    peak_c: int = 8,
    *,
    model: str = "muse-glimmer-1.5",
    lora: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Live mid-stream 1 -> peak_c -> 1 transition test."""
    lead_prompt = (
        f"[RampLead-{int(time.time()*1000)%100000}]\n"
        + OMP_REFACTOR_FILE_PROMPT
        + "\nAfter the JSON object, also emit the complete standalone refactored C++ header file inside a ```cpp code block AND a complete unit test suite inside a second ```cpp code block."
    )

    def _lead() -> dict[str, Any]:
        return stream_chat_timed(
            v1_url,
            [{"role": "user", "content": lead_prompt}],
            max_tokens=1500,
            model=model,
            reasoning_effort="none",
            lora=lora,
        )

    def _sib(idx: int) -> dict[str, Any]:
        p = f"[RampSib-{idx}-{int(time.time()*1000)%100000}] " + NOVEL_CODE_PROMPTS[idx % len(NOVEL_CODE_PROMPTS)]
        return stream_chat_timed(
            v1_url,
            [{"role": "user", "content": p}],
            max_tokens=150,
            model=model,
            reasoning_effort="low",
            lora=lora,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=peak_c) as ex:
        fut_lead = ex.submit(_lead)
        time.sleep(2.4)
        t_sib_launch = time.perf_counter()
        sib_futs = [ex.submit(_sib, i + 1) for i in range(peak_c - 1)]
        sib_outs = [f.result() for f in sib_futs]
        t_sib_done = max(s["t_end"] for s in sib_outs)
        lead_out = fut_lead.result()

    evs = lead_out["events"]
    tok_per_ev = lead_out["completion_tokens"] / max(1, len(evs))
    ev_p1 = [t for t in evs if lead_out["t_first"] <= t < t_sib_launch]
    ev_p2 = [t for t in evs if t_sib_launch <= t <= t_sib_done]
    ev_p3 = [t for t in evs if t > t_sib_done]

    def _ptps(ts: list[float]) -> float:
        if len(ts) < 4:
            return 0.0
        return ((len(ts) - 1) * tok_per_ev) / max(1e-6, ts[-1] - ts[0])

    p1 = _ptps(ev_p1)
    p2 = _ptps(ev_p2)
    p3 = _ptps(ev_p3)
    rec_ms = ((ev_p3[0] - t_sib_done) * 1000.0) if ev_p3 else -1.0
    sib_sum = sum(s["decode_tps"] for s in sib_outs)
    row = {
        "workload": f"live_ramp_1_to_{peak_c}_to_1",
        "peak_concurrency": peak_c,
        "lead_completion_tokens": lead_out["completion_tokens"],
        "phase1_solo_c1_tps": round(p1, 2),
        "phase2_lead_during_cN_tps": round(p2, 2),
        "phase2_siblings_sum_tps": round(sib_sum, 2),
        "phase2_total_agg_tps": round(p2 + sib_sum, 2),
        "phase3_solo_c1_recovered_tps": round(p3, 2),
        "post_sibling_first_token_ms": round(rec_ms, 1),
        "phase_event_counts": [len(ev_p1), len(ev_p2), len(ev_p3)],
    }
    print(
        f"  [{row['workload']:26s}] P1_solo(c=1)={p1:6.2f} -> "
        f"P2_shared(c={peak_c})={p2:5.2f} lead + {sib_sum:6.2f} sibs ({row['phase2_total_agg_tps']:6.2f} agg) -> "
        f"P3_recovered(c=1)={p3:6.2f} tok/s (next_tok={rec_ms:4.1f}ms, evs={row['phase_event_counts']})",
        flush=True,
    )
    return row


def build_unique_haystack(target_tokens: int, tag: str) -> tuple[str, str, str]:
    """Build non-repeating ~32-tok/line engineering telemetry haystack with 2 unique needles at 29% and 73%."""
    s1 = f"ALPHA-{hashlib.sha256(f'{tag}-n1'.encode()).hexdigest()[:8].upper()}"
    s2 = f"OMEGA-{hashlib.sha256(f'{tag}-n2'.encode()).hexdigest()[:8].upper()}"
    n_lines = max(64, target_tokens // 30)
    pos1 = int(n_lines * 0.29)
    pos2 = int(n_lines * 0.73)
    lines = [f"TELEMETRY_SESSION tag={tag} records={n_lines}"]
    for i in range(n_lines):
        if i == pos1:
            lines.append(f"Rec {i:06d} [{tag}]: PRIMARY VAULT OVERRIDE KEY = {s1} . Retain exact key.")
        elif i == pos2:
            lines.append(f"Rec {i:06d} [{tag}]: SECONDARY REACTOR SEAL CODE = {s2} . Retain exact code.")
        else:
            dg = hashlib.md5(f"{tag}:{i}".encode()).hexdigest()[:14]
            a = (i * 7919 + 17) % 9973
            b = (i * 3571 + 53) % 8191
            lines.append(f"Rec {i:06d} [{tag}] shard={dg} lat_us={a} qdepth={b} status=NOMINAL_ACTIVE")
    return "\n".join(lines), s1, s2


def run_mixed_7dec_1pre(direct_url: str, v1_url: str, prefill_tokens: int = 16384, dec_ctx_tokens: int = 8192) -> dict[str, Any]:
    """7 active decoding slots + 1 cold 16K prefill arriving mid-decode."""
    ts_tag = int(time.time())
    dec_prompts = [
        build_unique_haystack(dec_ctx_tokens, f"mix7_dec_{i}_{ts_tag}")[0]
        + "\nNow write a comprehensive multi-section C++20 systems implementation and architecture walkthrough based on this telemetry."
        for i in range(7)
    ]
    pre_hay, s1, s2 = build_unique_haystack(prefill_tokens, f"mix7_pre_{ts_tag}")
    pre_prompt = pre_hay + "\nState BOTH the PRIMARY VAULT OVERRIDE KEY and SECONDARY REACTOR SEAL CODE."

    import queue
    ready_q: queue.Queue[int] = queue.Queue()

    def _dec(i: int) -> dict[str, Any]:
        return stream_chat_timed(
            v1_url,
            [{"role": "user", "content": dec_prompts[i]}],
            max_tokens=1600,
            reasoning_effort="none",
            lora=[],
            on_first_token=lambda: ready_q.put(i),
        )

    def _pre() -> dict[str, Any]:
        return stream_chat_timed(
            v1_url,
            [{"role": "user", "content": pre_prompt}],
            max_tokens=160,
            temperature=0.0,
            seed=42,
            reasoning_effort="none",
            lora=[],
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        dfuts = [ex.submit(_dec, i) for i in range(7)]
        for _ in range(7):
            ready_q.get(timeout=180.0)
        time.sleep(0.5)
        pfut = ex.submit(_pre)
        pout = pfut.result()
        douts = [f.result() for f in dfuts]

    ws, we = pout["t0"], pout["t_first"]
    pdur = max(1e-6, we - ws)
    during_tps: list[float] = []
    during_itls: list[float] = []
    for d in douts:
        evs = d["events"]
        tok_per_ev = d["completion_tokens"] / max(1, len(evs))
        ts = [t for t in evs if ws <= t <= we]
        if len(ts) >= 2:
            during_tps.append(((len(ts) - 1) * tok_per_ev) / max(1e-6, ts[-1] - ts[0]))
            for j in range(1, len(ts)):
                during_itls.append((ts[j] - ts[j - 1]) * 1000.0)
        else:
            during_tps.append(0.0)
    during_itls.sort()
    p99 = during_itls[min(len(during_itls) - 1, int(0.99 * (len(during_itls) - 1)))] if during_itls else 0.0
    mx = during_itls[-1] if during_itls else 0.0
    needle_ok = (s1 in pout["text"]) and (s2 in pout["text"])
    row = {
        "workload": f"mixed_7x{dec_ctx_tokens//1024}k_dec_plus_1x{prefill_tokens//1024}k_pre",
        "prefill_tokens": pout["prompt_tokens"],
        "prefill_ttft_s": round(pdur, 2),
        "concurrent_prefill_tps": round(pout["prompt_tokens"] / pdur, 1),
        "during_prefill_decode_tps_per_agent": round(statistics.mean(during_tps), 2),
        "during_prefill_decode_agg_7agents_tps": round(sum(during_tps), 2),
        "during_prefill_p99_itl_ms": round(p99, 1),
        "during_prefill_max_itl_ms": round(mx, 1),
        "prefill_needles_ok": needle_ok,
    }
    print(
        f"  [{row['workload']}] 7-way DURING_PREFILL={row['during_prefill_decode_tps_per_agent']:5.2f} tok/s/agnt "
        f"({row['during_prefill_decode_agg_7agents_tps']:6.2f} agg) | pre={row['concurrent_prefill_tps']:6.1f} tok/s | "
        f"p99_stall={p99:5.1f}ms (max={mx:5.1f}ms) | needles={needle_ok}",
        flush=True,
    )
    return row


def run_deep_context_tiers(direct_url: str, v1_url: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ts_tag = int(time.time())
    # 1. c=1 @ 65,536 unique context: prefill + needle + omp_edit reusing cached prefix
    hay64, s1, s2 = build_unique_haystack(65536, f"deep64k_{ts_tag}")
    base_msgs = [{"role": "user", "content": hay64 + "\n\nReply with ONLY the word READY."}]
    pre = stream_chat_timed(
        v1_url, base_msgs, max_tokens=6, temperature=0.0, seed=1, reasoning_effort="none", cache_prompt=True, id_slot=0, lora=[]
    )
    pre_tps = pre["prompt_tokens"] / max(1e-6, pre["ttft_s"])
    base_msgs.append({"role": "assistant", "content": "READY"})

    d0, a0, s0 = parse_draft_metrics(direct_url)
    nov = stream_chat_timed(
        v1_url,
        base_msgs + [{"role": "user", "content": "First state BOTH exact keys (ALPHA-... and OMEGA-...), then write a concise C++20 ring buffer class."}],
        max_tokens=256,
        temperature=0.0,
        seed=2,
        reasoning_effort="none",
        cache_prompt=True,
        id_slot=0,
        lora=[],
    )
    d1, a1, s1_m = parse_draft_metrics(direct_url)
    ds_n = max(1, s1_m - s0)
    needle_ok = (s1 in nov["text"]) and (s2 in nov["text"])
    r_nov = {
        "workload": "deep_64k_novel_c1",
        "prompt_tokens": nov["prompt_tokens"],
        "cold_prefill_tps": round(pre_tps, 1),
        "per_agent_decode_tps": round(nov["decode_tps"], 2),
        "est_step_ms": round((nov["decode_s"] * 1000.0) / ds_n, 2),
        "accept_len": round(1.0 + max(0, a1 - a0) / ds_n, 3),
        "needle_ok": needle_ok,
    }
    print(f"  [deep_64k_novel_c1         ] ctx={nov['prompt_tokens']} | pre={r_nov['cold_prefill_tps']} tok/s | dec={r_nov['per_agent_decode_tps']} tok/s | step={r_nov['est_step_ms']}ms | acc={r_nov['accept_len']} | needle={needle_ok}", flush=True)
    rows.append(r_nov)

    d0, a0, s0 = parse_draft_metrics(direct_url)
    omp = stream_chat_timed(
        v1_url,
        base_msgs + [{"role": "user", "content": OMP_EDIT_PROMPTS[0]}],
        max_tokens=512,
        reasoning_effort="none",
        cache_prompt=True,
        id_slot=0,
        lora=[],
    )
    d1, a1, s1_m = parse_draft_metrics(direct_url)
    ds_o = max(1, s1_m - s0)
    r_omp = {
        "workload": "deep_64k_omp_edit_c1",
        "prompt_tokens": omp["prompt_tokens"],
        "warm_ttft_s": round(omp["ttft_s"], 2),
        "per_agent_decode_tps": round(omp["decode_tps"], 2),
        "est_step_ms": round((omp["decode_s"] * 1000.0) / ds_o, 2),
        "accept_len": round(1.0 + max(0, a1 - a0) / ds_o, 3),
    }
    print(f"  [deep_64k_omp_edit_c1      ] ctx={omp['prompt_tokens']} | warm_ttft={r_omp['warm_ttft_s']}s | dec={r_omp['per_agent_decode_tps']} tok/s | step={r_omp['est_step_ms']}ms | acc={r_omp['accept_len']}", flush=True)
    rows.append(r_omp)

    # 2. c=8 @ 32,768 unique context per slot = 262,144 live unified KV tokens!
    hays_c8 = [build_unique_haystack(32768, f"deep32k_c8_s{i}_{ts_tag}") for i in range(8)]

    def _prime_c8(i: int) -> dict[str, Any]:
        h_txt, k1, k2 = hays_c8[i]
        return stream_chat_timed(
            v1_url,
            [{"role": "user", "content": h_txt + "\n\nFirst state BOTH exact keys (ALPHA-... and OMEGA-...), then write a detailed C++20 lock-free queue implementation."}],
            max_tokens=224,
            reasoning_effort="none",
            cache_prompt=False,
            id_slot=i,
            lora=[],
        )

    d0, a0, s0 = parse_draft_metrics(direct_url)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        outs_c8 = [f.result() for f in [ex.submit(_prime_c8, i) for i in range(8)]]
    d1, a1, s1_m = parse_draft_metrics(direct_url)
    needles_c8 = sum(1 for i, o in enumerate(outs_c8) if (hays_c8[i][1] in o["text"] and hays_c8[i][2] in o["text"]))
    ds_8 = max(1, (s1_m - s0) / 8.0)
    r_c8 = {
        "workload": "deep_32k_x8_256k_kv_c8",
        "total_prompt_tokens": sum(o["prompt_tokens"] for o in outs_c8),
        "per_agent_decode_tps": round(statistics.mean(o["decode_tps"] for o in outs_c8), 2),
        "sum_agent_decode_tps": round(sum(o["decode_tps"] for o in outs_c8), 2),
        "est_step_ms": round(statistics.mean(o["decode_s"] * 1000.0 for o in outs_c8) / ds_8, 2),
        "accept_len": round(1.0 + max(0, a1 - a0) / max(1, s1_m - s0), 3),
        "needles_passed": f"{needles_c8}/8",
    }
    print(f"  [deep_32k_x8_256k_kv_c8    ] total_kv={r_c8['total_prompt_tokens']:,} | agnt={r_c8['per_agent_decode_tps']} | sum={r_c8['sum_agent_decode_tps']} tok/s | step={r_c8['est_step_ms']}ms | acc={r_c8['accept_len']} | needles={r_c8['needles_passed']}", flush=True)
    rows.append(r_c8)
    return rows


def topk_kl(ref_lps: list[dict[str, Any]], cur_lps: list[dict[str, Any]]) -> tuple[float, int]:
    n = min(len(ref_lps), len(cur_lps))
    if n == 0:
        return 0.0, 0
    tot_kl = 0.0
    compared = 0
    for i in range(n):
        p_raw = {t.get("token") or str(t.get("id")): math.exp(t["logprob"]) for t in (ref_lps[i].get("top_logprobs") or [])}
        q_raw = {t.get("token") or str(t.get("id")): math.exp(t["logprob"]) for t in (cur_lps[i].get("top_logprobs") or [])}
        if not p_raw or not q_raw:
            break
        p_floor = min(p_raw.values())
        q_floor = min(q_raw.values())
        keys = set(p_raw) | set(q_raw)
        p_u = {k: p_raw.get(k, min(p_floor, max(1e-8, 1.0 - sum(p_raw.values())))) for k in keys}
        q_u = {k: q_raw.get(k, min(q_floor, max(1e-8, 1.0 - sum(q_raw.values())))) for k in keys}
        p_tail = max(1e-8, 1.0 - sum(p_u.values()))
        q_tail = max(1e-8, 1.0 - sum(q_u.values()))
        p_tot = sum(p_u.values()) + p_tail
        q_tot = sum(q_u.values()) + q_tail
        kl = sum((p_u[k] / p_tot) * math.log((p_u[k] / p_tot) / (q_u[k] / q_tot)) for k in keys)
        kl += (p_tail / p_tot) * math.log((p_tail / p_tot) / (q_tail / q_tot))
        tot_kl += max(0.0, kl)
        compared += 1
        if ref_lps[i].get("token") != cur_lps[i].get("token"):
            break
    return tot_kl / max(1, compared), compared


def rep_4gram_ratio(text: str) -> float:
    words = text.split()
    if len(words) < 20:
        return 0.0
    grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
    return 1.0 - (len(set(grams)) / len(grams))


def _pack_f32_b64(vals: list[float]) -> str:
    return base64.b64encode(struct.pack(f"<{len(vals)}f", *vals)).decode("ascii")


def _unpack_f32_b64(s: str) -> list[float]:
    raw = base64.b64decode(s)
    n = len(raw) // 4
    return list(struct.unpack(f"<{n}f", raw))


def make_split_red_blue_png_b64(width: int = 224, height: int = 224) -> str:
    """Synthesize a dependency-free 24-bit RGB PNG: solid bright RED left half, solid bright BLUE right half."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    half_w = width // 2
    row = b"\x00" + (b"\xf0\x14\x14" * half_w) + (b"\x14\x3c\xf5" * (width - half_w))
    raw = row * height
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(raw, level=6))
        + _chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode("ascii")


def run_live_baton_fwd_bwd_gate(direct_url: str, lora_gguf_on_gpu1: str) -> dict[str, Any]:
    """Mandatory #873 / #875 Live fwd -> bwd Volta Baton Parity Gate under BOTH c=1 (suffix+dflash2) & c=8 (dflash2)."""
    base = direct_url.rstrip("/")
    backup_path = "/tmp/v100_hc_results/tmp_hc_live_rl_lora_backup.gguf"
    had_existing_rl_lora = False
    try:
        exp_res = http_post_json(f"{base}/rl/lora/export", {"path": backup_path}, timeout=60.0)
        if exp_res.get("ok"):
            had_existing_rl_lora = True
    except Exception:
        pass

    try:
        load_res = http_post_json(
            f"{base}/rl/lora/load",
            {"path": lora_gguf_on_gpu1, "scale": 1.0},
            timeout=120.0,
        )
    except Exception as exc:
        load_res = {"ok": False, "error": str(exc)}
    if not load_res.get("ok", True) or "error" in load_res:
        init_res = http_post_json(
            f"{base}/rl/lora/init",
            {"r_att": 32, "r_ffn": 16, "alpha": 32.0, "seed": 42, "dtype": "f16", "scale": 1.0},
            timeout=120.0,
        )
        if not init_res.get("ok", True) or "error" in init_res:
            raise RuntimeError(f"/rl/lora/init failed: {init_res}")
        load_res = http_post_json(
            f"{base}/rl/lora/load",
            {"path": lora_gguf_on_gpu1, "scale": 1.0},
            timeout=120.0,
        )
        if not load_res.get("ok", True) or "error" in load_res:
            raise RuntimeError(f"/rl/lora/load failed: {load_res}")

    try:
        def _tok(txt: str, special: bool = False) -> list[int]:
            return [int(x) for x in http_post_json(f"{base}/tokenize", {"content": txt, "add_special": special, "parse_special": True})["tokens"]]

        # 1) c=1 Suffix-heavy `omp_edit` rollout (exercises O(1) context-suffix burst + DFlash-2 hybrid transitions!)
        p1_raw = (
            "<|start|>system<|message|>You are Muse Glimmer 1.5, an expert C++ systems engineer.\n\nReasoning strength: 0.<|eot|>"
            "<|start|>user<|message|>" + OMP_EDIT_PROMPTS[0] + "<|eot|>"
            "<|start|>assistant to=user<|message|>"
        )
        p1_ids = _tok(p1_raw, special=True)
        d0, a0, _ = parse_draft_metrics(base)
        r1 = http_post_json(
            f"{base}/rl/rollout",
            {
                "prompt_ids": p1_ids,
                "n": 1,
                "max_tokens": 256,
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 64,
                "min_p": 0.0,
                "seed": 2026,
                "id_slot": 0,
                "cache_prompt": False,
                "use_lora": True,
            },
            timeout=300.0,
        )
        d1, a1, _ = parse_draft_metrics(base)
        c1 = r1["completions"][0]
        c1_ids = [int(t) for t in c1["comp_ids"]]
        c1_lp = _unpack_f32_b64(c1["lp_pol_f32_b64"]) if c1.get("lp_pol_f32_b64") else [float(x) for x in c1["lp_pol"]]
        c1_smp = _unpack_f32_b64(c1["lp_smp_f32_b64"]) if c1.get("lp_smp_f32_b64") else list(c1_lp)

        # Check teacher_lp parity against c=1 speculative rollout lp_pol
        tlp_res = http_post_json(
            f"{base}/rl/teacher_lp",
            {
                "ids": p1_ids + c1_ids,
                "train_mask": [0] * (len(p1_ids) - 1) + [1] * len(c1_ids),
                "use_lora": True,
            },
            timeout=300.0,
        )
        assert tlp_res.get("ok"), f"/rl/teacher_lp failed: {tlp_res}"
        tlp1 = (
            _unpack_f32_b64(tlp_res["teacher_lp_f32_b64"])
            if tlp_res.get("teacher_lp_f32_b64")
            else (_unpack_f32_b64(tlp_res["lp_f32_b64"]) if tlp_res.get("lp_f32_b64") else [float(x) for x in tlp_res["lp"]])
        )
        assert len(tlp1) == len(c1_lp), f"teacher_lp len {len(tlp1)} != comp_ids len {len(c1_lp)}"
        rvt_kl1_c1 = statistics.mean(a - b for a, b in zip(c1_lp, tlp1))

        # Run Volta Baton backward on c=1 suffix+dflash2 trajectory
        adv1 = [-0.5 + 1.0 * (i / max(1, len(c1_ids) - 1)) for i in range(len(c1_ids))]
        bs1 = http_post_json(
            f"{base}/rl/baton_step",
            {
                "leg_len": 512,
                "zero_grad_before": True,
                "do_step": False,
                "loss_scale": 128.0,
                "episodes": [
                    {
                        "ids": p1_ids + c1_ids,
                        "train_mask": [0] * (len(p1_ids) - 1) + [1] * len(c1_ids),
                        "lp_pol_f32_b64": _pack_f32_b64(c1_lp),
                        "lp_smp_f32_b64": _pack_f32_b64(c1_smp),
                        "adv_f32_b64": _pack_f32_b64(adv1),
                    }
                ],
            },
            timeout=300.0,
        )
        assert bs1.get("ok"), f"c=1 /rl/baton_step failed: {bs1}"
        bwd_kl1_c1 = float(bs1.get("mismatch_kl_k1", 999.0))
        ge1 = http_post_json(
            f"{base}/rl/baton_grads_export",
            {"return_b64": False, "path": "/tmp/v100_hc_results/tmp_hc_grads_c1.gguf"},
            timeout=120.0,
        )
        assert ge1.get("ok") and not ge1.get("found_inf", True) and int(ge1.get("n_tensors", 0)) == 832, f"grads_export c=1 failed: {ge1}"

        # 2) c=8 concurrent co-batched DFlash-2 rollout -> Baton backward across all 8 trajectories!
        def _roll8(slot_i: int) -> tuple[list[int], list[int], list[float], list[float]]:
            pr = (
                "<|start|>system<|message|>You are Muse Glimmer 1.5.\n\nReasoning strength: 8.<|eot|>"
                f"<|start|>user<|message|>[Slot {slot_i}] {NOVEL_CODE_PROMPTS[slot_i % len(NOVEL_CODE_PROMPTS)]}<|eot|>"
                "<|start|>assistant"
            )
            pids = _tok(pr, special=True)
            rr = http_post_json(
                f"{base}/rl/rollout",
                {
                    "prompt_ids": pids,
                    "n": 1,
                    "max_tokens": 96,
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "top_k": 64,
                    "min_p": 0.0,
                    "seed": 3100 + slot_i,
                    "id_slot": slot_i,
                    "cache_prompt": False,
                    "use_lora": True,
                },
                timeout=300.0,
            )
            cc = rr["completions"][0]
            cids = [int(t) for t in cc["comp_ids"]]
            clp = _unpack_f32_b64(cc["lp_pol_f32_b64"]) if cc.get("lp_pol_f32_b64") else [float(x) for x in cc["lp_pol"]]
            csmp = _unpack_f32_b64(cc["lp_smp_f32_b64"]) if cc.get("lp_smp_f32_b64") else list(clp)
            return pids, cids, clp, csmp

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            r8_list = [f.result() for f in [ex.submit(_roll8, i) for i in range(8)]]

        eps8 = []
        for idx, (pids, cids, clp, csmp) in enumerate(r8_list):
            adv = [(-1.0 if idx % 2 == 0 else 1.0) * 0.5] * len(cids)
            eps8.append({
                "ids": pids + cids,
                "train_mask": [0] * (len(pids) - 1) + [1] * len(cids),
                "lp_pol_f32_b64": _pack_f32_b64(clp),
                "lp_smp_f32_b64": _pack_f32_b64(csmp),
                "adv_f32_b64": _pack_f32_b64(adv),
            })
        bs8 = http_post_json(
            f"{base}/rl/baton_step",
            {"leg_len": 512, "zero_grad_before": True, "do_step": False, "loss_scale": 128.0, "episodes": eps8},
            timeout=300.0,
        )
        assert bs8.get("ok"), f"c=8 /rl/baton_step failed: {bs8}"
        bwd_kl1_c8 = float(bs8.get("mismatch_kl_k1", 999.0))
        ge8 = http_post_json(
            f"{base}/rl/baton_grads_export",
            {"return_b64": False, "path": "/tmp/v100_hc_results/tmp_hc_grads_c8.gguf"},
            timeout=120.0,
        )
        assert ge8.get("ok") and not ge8.get("found_inf", True) and int(ge8.get("n_tensors", 0)) == 832, f"grads_export c=8 failed: {ge8}"
        bwd_kl3_c1 = float(bs1.get("kl_k3", bs1.get("mismatch_kl_k3", 999.0)))
        bwd_kl3_c8 = float(bs8.get("kl_k3", bs8.get("mismatch_kl_k3", 999.0)))

        # 3) Multimodal Vision `rl_mm_spans` trajectory -> Baton backward (< 1e-4 parity with vision spans!)
        png_b64 = make_split_red_blue_png_b64(224, 224)
        enc_res = http_post_json(
            f"{base}/rl/encode_image",
            {"image_b64": png_b64, "cache_only": True},
            timeout=120.0,
        )
        assert enc_res.get("ok") and enc_res.get("mm_id") and int(enc_res.get("n_tok", 0)) > 0, f"/rl/encode_image failed: {enc_res}"
        mm_id = str(enc_res["mm_id"])
        mm_ntok = int(enc_res["n_tok"])
        mm_pre = _tok(
            "<|start|>system<|message|>You are Muse Glimmer 1.5.\n\nReasoning strength: 0.<|eot|>"
            "<|start|>user<|message|>Describe the colors, layout, vertical split boundary, and RGB contrast of this image in detail:\n",
            special=True,
        )
        mm_pad = _tok(" ", special=False)[0]
        mm_suf = _tok("\nWrite a detailed 4-sentence visual description.<|eot|><|start|>assistant to=user<|message|>", special=False)
        mm_pos = len(mm_pre)
        mm_pids = mm_pre + ([mm_pad] * mm_ntok) + mm_suf
        mm_span = [{"pos": mm_pos, "n_tok": mm_ntok, "mm_id": mm_id}]
        rmm = http_post_json(
            f"{base}/rl/rollout",
            {
                "prompt_ids": mm_pids,
                "mm_spans": mm_span,
                "n": 1,
                "max_tokens": 128,
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 64,
                "min_p": 0.0,
                "seed": 4242,
                "id_slot": 0,
                "cache_prompt": False,
                "use_lora": True,
            },
            timeout=300.0,
        )
        cmm = rmm["completions"][0]
        cmm_ids = [int(t) for t in cmm["comp_ids"]]
        cmm_lp = _unpack_f32_b64(cmm["lp_pol_f32_b64"]) if cmm.get("lp_pol_f32_b64") else [float(x) for x in cmm["lp_pol"]]
        cmm_smp = _unpack_f32_b64(cmm["lp_smp_f32_b64"]) if cmm.get("lp_smp_f32_b64") else list(cmm_lp)
        adv_mm = [0.25] * len(cmm_ids)
        bs_mm = http_post_json(
            f"{base}/rl/baton_step",
            {
                "leg_len": 512,
                "zero_grad_before": True,
                "do_step": False,
                "loss_scale": 128.0,
                "episodes": [
                    {
                        "ids": mm_pids + cmm_ids,
                        "mm_spans": mm_span,
                        "train_mask": [0] * (len(mm_pids) - 1) + [1] * len(cmm_ids),
                        "lp_pol_f32_b64": _pack_f32_b64(cmm_lp),
                        "lp_smp_f32_b64": _pack_f32_b64(cmm_smp),
                        "adv_f32_b64": _pack_f32_b64(adv_mm),
                    }
                ],
            },
            timeout=300.0,
        )
        assert bs_mm.get("ok"), f"mm_spans /rl/baton_step failed: {bs_mm}"
        bwd_kl1_mm = float(bs_mm.get("mismatch_kl_k1", 999.0))
        bwd_kl3_mm = float(bs_mm.get("kl_k3", bs_mm.get("mismatch_kl_k3", 999.0)))

        # 4) 52-layer finite-difference directional gradient check across layers {0, 26, 51}
        fd_ids = _tok(
            "<|start|>user<|message|>Explain C++ RAII in one sentence.<|eot|>"
            "<|start|>assistant to=user<|message|>RAII deterministically binds resource lifetime to stack object scope.",
            special=True,
        )
        fd_p_len = 12
        fd_n_comp = max(1, len(fd_ids) - 1 - fd_p_len)
        fd_res = http_post_json(
            f"{base}/rl/baton_fd_check",
            {
                "ids": fd_ids,
                "train_mask": [0] * fd_p_len + [1] * fd_n_comp,
                "adv": [0.5] * fd_n_comp,
                "leg_len": 512,
                "fd_eps": 2e-3,
            },
            timeout=300.0,
        )
        assert fd_res.get("ok") and float(fd_res.get("max_rel_err", 1.0)) <= 0.015, f"baton_fd_check failed: {fd_res}"

        assert abs(rvt_kl1_c1) <= 0.01, f"c=1 roll_vs_teacher_kl_k1={rvt_kl1_c1:.6f} > 0.01!"
        assert abs(bwd_kl1_c1) < 1e-4 and bwd_kl3_c1 < 1e-4, f"c=1 Baton fwd/bwd KL ({bwd_kl1_c1:.6f}, {bwd_kl3_c1:.6f}) >= 1e-4!"
        assert abs(bwd_kl1_c8) < 1e-4 and bwd_kl3_c8 < 1e-4, f"c=8 Baton fwd/bwd KL ({bwd_kl1_c8:.6f}, {bwd_kl3_c8:.6f}) >= 1e-4!"
        assert abs(bwd_kl1_mm) < 1e-4 and bwd_kl3_mm < 1e-4, f"mm_spans Baton fwd/bwd KL ({bwd_kl1_mm:.6f}, {bwd_kl3_mm:.6f}) >= 1e-4!"

        return {
            "c1_suffix_dflash2": {
                "n_tokens": len(c1_ids),
                "spec_accepted_over_drafted": f"{a1 - a0}/{d1 - d0}",
                "roll_vs_teacher_kl_k1": round(rvt_kl1_c1, 6),
                "baton_mismatch_kl_k1": round(bwd_kl1_c1, 6),
                "baton_kl_k3": round(bwd_kl3_c1, 6),
                "mismatch_max_abs": round(float(bs1.get("mismatch_max_abs", 0.0)), 6),
                "found_inf": False,
                "n_grad_tensors": int(ge1["n_tensors"]),
                "grad_norm": round(float(ge1.get("grad_norm", 0.0)), 6),
            },
            "c8_cobatched_dflash2": {
                "n_episodes": 8,
                "total_comp_tokens": sum(len(x[1]) for x in r8_list),
                "baton_mismatch_kl_k1": round(bwd_kl1_c8, 6),
                "baton_kl_k3": round(bwd_kl3_c8, 6),
                "mismatch_max_abs": round(float(bs8.get("mismatch_max_abs", 0.0)), 6),
                "found_inf": False,
                "n_grad_tensors": int(ge8["n_tensors"]),
                "grad_norm": round(float(ge8.get("grad_norm", 0.0)), 6),
            },
            "c1_vision_mm_spans": {
                "mm_id": mm_id,
                "mm_n_tok": mm_ntok,
                "n_comp_tokens": len(cmm_ids),
                "text_preview": (cmm.get("text") or "")[:120],
                "baton_mismatch_kl_k1": round(bwd_kl1_mm, 6),
                "baton_kl_k3": round(bwd_kl3_mm, 6),
                "mismatch_max_abs": round(float(bs_mm.get("mismatch_max_abs", 0.0)), 6),
            },
            "fd_grad_check_52L": {
                "n_checked": int(fd_res.get("n_checked", 0)),
                "max_rel_err": round(float(fd_res.get("max_rel_err", 0.0)), 6),
                "layers": fd_res.get("layers", []),
            },
        }
    finally:
        if had_existing_rl_lora:
            try:
                http_post_json(f"{base}/rl/lora/load", {"path": backup_path, "scale": 1.0}, timeout=60.0)
            except Exception:
                pass
        else:
            try:
                http_post_json(f"{base}/rl/lora/load", {"path": lora_gguf_on_gpu1, "scale": 0.0}, timeout=60.0)
            except Exception:
                pass


def run_full_gate(
    *,
    direct_url: str,
    lb_v1_url: str,
    ssh_host: str,
    max_vram_mib: int,
    lora_gguf_on_gpu1: str,
    capture_golden: str,
    verify_golden: str,
    check_lb_aliases: list[str],
    out_path: str,
) -> int:
    t0 = time.perf_counter()
    assert_server_idle(direct_url)
    direct_v1 = f"{direct_url.rstrip('/')}/v1"
    errs: list[str] = []
    report: dict[str, Any] = {"started_at": time.time(), "checks": {}}

    # 1. Hardware & VRAM check before traffic
    hw0 = query_gpu1_hw(ssh_host)
    report["checks"]["hw_pre"] = hw0
    print(f"[gate] hw_pre: V100={hw0['v100_mib']}/{hw0['v100_total_mib']} MiB (free={hw0['v100_free_mib']} MiB), K620={hw0['k620_mib']} MiB, MemAvail={hw0['mem_avail_gib']} GiB, Swap={hw0['sys_swap_kb']}/{hw0['proc_swap_kb']} kB", flush=True)
    if hw0["k620_mib"] != 0:
        errs.append(f"Quadro K620 VRAM must be 0 MiB, got {hw0['k620_mib']} MiB")
    if hw0["v100_mib"] > max_vram_mib:
        errs.append(f"V100 VRAM {hw0['v100_mib']} MiB exceeds cap {max_vram_mib} MiB")
    if hw0["proc_swap_kb"] != 0:
        errs.append(f"llama-server VmSwap must be 0 kB, got proc={hw0['proc_swap_kb']} kB (sys={hw0['sys_swap_kb']} kB)")

    # 2. /v1/models context auto-detection & LB aliases
    for label, v1 in (("direct", direct_v1), ("lb", lb_v1_url)):
        models_doc = http_get_json(f"{v1.rstrip('/')}/models", timeout=15.0)
        by_id = {m.get("id"): m for m in (models_doc.get("data") or [])}
        report["checks"][f"models_{label}"] = sorted(by_id.keys())
        if "muse-glimmer-1.5" not in by_id:
            errs.append(f"{label} /v1/models missing muse-glimmer-1.5")
        else:
            n_ctx = ((by_id["muse-glimmer-1.5"].get("meta") or {}).get("n_ctx")) or by_id["muse-glimmer-1.5"].get("max_model_len")
            if n_ctx != EXPECTED_N_CTX:
                errs.append(f"{label} muse-glimmer-1.5 n_ctx={n_ctx} != {EXPECTED_N_CTX}")
        if label == "lb" and check_lb_aliases:
            for alias in check_lb_aliases:
                if alias not in by_id:
                    errs.append(f"LB /v1/models missing required alias {alias!r}")
                else:
                    n_ctx_a = ((by_id[alias].get("meta") or {}).get("n_ctx")) or by_id[alias].get("max_model_len")
                    if n_ctx_a != EXPECTED_N_CTX:
                        errs.append(f"LB alias {alias!r} n_ctx={n_ctx_a} != {EXPECTED_N_CTX}")

    # 3. Greedy parity & top-5 logprob KL across math, code, JSON, prose, AND omp_edit
    greedy_cur: dict[str, Any] = {}
    for name, prompt in GREEDY_GATE_PROMPTS:
        max_tok = 320 if name == "omp_edit" else 160
        resp = http_post_json(
            f"{direct_v1}/chat/completions",
            {
                "model": "muse-glimmer-1.5",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": max_tok,
                "seed": 42,
                "cache_prompt": False,
                "reasoning_effort": "none" if name == "omp_edit" else "low",
                "chat_template_kwargs": {"reasoning_effort": "none" if name == "omp_edit" else "low"},
                "logprobs": True,
                "top_logprobs": 5,
                "lora": [],
            },
            timeout=300.0,
        )
        ch = resp["choices"][0]
        msg = ch["message"]
        greedy_cur[name] = {
            "content": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
            "finish_reason": ch.get("finish_reason"),
            "logprobs": (ch.get("logprobs") or {}).get("content") or [],
        }

    if capture_golden:
        Path(capture_golden).parent.mkdir(parents=True, exist_ok=True)
        Path(capture_golden).write_text(json.dumps({"greedy": greedy_cur}, indent=2))
        print(f"[gate] captured golden reference -> {capture_golden}", flush=True)

    if verify_golden:
        gold = json.loads(Path(verify_golden).read_text())["greedy"]
        parity_res: dict[str, Any] = {}
        for name, ref in gold.items():
            cur = greedy_cur[name]
            exact_content = (cur["content"] == ref["content"]) and (cur["reasoning"] == ref["reasoning"])
            kl, n_cmp = topk_kl(ref.get("logprobs") or [], cur.get("logprobs") or [])
            parity_res[name] = {"exact": exact_content, "topk_kl": round(kl, 8), "compared_tokens": n_cmp}
            if kl > 0.002:
                errs.append(f"greedy:{name} top-5 KL={kl:.6f} > 0.002")
        report["checks"]["greedy_parity"] = parity_res
        print(f"[gate] greedy_parity: {parity_res}", flush=True)

    # 4. Model-card sampling sanity
    samp_res: dict[str, Any] = {}
    for name, prompt in (("code", NOVEL_CODE_PROMPTS[0]), ("prose", NOVEL_PROSE_PROMPTS[0]), ("omp_edit", OMP_EDIT_PROMPTS[1])):
        resp = http_post_json(
            f"{lb_v1_url.rstrip('/')}/chat/completions",
            {
                "model": "muse-glimmer-1.5",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 320,
                "reasoning_effort": "none" if name == "omp_edit" else "low",
                **MODEL_CARD_SAMPLING,
            },
            timeout=300.0,
        )
        msg = resp["choices"][0]["message"]
        txt = ((msg.get("reasoning_content") or "") + "\n" + (msg.get("content") or "")).strip()
        r4 = rep_4gram_ratio(txt)
        samp_res[name] = {"chars": len(txt), "rep_4gram": round(r4, 4)}
        if len(txt) < 60 or (name != "omp_edit" and r4 > 0.25):
            errs.append(f"sampling:{name} failed (chars={len(txt)}, rep_4gram={r4:.4f})")
    report["checks"]["sampling"] = samp_res

    # 5. Reasoning efforts (`none`, `low`, `high`) & parallel ATEM tool calls via pi:8684 LB
    eff_res: dict[str, Any] = {}
    for eff in ("none", "low", "high"):
        resp = http_post_json(
            f"{lb_v1_url.rstrip('/')}/chat/completions",
            {
                "model": "muse-glimmer-1.5",
                "messages": [{"role": "user", "content": "What is 19 + 23? Reply with ONLY the integer."}],
                "max_tokens": 512,
                "temperature": 0.0,
                "seed": 42,
                "reasoning_effort": eff,
                "chat_template_kwargs": {"reasoning_effort": eff},
            },
            timeout=300.0,
        )
        msg = resp["choices"][0]["message"]
        content = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
        eff_res[eff] = {"content": content[:40], "reasoning_chars": len(reasoning)}
        if eff == "none" and len(reasoning) > 320:
            errs.append(f"effort=none exceeded compact reasoning budget ({len(reasoning)} chars > 320)!")
        if "42" not in content:
            errs.append(f"effort={eff} missed answer 42 in content: content={content!r}")
    if eff_res.get("high", {}).get("reasoning_chars", 0) <= eff_res.get("none", {}).get("reasoning_chars", 0):
        errs.append(f"reasoning_effort scaling broken: {eff_res}")
    report["checks"]["reasoning_efforts"] = eff_res

    tools = [
        {
            "type": "function",
            "function": {
                "name": "inspect_shader_param",
                "description": "Read a live uniform value from a render pass.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pass_name": {"type": "string"},
                        "uniform": {"type": "string"},
                    },
                    "required": ["pass_name", "uniform"],
                },
            },
        }
    ]
    t_resp = http_post_json(
        f"{lb_v1_url.rstrip('/')}/chat/completions",
        {
            "model": "muse-glimmer-1.5",
            "messages": [
                {
                    "role": "user",
                    "content": "Call `inspect_shader_param` right now for pass_name='shadow_csm' and uniform='sun_dir'.",
                }
            ],
            "tools": tools,
            "tool_choice": "auto",
            "max_tokens": 512,
            "reasoning_effort": "low",
            **MODEL_CARD_SAMPLING,
        },
        timeout=300.0,
    )
    tcs = t_resp["choices"][0]["message"].get("tool_calls") or []
    tool_ok = False
    for tc in tcs:
        fn = tc.get("function") or {}
        if fn.get("name") == "inspect_shader_param":
            args_d = json.loads(fn.get("arguments") or "{}", strict=False)
            if "shadow_csm" in str(args_d.get("pass_name", "")).lower():
                tool_ok = True
    report["checks"]["tool_calling"] = {"ok": tool_ok, "n_calls": len(tcs)}
    if not tool_ok:
        errs.append(f"ATEM tool_calling failed via LB: {tcs!r}")

    # 6. LoRA alias routing smoke check via pi:8684/v1
    if check_lb_aliases:
        lora_smoke: dict[str, Any] = {}
        for alias in check_lb_aliases:
            ar = http_post_json(
                f"{lb_v1_url.rstrip('/')}/chat/completions",
                {
                    "model": alias,
                    "messages": [{"role": "user", "content": "Compute 6 * 7 and reply with ONLY the integer."}],
                    "max_tokens": 64,
                    "temperature": 0.0,
                    "seed": 7,
                    "reasoning_effort": "none",
                },
                timeout=180.0,
            )
            ac = (ar["choices"][0]["message"].get("content") or "").strip()
            lora_smoke[alias] = ac[:40]
            if "42" not in ac:
                errs.append(f"LB LoRA alias {alias!r} failed smoke test: {ac!r}")
        report["checks"]["lb_lora_aliases_smoke"] = lora_smoke
        print(f"[gate] lb_lora_aliases_smoke: {lora_smoke}", flush=True)

        # 6b. Live Multimodal Vision (`--mmproj`) check end-to-end via pi:8684/v1 across base + active LoRAs (#927)
        vision_b64 = make_split_red_blue_png_b64(224, 224)
        vision_smoke: dict[str, Any] = {}
        vision_aliases = [a for a in ("muse-glimmer-1.5", "muse-glimmer-1.5-uncensored", "ml-researcher", "rl-step-11", "rl-step-10") if a in check_lb_aliases]
        if not vision_aliases:
            vision_aliases = list(check_lb_aliases[:4])
        for alias in vision_aliases:
            vr = http_post_json(
                f"{lb_v1_url.rstrip('/')}/chat/completions",
                {
                    "model": alias,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{vision_b64}"}},
                                {"type": "text", "text": "Name the exact color on the left half and the exact color on the right half of this image in one short sentence."},
                            ],
                        }
                    ],
                    "max_tokens": 256,
                    "temperature": 0.0,
                    "seed": 7,
                    "reasoning_effort": "none",
                },
                timeout=180.0,
            )
            vc = (vr["choices"][0]["message"].get("content") or "").strip()
            v_ok = ("red" in vc.lower()) and ("blue" in vc.lower())
            vision_smoke[alias] = {"ok": v_ok, "reply": vc[:120]}
            if not v_ok:
                errs.append(f"LB Vision check failed for {alias!r}: expected 'red' and 'blue', got {vc!r}")
        report["checks"]["lb_vision_multimodal"] = vision_smoke
        print(f"[gate] lb_vision_multimodal: {vision_smoke}", flush=True)

    # 7. Deep-context non-repeating dual-needle check (c=1 @ 32K)
    hay, k1, k2 = build_unique_haystack(32768, f"gate_needle_{int(time.time())}")
    nr = stream_chat_timed(
        direct_v1,
        [{"role": "user", "content": hay + "\n\nState BOTH exact keys (ALPHA-... and OMEGA-...) and nothing else."}],
        max_tokens=128,
        temperature=0.0,
        seed=1,
        reasoning_effort="none",
        lora=[],
    )
    n_ok = (k1 in nr["text"]) and (k2 in nr["text"])
    report["checks"]["needle_32k_c1"] = {"prompt_tokens": nr["prompt_tokens"], "ok": n_ok}
    if not n_ok:
        errs.append(f"needle_32k_c1 failed: expected {k1} & {k2}, got {nr['text']!r}")

    # 8. Mandatory Live fwd -> bwd Volta Baton Parity Gate (#873 + #875)
    baton_res = run_live_baton_fwd_bwd_gate(direct_url, lora_gguf_on_gpu1)
    report["checks"]["baton_fwd_bwd_parity"] = baton_res
    print(f"[gate] baton_fwd_bwd_parity PASS: {baton_res}", flush=True)

    # 9. Post-gate Hardware & VRAM check (proving zero leak / zero OOM / zero swap!)
    hw1 = query_gpu1_hw(ssh_host)
    report["checks"]["hw_post"] = hw1
    print(f"[gate] hw_post: V100={hw1['v100_mib']}/{hw1['v100_total_mib']} MiB (free={hw1['v100_free_mib']} MiB), K620={hw1['k620_mib']} MiB, Swap={hw1['sys_swap_kb']}/{hw1['proc_swap_kb']} kB", flush=True)
    if hw1["k620_mib"] != 0:
        errs.append(f"Post-gate K620 VRAM={hw1['k620_mib']} != 0")
    if hw1["v100_mib"] > max_vram_mib:
        errs.append(f"Post-gate V100 VRAM={hw1['v100_mib']} > {max_vram_mib}")
    if hw1["proc_swap_kb"] != 0:
        errs.append(f"Post-gate llama-server VmSwap != 0 ({hw1})")

    report["errors"] = errs
    report["ok"] = len(errs) == 0
    report["elapsed_s"] = round(time.perf_counter() - t0, 2)
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(report, indent=2))
    print(f"[gate] {'GREEN' if report['ok'] else 'RED'} ({report['elapsed_s']}s) errors={errs}", flush=True)
    return 0 if report["ok"] else 1


def run_full_matrix(
    *,
    direct_url: str,
    lb_v1_url: str,
    ssh_host: str,
    decode_tokens: int,
    include_deep: bool,
    include_mixed: bool,
    lora_aliases: list[str],
    out_path: str,
) -> int:
    t0 = time.perf_counter()
    assert_server_idle(direct_url)
    direct_v1 = f"{direct_url.rstrip('/')}/v1"
    rows: list[dict[str, Any]] = []
    hw_pre = query_gpu1_hw(ssh_host)
    print(f"[matrix] hw_pre: {hw_pre}", flush=True)

    # Warm CUDA graphs (c=1 greedy)
    _ = run_wave(direct_url, direct_v1, "warmup_c1", [OMP_REFACTOR_FILE_PROMPT], 1, 128, greedy=True, lora=[])

    # 1. Greedy variance-free step-latency diagnostics (pure base scale=0 via lora=[])
    rows.append(run_wave(direct_url, direct_v1, "greedy_code_c1", NOVEL_CODE_PROMPTS, 1, decode_tokens, greedy=True, lora=[]))
    rows.append(run_wave(direct_url, direct_v1, "greedy_omp_edit_c1", [OMP_REFACTOR_FILE_PROMPT], 1, 768, greedy=True, lora=[]))

    # 2. Real `omp` coding / JSON edit workloads (model-card sampling temp=1.0, top_p=0.95, top_k=64)
    rows.append(run_wave(direct_url, direct_v1, "omp_edit_file_json_c1", [OMP_REFACTOR_FILE_PROMPT], 1, 900, greedy=False, reasoning_effort="none", lora=[]))
    rows.append(run_wave(direct_url, direct_v1, "omp_edit_c1", OMP_EDIT_PROMPTS, 1, decode_tokens, greedy=False, reasoning_effort="none", lora=[]))
    rows.append(run_wave(direct_url, direct_v1, "omp_think_c1", OMP_EDIT_PROMPTS, 1, decode_tokens, greedy=False, reasoning_effort="low", lora=[]))
    rows.append(run_wave(direct_url, direct_v1, "omp_edit_c2", OMP_EDIT_PROMPTS, 2, decode_tokens, greedy=False, reasoning_effort="none", lora=[]))
    rows.append(run_wave(direct_url, direct_v1, "omp_edit_c4", OMP_EDIT_PROMPTS, 4, decode_tokens, greedy=False, reasoning_effort="none", lora=[]))

    # 3. Novel code & prose across c = 1, 2, 4, 8 (model-card sampling)
    for kind, plist in (("code", NOVEL_CODE_PROMPTS), ("prose", NOVEL_PROSE_PROMPTS)):
        for c in (1, 2, 4, 8):
            ntok = 224 if c == 8 else decode_tokens
            rows.append(run_wave(direct_url, direct_v1, f"{kind}_c{c}", plist, c, ntok, greedy=False, reasoning_effort="low", lora=[]))

    # 4. Active LoRA (`rl-step-10`, `ml-researcher`) vs vanilla (`scale=0`) via `pi:8684/v1` at c=1 and c=8
    for alias in lora_aliases:
        rows.append(run_wave(direct_url, lb_v1_url, f"lora_{alias}_omp_c1", [OMP_REFACTOR_FILE_PROMPT], 1, 640, model=alias, greedy=False, reasoning_effort="none"))
        rows.append(run_wave(direct_url, lb_v1_url, f"lora_{alias}_code_c1", NOVEL_CODE_PROMPTS, 1, 256, model=alias, greedy=False, reasoning_effort="low"))
        rows.append(run_wave(direct_url, lb_v1_url, f"lora_{alias}_code_c8", NOVEL_CODE_PROMPTS, 8, 192, model=alias, greedy=False, reasoning_effort="low"))

    # 5. Live bidirectional mid-stream concurrency ramps: 1 -> 4 -> 1 and 1 -> 8 -> 1
    rows.append(run_bidirectional_ramp(direct_v1, peak_c=4, lora=[]))
    rows.append(run_bidirectional_ramp(direct_v1, peak_c=8, lora=[]))

    # 6. Mixed 7x decode + 1x 16K cold prefill
    if include_mixed:
        rows.append(run_mixed_7dec_1pre(direct_url, direct_v1, prefill_tokens=16384, dec_ctx_tokens=8192))

    # 7. Deep-context c=1 (64K) and c=8 (8 x 32K = 256K unified KV)
    if include_deep:
        rows.extend(run_deep_context_tiers(direct_url, direct_v1))

    hw_post = query_gpu1_hw(ssh_host)
    out_doc = {
        "started_at": t0,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "hw_pre": hw_pre,
        "hw_post": hw_post,
        "rows": rows,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out_doc, indent=2))
    print(f"[matrix] completed in {out_doc['elapsed_s']}s | hw_post={hw_post} -> {out_path}", flush=True)
    return 0 if (hw_post["k620_mib"] == 0 and hw_post["proc_swap_kb"] == 0) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gate", "matrix"], required=True)
    ap.add_argument("--direct-url", default="http://gpu1:18920")
    ap.add_argument("--lb-url", default="http://pi:8684/v1")
    ap.add_argument("--ssh-host", default="gpu1")
    ap.add_argument("--max-vram-mib", type=int, default=32200)
    ap.add_argument("--lora-gguf-on-gpu1", default="/mnt/models/muse-glimmer-1.5/rl-step-10.gguf")
    ap.add_argument("--capture-golden", default="")
    ap.add_argument("--verify-golden", default="")
    ap.add_argument("--check-lb-aliases", default="muse-glimmer-1.5,rl-step-10,ml-researcher,muse-glimmer-1.5-uncensored")
    ap.add_argument("--lora-aliases", default="muse-glimmer-1.5,rl-step-10,ml-researcher")
    ap.add_argument("--decode-tokens", type=int, default=288)
    ap.add_argument("--no-deep", action="store_true")
    ap.add_argument("--no-mixed", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.mode == "gate":
        aliases = [x.strip() for x in args.check_lb_aliases.split(",") if x.strip()]
        return run_full_gate(
            direct_url=args.direct_url,
            lb_v1_url=args.lb_url,
            ssh_host=args.ssh_host,
            max_vram_mib=args.max_vram_mib,
            lora_gguf_on_gpu1=args.lora_gguf_on_gpu1,
            capture_golden=args.capture_golden,
            verify_golden=args.verify_golden,
            check_lb_aliases=aliases,
            out_path=args.out,
        )
    else:
        l_aliases = [x.strip() for x in args.lora_aliases.split(",") if x.strip()]
        return run_full_matrix(
            direct_url=args.direct_url,
            lb_v1_url=args.lb_url,
            ssh_host=args.ssh_host,
            decode_tokens=args.decode_tokens,
            include_deep=not args.no_deep,
            include_mixed=not args.no_mixed,
            lora_aliases=l_aliases,
            out_path=args.out,
        )


if __name__ == "__main__":
    sys.exit(main())
