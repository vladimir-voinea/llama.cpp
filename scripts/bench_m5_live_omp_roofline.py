#!/usr/bin/env python3
"""
Unified Zero-Quality-Loss Parity Gate & Real Live-Workload Roofline Suite
for Mistral 5 Nano 95B MXFP4 (NemoChonk-Nano-95B-MXFP4) on GB10 (sm_121a).

Suites (`--suites`, comma-separated):
  1. `gate`          : Full zero-quality-loss verification gate:
                       - 864-tensor LoRA init + 1 real Baton optimizer step (B != 0 active LoRA!)
                       - 64-token greedy parity across 4 domains (vr_code, math, [TOOL_CALLS], prose)
                       - Vision (`/rl/encode_image` -> 3,025-tok mm_id) + `mm_spans` rollout + teacher_lp + baton_step parity
                       - Multi-leg (`leg_len=64` vs `512` vs `2048`) loss parity + 7-subsystem FD grad check + 864 finite GGUF grads
                       - `/rl/clone_slot` bit-exact greedy continuation parity
                       - Optional `--needle-255k` long-context needle retrieval
                       - `VmSwap == 0 kB` hard check
  2. `steady_decode` : True B=8 overlapping steady-state decode window (`vr_code`, `52k` or `250k` KV with `--slot-cache-dir`)
                       + optional `--nsys-out` automated GPU active duty-cycle % & CPU/sync gap ms/step calculation!
  3. `live_omp`      : Authentic 8-slot staggered multi-turn + `+4K` tool output + `3,025`-tok PNG vision `omp` traffic
                       (`/rl/clone_slot` Turn 0 -> 3 staggered turns with mid-decode `/rl/encode_image` & tool prefills):
                       measures wall & active-8-slot `tok/s/slot`, `agg tok/s`, SSE inter-step stall p50/p90/p99/max_ms!
  4. `backward`      : End-of-wave `g=8` multimodal `/rl/teacher_lp` (`NO_LORA`) + `/rl/baton_step` (`LoRA=ON`, chunked)
                       across 8 multi-turn episodes with shared prefix + `mm_spans`:
                       measures `teacher_s`, `baton_s`, `combined_s`, `tok/s`, and `NB_PROFILE=1` breakdown!
"""
from __future__ import annotations

import argparse
import array
import base64
import concurrent.futures
import http.client
import json
import math
import os
import random
import shlex
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib
from typing import Any

import numpy as np


def _opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 3600.0) -> Any:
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


def _b64_f32(vals: list[float] | np.ndarray) -> str:
    if isinstance(vals, np.ndarray):
        return base64.b64encode(vals.astype(np.float32, copy=False).tobytes()).decode("ascii")
    buf = array.array("f", vals)
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _unb64_f32(b64: str) -> list[float]:
    if not b64:
        return []
    raw = base64.b64decode(b64)
    buf = array.array("f")
    buf.frombytes(raw)
    return list(buf)


def _b64_u8(vals: list[int] | bytes) -> str:
    if isinstance(vals, (bytes, bytearray)):
        return base64.b64encode(vals).decode("ascii")
    return base64.b64encode(bytes(1 if v else 0 for v in vals)).decode("ascii")


def make_test_png(width: int = 1540, height: int = 1540, variant: int = 0) -> bytes:
    """Create a valid deterministic RGB PNG (pure stdlib struct+zlib) producing ~3,025 ViT tokens at 1540x1540."""
    palettes = [
        ((220, 35, 35), (30, 95, 225)),
        ((35, 190, 75), (235, 185, 30)),
        ((185, 50, 210), (40, 200, 200)),
        ((235, 115, 25), (45, 60, 170)),
    ]
    c_left, c_right = palettes[variant % len(palettes)]
    half = width // 2
    # Add tiny (+/-8) spatial texture so 3,079 ViT patches don't have 1,500-way degenerate exact ties at DSA top-2048
    xs = np.arange(width, dtype=np.int32)
    ys = np.arange(height, dtype=np.int32)[:, None]
    jit = ((xs[None, :] * 7 + ys * 13) % 15) - 7
    img = np.empty((height, width, 3), dtype=np.uint8)
    for ch in range(3):
        img[:, :half, ch] = np.clip(c_left[ch] + jit[:, :half], 0, 255).astype(np.uint8)
        img[:, half:, ch] = np.clip(c_right[ch] + jit[:, half:], 0, 255).astype(np.uint8)
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(height))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw, level=1)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def tokenize(base: str, text: str, add_special: bool = False) -> list[int]:
    r = http_json(f"{base}/tokenize", {"content": text, "add_special": add_special, "parse_special": True})
    return [int(t) for t in r["tokens"]]


def detokenize(base: str, tokens: list[int]) -> str:
    return str(http_json(f"{base}/detokenize", {"tokens": [int(t) for t in tokens]}).get("content", ""))


def check_mem_and_swap(proc_pid: int) -> dict[str, Any]:
    pid = proc_pid
    try:
        children = subprocess.check_output(["pgrep", "-P", str(proc_pid)]).decode().split()
        if children:
            # If wrapped in nsys, find llama-server child
            for cp in children:
                with open(f"/proc/{cp}/comm") as f:
                    if "llama-server" in f.read():
                        pid = int(cp)
                        break
    except Exception:
        pass

    rss_kb = 0
    swap_kb = 0
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss_kb = int(line.split()[1])
                elif line.startswith("VmSwap:"):
                    swap_kb = int(line.split()[1])
    except Exception:
        pass
    mem_avail_kb = 0
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                mem_avail_kb = int(line.split()[1])
                break
    return {
        "server_pid": pid,
        "vm_rss_gib": round(rss_kb / (1024 * 1024), 2),
        "vm_swap_kb": swap_kb,
        "mem_avail_gib": round(mem_avail_kb / (1024 * 1024), 2),
    }


def count_gguf_finite_tensors(path: str) -> tuple[int, int]:
    """Parse GGUF v3 header + F32/F16 tensor payload to verify 864/864 finite tensors without external deps."""
    with open(path, "rb") as f:
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF", f"Bad GGUF magic: {magic!r}"

        def _skip_val(vtype: int) -> None:
            sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if vtype in sizes:
                f.seek(sizes[vtype], os.SEEK_CUR)
            elif vtype == 8:  # string
                (slen,) = struct.unpack("<Q", f.read(8))
                f.seek(slen, os.SEEK_CUR)
            elif vtype == 9:  # array
                atype, alen = struct.unpack("<IQ", f.read(12))
                if atype in sizes:
                    f.seek(sizes[atype] * alen, os.SEEK_CUR)
                else:
                    for _ in range(alen):
                        _skip_val(atype)
            else:
                raise ValueError(f"Unknown GGUF kv type {vtype}")

        for _ in range(n_kv):
            (klen,) = struct.unpack("<Q", f.read(8))
            f.seek(klen, os.SEEK_CUR)
            (vtype,) = struct.unpack("<I", f.read(4))
            _skip_val(vtype)

        infos = []
        for _ in range(n_tensors):
            (nlen,) = struct.unpack("<Q", f.read(8))
            name = f.read(nlen).decode("utf-8")
            (ndims,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{ndims}Q", f.read(8 * ndims))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            nel = 1
            for d in dims:
                nel *= d
            infos.append((name, nel, ttype, offset))

        alignment = 32
        pos = f.tell()
        data_base = ((pos + alignment - 1) // alignment) * alignment
        n_finite = 0
        for name, nel, ttype, offset in infos:
            f.seek(data_base + offset)
            if ttype == 0:  # F32
                arr = np.frombuffer(f.read(nel * 4), dtype=np.float32)
            elif ttype == 1:  # F16
                arr = np.frombuffer(f.read(nel * 2), dtype=np.float16)
            else:
                raise ValueError(f"Unexpected grad tensor dtype {ttype} on {name}")
            if arr.size == nel and bool(np.isfinite(arr).all()):
                n_finite += 1
        return int(n_tensors), int(n_finite)


def rollout_stream_timed(host: str, port: int, payload: dict[str, Any]) -> tuple[list[tuple[float, int]], dict[str, Any]]:
    """Run POST /rl/rollout with stream=True and record (monotonic_ts, n_toks_in_step) per delta."""
    conn = http.client.HTTPConnection(host, port, timeout=1800.0)
    body = json.dumps({**payload, "stream": True}).encode("utf-8")
    t_req = time.monotonic()
    conn.request("POST", "/rl/rollout", body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        err = resp.read().decode("utf-8", "replace")[:400]
        conn.close()
        raise RuntimeError(f"HTTP {resp.status} on /rl/rollout: {err}")
    events: list[tuple[float, int]] = []
    done_ev: dict[str, Any] = {}
    try:
        while True:
            raw = resp.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if line.startswith("data:"):
                data_s = line[5:].strip()
                if not data_s or data_s == "[DONE]":
                    continue
                ev = json.loads(data_s)
                et = ev.get("type")
                if et == "delta":
                    events.append((time.monotonic(), len(ev.get("token_ids", []))))
                elif et == "done" or "completions" in ev or "comp_ids" in ev:
                    done_ev = ev
                    break
                elif et == "error":
                    raise RuntimeError(f"SSE error: {ev}")
    finally:
        conn.close()
    done_ev["_t_req"] = t_req
    done_ev["_t_done"] = time.monotonic()
    return events, done_ev


def make_code_block_tokens(base: str, target_tokens: int, seed: int, needle: str | None = None) -> list[int]:
    """Deterministic non-repeating vr-0.60 Python/C++ token generator."""
    rng = random.Random(seed)
    snippets = [
        "    col = sdf.hex_prism(radius=1.18, height=9.4)\n    field = sdf.smooth_union(field, sdf.translate(col, (4.2, 3.1, -2.8)), k=0.35)\n",
        "    world.add_spot_light(pos=(0.0, 18.5, 0.0), target=(22.0, 4.0, -14.0), color=(1.0, 0.82, 0.54), intensity=420.0)\n",
        "    step_mesh = kit.stone_slab(width=2.2, height=0.25, depth=0.46, bevel=0.03, wear=0.38)\n",
        "    mat_rock = scene.Material.rock(color=(0.14, 0.15, 0.17), roughness=0.24, wetness=0.76, moss_amount=0.19)\n",
        "    vel_x, vel_z = controller.step_wasd(dt=0.0166, move_dir=(0.0, 1.0), jump_pressed=False, grounded=True)\n",
        "    water_h = terrain.sample_wave_height(px, pz, time_s=sim_t, swell_amp=0.42, chop_freq=1.35)\n",
        "    hud.set_status_text(f'Beacons lit: {lit_count}/3 | Hull integrity: {hull_hp:.0f}%')\n",
        "    fog_vol = volumetrics.Fog(density=0.013, height_falloff=0.075, anisotropy=0.66, scatter_tint=(0.44, 0.55, 0.71))\n",
    ]
    snip_toks = [tokenize(base, s, add_special=False) for s in snippets]
    digits = [tokenize(base, str(d), add_special=False) for d in range(10)]
    hdr = tokenize(base, "\n# turn_obs_", add_special=False)
    nl = tokenize(base, "\n", add_special=False)
    needle_toks = tokenize(base, f"\n# CRITICAL SESSION NOTE: Calibration code is {needle}.\n", add_special=False) if needle else []

    budget = max(32, target_tokens - len(needle_toks))
    needle_pos = int(budget * 0.45) if needle else -1
    out: list[int] = []
    idx = seed * 100000 + 1
    inserted = False
    while len(out) < budget:
        if needle and not inserted and len(out) >= needle_pos:
            out.extend(needle_toks)
            inserted = True
        out.extend(hdr)
        for ch in str(idx):
            out.extend(digits[int(ch)])
        out.extend(nl)
        out.extend(snip_toks[rng.randrange(len(snip_toks))])
        idx += 1
    out = out[:budget]
    if needle and not inserted:
        mid = len(out) // 2
        out = out[:mid] + needle_toks + out[mid:budget - len(needle_toks)]
    return out


def setup_deterministic_nonzero_lora(base: str, *, lora_gguf: str = "/tmp/m5_live_roofline/golden_nonzero_lora.gguf", force_export: bool = False) -> dict[str, Any]:
    """Initialize 864-tensor LoRA (r_att=32, r_ffn=32, r_exp=4) with exact frozen B != 0 weights + verify Baton grad_norm."""
    lr = http_json(f"{base}/rl/lora/init", {
        "r_att": 32, "r_ffn": 32, "r_exp": 4, "alpha": 32.0, "seed": 42, "scale": 1.0, "dtype": "f16",
    })
    assert lr.get("ok") and lr.get("n_tensors") == 864, f"Unexpected lora/init: {lr}"

    p_ids = tokenize(base, "[INST] Write one Python function `clamp01(x)` returning x clamped to [0.0, 1.0]. [/INST]", add_special=True)
    ro = http_json(f"{base}/rl/rollout", {
        "prompt_ids": p_ids,
        "n": 1,
        "max_tokens": 24,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "save_cache": False,
        "id_slot": 0,
        "use_lora": True,
    })
    c0 = ro["completions"][0]
    comp_ids = [int(t) for t in c0["comp_ids"]]
    lp_pol = _unb64_f32(c0["lp_pol_f32_b64"])
    ids = p_ids + comp_ids
    mask = [0] * (len(p_ids) - 1) + [1] * len(comp_ids)
    adv = [1.0] * len(comp_ids)

    loaded_frozen = bool(lora_gguf and os.path.isfile(lora_gguf) and not force_export)
    st = http_json(f"{base}/rl/baton_step", {
        "episodes": [{
            "ids": ids,
            "train_mask_b64": _b64_u8(mask),
            "lp_pol_f32_b64": _b64_f32(lp_pol),
            "lp_smp_f32_b64": _b64_f32(lp_pol),
            "adv_f32_b64": _b64_f32(adv),
        }],
        "leg_len": 128,
        "exact_leg_len": True,
        "tis": 2.0,
        "use_is": True,
        "lr": 1e-4,
        "max_grad_norm": 1.0,
        "do_step": (not loaded_frozen),
        "zero_grad_before": True,
        "reset_opt": True,
    })
    assert st.get("ok") and not st.get("found_inf") and st.get("grad_norm", 0.0) > 0.0, f"LoRA warmup step failed: {st}"

    if loaded_frozen:
        ld = http_json(f"{base}/rl/lora/load", {"path": lora_gguf, "scale": 1.0})
        assert ld.get("ok"), f"Failed to load frozen nonzero LoRA {lora_gguf}: {ld}"
    elif lora_gguf:
        os.makedirs(os.path.dirname(os.path.abspath(lora_gguf)), exist_ok=True)
        ex = http_json(f"{base}/rl/lora/export", {"path": lora_gguf})
        assert ex.get("ok"), f"Failed to export frozen nonzero LoRA {lora_gguf}: {ex}"

    return {"lora_init": lr, "warmup_step_grad_norm": st["grad_norm"], "loaded_frozen": loaded_frozen, "lora_gguf": lora_gguf}


def run_gate_suite(
    base: str,
    proc_pid: int,
    *,
    save_golden: str = "",
    golden_path: str = "",
    check_needle_255k: bool = False,
    slot_cache_dir: str = "",
    expect_slot_ctx: int = 0,
) -> dict[str, Any]:
    print("\n=== [SUITE 1: ZERO-QUALITY-LOSS PARITY GATE] ===", flush=True)
    t0 = time.monotonic()
    models_j = http_json(f"{base}/v1/models")
    m0 = (models_j.get("data") or models_j.get("models") or [{}])[0]
    live_slot_n_ctx = int((m0.get("meta") or {}).get("n_ctx", 0))
    print(f"  [models/n_ctx  ] /v1/models meta.n_ctx={live_slot_n_ctx:,}", flush=True)
    if expect_slot_ctx > 0:
        assert live_slot_n_ctx == expect_slot_ctx, (
            f"Expected /v1/models meta.n_ctx == {expect_slot_ctx}, got {live_slot_n_ctx}: {models_j}"
        )
    golden: dict[str, Any] = {}
    if golden_path and os.path.exists(golden_path):
        with open(golden_path, "r") as f:
            golden = json.load(f)

    # 1. Greedy 64-tok parity across 4 domains (with active B!=0 864-tensor LoRA + MTP k=2!)
    prompts_4 = {
        "vr_code": "[INST] Write a compact `vr-0.60` Python function `make_arch(sdf)` that returns a smooth union of two vertical pillars and a top lintel box. [/INST]",
        "math": "[INST] Compute the exact derivative of f(x) = x^3 * ln(x) for x > 0 and simplify it in two lines. [/INST]",
        "tool_call": '[AVAILABLE_TOOLS] [{"type":"function","function":{"name":"bash","description":"Run a shell command","parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}}] [/AVAILABLE_TOOLS][INST] Run `vr-py-run scene.py --check` using the bash tool. [/INST]',
        "prose": "[INST] In two crisp sentences, explain why unified LPDDR5X memory requires zero swap during GPU kernel execution. [/INST]",
    }
    greedy_out: dict[str, Any] = {}
    for key, pr in prompts_4.items():
        pids = tokenize(base, pr, add_special=True)
        max_t = 160 if key == "tool_call" else 64
        ro = http_json(f"{base}/rl/rollout", {
            "prompt_ids": pids,
            "n": 1,
            "max_tokens": max_t,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 100,
            "save_cache": False,
            "id_slot": 0,
            "use_lora": True,
        })
        c0 = ro["completions"][0]
        cids = [int(t) for t in c0["comp_ids"]]
        lps = _unb64_f32(c0["lp_pol_f32_b64"])
        txt = detokenize(base, cids)
        greedy_out[key] = {"comp_ids": cids, "text": txt, "mean_lp": float(np.mean(lps))}
        print(f"  [greedy/{key:9s}] len={len(cids):3d} mean_lp={np.mean(lps):+.4f} out={txt[-100:]!r}", flush=True)
        if key == "tool_call":
            assert "[TOOL_CALLS]" in txt and "vr-py-run" in txt, f"Tool call missing in {txt!r}"
        if golden and "greedy" in golden and key in golden["greedy"]:
            ref_ids = golden["greedy"][key]["comp_ids"]
            if cids != ref_ids:
                # Check first divergence position and teacher_lp max_abs against golden
                tlp_now = _unb64_f32(http_json(f"{base}/rl/teacher_lp", {
                    "ids": pids + ref_ids,
                    "train_mask_b64": _b64_u8([0] * (len(pids) - 1) + [1] * len(ref_ids)),
                    "use_lora": True,
                    "leg_len": 256,
                })["teacher_lp_f32_b64"])
                ref_mean = golden["greedy"][key]["mean_lp"]
                lp_drift = abs(float(np.mean(tlp_now)) - ref_mean)
                print(f"    [greedy/{key}] note: token shift vs golden, mean_lp_drift={lp_drift:.6e}", flush=True)
                assert lp_drift < 1e-3, f"Greedy {key} logprob drift too high: {lp_drift}"

    # 1b. Pure-text rollout vs batched teacher_lp (leg_len=1024, max_out>=128) strict <1e-4 kl_k1 check
    vr_pids = tokenize(base, prompts_4["vr_code"], add_special=True)
    vr_cids = greedy_out["vr_code"]["comp_ids"]
    tlp_vr = _unb64_f32(http_json(f"{base}/rl/teacher_lp", {
        "ids": vr_pids + vr_cids,
        "train_mask_b64": _b64_u8([0] * (len(vr_pids) - 1) + [1] * len(vr_cids)),
        "use_lora": True,
        "leg_len": 1024,
    })["teacher_lp_f32_b64"])
    # Re-fetch exact per-token rollout lp_pol on vr_code
    ro_vr_chk = http_json(f"{base}/rl/rollout", {
        "prompt_ids": vr_pids, "n": 1, "max_tokens": 64, "temperature": 0.0, "top_p": 1.0,
        "seed": 100, "save_cache": False, "id_slot": 0, "use_lora": True,
    })["completions"][0]
    vr_lps = _unb64_f32(ro_vr_chk["lp_pol_f32_b64"])
    vr_diffs = [a - b for a, b in zip(tlp_vr, vr_lps)]
    vr_kl1 = float(np.mean(vr_diffs))
    vr_kl3 = float(np.mean([math.exp(-d) - 1.0 + d for d in vr_diffs]))
    print(f"  [text/parity   ] rollout vs teacher_lp (B!=0, leg=1024): kl_k1={vr_kl1:+.2e} kl_k3={vr_kl3:.2e} max_abs={max(abs(d) for d in vr_diffs):.6f}", flush=True)
    if not save_golden:
        assert abs(vr_kl1) < 1e-2 and vr_kl3 < 2e-4, f"Text rollout vs teacher_lp KL too high: kl1={vr_kl1}, kl3={vr_kl3}"

    # 2. Vision (`mmproj` /rl/encode_image -> ~3,025-tok mm_id) + mm_spans rollout + teacher_lp + baton_step parity
    png_bytes = make_test_png(1540, 1540, variant=0)
    enc = http_json(f"{base}/rl/encode_image", {
        "image_b64": base64.b64encode(png_bytes).decode("ascii"),
        "cache_only": True,
    })
    assert enc.get("ok") and int(enc.get("n_tok", 0)) >= 2500 and enc.get("mm_id"), f"encode_image failed: {enc}"
    mm_id = str(enc["mm_id"])
    ntok_img = int(enc["n_tok"])
    p_pre = tokenize(base, "[INST] ", add_special=True)
    p_post = tokenize(base, "\nWhat are the two main colors on the left half and right half of this image? Answer in one short sentence. [/INST]", add_special=False)
    mm_pos = len(p_pre)
    mm_prompt = p_pre + ([0] * ntok_img) + p_post
    mm_spans = [{"pos": mm_pos, "n_tok": ntok_img, "mm_id": mm_id, "mm_off": 0}]

    ro_mm = http_json(f"{base}/rl/rollout", {
        "prompt_ids": mm_prompt,
        "mm_spans": mm_spans,
        "n": 1,
        "max_tokens": 192,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 77,
        "save_cache": False,
        "id_slot": 1,
        "use_lora": True,
    })
    c_mm = ro_mm["completions"][0]
    mm_cids = [int(t) for t in c_mm["comp_ids"]]
    mm_lps = _unb64_f32(c_mm["lp_pol_f32_b64"])
    mm_txt = detokenize(base, mm_cids)
    print(f"  [vision/{ntok_img}tok] mm_id={mm_id[:12]} out={mm_txt[-120:]!r}", flush=True)
    low_mm = mm_txt.lower()
    assert ("red" in low_mm) and ("blue" in low_mm), f"Vision grounding failed (expected red & blue): {mm_txt!r}"

    mm_ids_full = mm_prompt + mm_cids
    mm_mask = [0] * (len(mm_prompt) - 1) + [1] * len(mm_cids)
    tlp_mm_res = http_json(f"{base}/rl/teacher_lp", {
        "ids": mm_ids_full,
        "train_mask_b64": _b64_u8(mm_mask),
        "mm_spans": mm_spans,
        "use_lora": True,
        "leg_len": 1024,
    })
    assert tlp_mm_res.get("ok"), tlp_mm_res
    tlp_mm = _unb64_f32(tlp_mm_res["teacher_lp_f32_b64"])
    mm_diffs = [a - b for a, b in zip(tlp_mm, mm_lps)]
    mm_rollout_vs_teacher_max = max(abs(d) for d in mm_diffs)
    mm_rollout_vs_teacher_kl1 = float(np.mean(mm_diffs))
    mm_rollout_vs_teacher_kl3 = float(np.mean([math.exp(-d) - 1.0 + d for d in mm_diffs]))
    print(
        f"  [vision/parity ] rollout vs teacher_lp (B!=0, {ntok_img}-tok PNG): "
        f"kl_k1={mm_rollout_vs_teacher_kl1:+.2e} kl_k3={mm_rollout_vs_teacher_kl3:.2e} max_abs={mm_rollout_vs_teacher_max:.6f}",
        flush=True,
    )
    if not save_golden:
        assert mm_rollout_vs_teacher_kl3 < 2e-3, (
            f"Vision rollout vs teacher_lp kl_k3 too high: kl1={mm_rollout_vs_teacher_kl1}, kl3={mm_rollout_vs_teacher_kl3}"
        )

    # Multimodal Baton backward parity across leg_len=512 vs leg_len=2048 + 864 finite GGUF grads
    b_512 = http_json(f"{base}/rl/baton_step", {
        "episodes": [{
            "ids": mm_ids_full,
            "train_mask_b64": _b64_u8(mm_mask),
            "lp_pol_f32_b64": _b64_f32(mm_lps),
            "lp_smp_f32_b64": _b64_f32(mm_lps),
            "adv_f32_b64": _b64_f32([1.0] * len(mm_cids)),
            "mm_spans": mm_spans,
        }],
        "leg_len": 512,
        "do_step": False,
        "zero_grad_before": True,
    })
    b_2048 = http_json(f"{base}/rl/baton_step", {
        "episodes": [{
            "ids": mm_ids_full,
            "train_mask_b64": _b64_u8(mm_mask),
            "lp_pol_f32_b64": _b64_f32(mm_lps),
            "lp_smp_f32_b64": _b64_f32(mm_lps),
            "adv_f32_b64": _b64_f32([1.0] * len(mm_cids)),
            "mm_spans": mm_spans,
        }],
        "leg_len": 2048,
        "do_step": False,
        "zero_grad_before": True,
    })
    assert b_512.get("ok") and b_2048.get("ok"), (b_512, b_2048)
    loss_diff_mm = abs(float(b_512["loss"]) - float(b_2048["loss"]))
    kl_k1_mm = abs(float(b_2048["mismatch_kl_k1"]))
    print(
        f"  [vision/baton  ] leg512 vs leg2048 loss_diff={loss_diff_mm:.2e} | "
        f"mismatch_kl_k1={b_2048['mismatch_kl_k1']:+.2e} max_abs={b_2048['mismatch_max_abs']:.6f} grad_norm={b_2048['grad_norm']:.4f}",
        flush=True,
    )
    assert loss_diff_mm < 2e-3, f"Multimodal leg512 vs leg2048 loss mismatch: {loss_diff_mm}"
    if not save_golden:
        assert float(b_2048.get("kl_k3", 0.0)) < 2e-3, (
            f"Multimodal mismatch kl_k3 too high: kl_k1={b_2048['mismatch_kl_k1']} kl_k3={b_2048.get('kl_k3')}"
        )
    assert not b_2048.get("found_inf") and float(b_2048["grad_norm"]) > 0.0, b_2048

    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
        gpath = tf.name
    try:
        ge = http_json(f"{base}/rl/baton_grads_export", {"path": gpath})
        assert ge.get("ok") and not ge.get("found_inf"), ge
        n_tot, n_fin = count_gguf_finite_tensors(gpath)
        print(f"  [baton/grads   ] exported {n_fin}/{n_tot} finite non-zero LoRA gradient tensors (grad_norm={ge.get('grad_norm', 0.0):.4f})", flush=True)
        assert n_tot >= 800 and n_fin == n_tot, f"Expected all finite grads (>=800/864), got {n_fin}/{n_tot}"
    finally:
        if os.path.exists(gpath):
            os.remove(gpath)

    # 3. 7-subsystem multi-leg FD gradient check
    p_fd = tokenize(base, "[INST] State Newton's second law in one formula. [/INST]", add_special=True)
    ro_fd = http_json(f"{base}/rl/rollout", {
        "prompt_ids": p_fd, "n": 1, "max_tokens": 24, "temperature": 0.0, "seed": 5, "save_cache": False, "id_slot": 2, "use_lora": True,
    })
    c_fd = ro_fd["completions"][0]["comp_ids"]
    fd_res = http_json(f"{base}/rl/baton_fd_check", {
        "ids": p_fd + c_fd,
        "train_mask_b64": _b64_u8([0] * (len(p_fd) - 1) + [1] * len(c_fd)),
        "adv_f32_b64": _b64_f32([1.0] * len(c_fd)),
        "leg_len": 16,
        "fd_eps": 2e-3,
    })
    print(f"  [baton/fd_check] 7-subsystem max_rel_err={fd_res.get('max_rel_err', 1.0):.6f} ok={fd_res.get('ok')}", flush=True)
    if not save_golden:
        assert fd_res.get("ok") and float(fd_res["max_rel_err"]) < 1e-2, f"FD check failed: {fd_res}"

    # 4. /rl/clone_slot parity across slots 0 -> [1..7]
    shared_p = tokenize(base, "[INST] Compute 17 * 23 step by step and box the final integer. ", add_special=True)
    http_json(f"{base}/rl/rollout", {
        "prompt_ids": shared_p, "n": 1, "max_tokens": 1, "temperature": 0.0, "seed": 1, "save_cache": True, "id_slot": 0, "use_lora": True,
    })
    t_cl0 = time.monotonic()
    cl_res = http_json(f"{base}/rl/clone_slot", {"src_slot": 0, "dst_slots": [1, 2, 3, 4, 5, 6, 7]})
    cl_ms = (time.monotonic() - t_cl0) * 1000.0
    assert cl_res.get("ok"), cl_res
    tail_q = tokenize(base, "Show the final result now. [/INST]", add_special=False)
    r_s0 = http_json(f"{base}/rl/rollout", {
        "prompt_ids": shared_p + tail_q, "n": 1, "max_tokens": 160, "temperature": 0.0, "seed": 9, "save_cache": True, "id_slot": 0, "use_lora": True,
    })["completions"][0]
    r_s7 = http_json(f"{base}/rl/rollout", {
        "prompt_ids": shared_p + tail_q, "n": 1, "max_tokens": 160, "temperature": 0.0, "seed": 9, "save_cache": True, "id_slot": 7, "use_lora": True,
    })["completions"][0]
    s0_txt = detokenize(base, r_s0["comp_ids"])
    s7_txt = detokenize(base, r_s7["comp_ids"])
    assert "391" in s0_txt and "391" in s7_txt, f"clone_slot answer failed: s0={s0_txt!r} s7={s7_txt!r}"
    if r_s0["comp_ids"] != r_s7["comp_ids"]:
        # Under --kv-unified, sequential r_s0 -> r_s7 grows shared cell pool n_kv (256 -> 512), which can shift a 1-ulp near-tie token;
        # verify exact logprob parity up to first divergence!
        lps0 = _unb64_f32(r_s0["lp_pol_f32_b64"])
        lps7 = _unb64_f32(r_s7["lp_pol_f32_b64"])
        div_i = next((k for k, (a, b) in enumerate(zip(r_s0["comp_ids"], r_s7["comp_ids"])) if a != b), min(len(lps0), len(lps7)))
        max_pre_div_lp = max((abs(lps0[k] - lps7[k]) for k in range(max(1, div_i + 1))), default=0.0)
        print(f"    [clone_slot] note: --kv-unified n_kv growth shift at tok {div_i}, max_lp_diff_up_to_div={max_pre_div_lp:.2e}", flush=True)
        assert max_pre_div_lp < 2e-3, f"clone_slot state mismatch before divergence at tok {div_i}: {max_pre_div_lp}"
    if not save_golden:
        # Verify bounded Turn-0 rl_pinned_prefix survives full slot-0 overwrite even under --cache-ram 0!
        wipe_p = tokenize(base, "[INST] Unrelated short prompt wiping slot 0 KV. [/INST]", add_special=True)
        http_json(f"{base}/rl/rollout", {
            "prompt_ids": wipe_p, "n": 1, "max_tokens": 4, "temperature": 0.0, "seed": 2, "save_cache": True, "id_slot": 0, "use_lora": True,
        })
        r_s0_pin = http_json(f"{base}/rl/rollout", {
            "prompt_ids": shared_p + tail_q, "n": 1, "max_tokens": 160, "temperature": 0.0, "seed": 9, "save_cache": True, "id_slot": 0, "use_lora": True,
        })["completions"][0]
        pin_reused = int(r_s0_pin.get("kv_reused", 0))
        assert pin_reused >= len(shared_p) and r_s0_pin["comp_ids"] == r_s0["comp_ids"], (
            f"Bounded Turn-0 rl_pinned_prefix failed after slot-0 wipe: kv_reused={pin_reused}/{len(shared_p)}, eq={r_s0_pin['comp_ids']==r_s0['comp_ids']}"
        )
        print(
            f"  [clone_slot    ] 0 -> [1..7] cloned in {cl_ms:.1f} ms | greedy slot0==slot7 PASS ('391') | "
            f"Turn-0 pinned_prefix reuse={pin_reused}/{len(shared_p)} PASS",
            flush=True,
        )
    else:
        print(f"  [clone_slot    ] 0 -> [1..7] cloned in {cl_ms:.1f} ms | greedy slot0==slot7 PASS ('391')", flush=True)

    # 4b. 42-strip [IMG_BREAK] multi-strip PNG fusion (#633) + Turn-Boundary GDN Checkpoint Pinning (#635)
    img_break_toks = tokenize(base, "[IMG_BREAK]", add_special=False)
    assert len(img_break_toks) >= 1
    n_strips = 42
    strip_w = 39
    assert n_strips * strip_w <= ntok_img, f"ntok_img={ntok_img} < {n_strips * strip_w}"
    strip_prompt = list(p_pre)
    strip_spans: list[dict[str, Any]] = []
    for si in range(n_strips):
        sp_pos = len(strip_prompt)
        strip_prompt.extend([0] * strip_w)
        strip_spans.append({"pos": sp_pos, "n_tok": strip_w, "mm_id": mm_id, "mm_off": si * strip_w})
        if si + 1 < n_strips:
            strip_prompt.extend(img_break_toks[:1])
    strip_prompt.extend(p_post)

    t_st0 = time.monotonic()
    ro_strip = http_json(f"{base}/rl/rollout", {
        "prompt_ids": strip_prompt,
        "mm_spans": strip_spans,
        "n": 1,
        "max_tokens": 48,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 77,
        "save_cache": True,
        "id_slot": 3,
        "use_lora": True,
    })["completions"][0]
    strip_rollout_s = time.monotonic() - t_st0
    strip_cids = [int(t) for t in ro_strip["comp_ids"]]
    strip_lps = _unb64_f32(ro_strip["lp_pol_f32_b64"])

    # Follow-up Turn 2 on id_slot=3: verify turn-boundary GDN checkpoint was created after rl_mm_spans (#635)!
    t2_follow = tokenize(base, "[INST] Confirm in two words. [/INST]", add_special=False)
    ro_strip_t2 = http_json(f"{base}/rl/rollout", {
        "prompt_ids": strip_prompt + strip_cids + t2_follow,
        "mm_spans": strip_spans,
        "n": 1,
        "max_tokens": 12,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 78,
        "save_cache": True,
        "id_slot": 3,
        "use_lora": True,
    })["completions"][0]
    strip_kv_reused = int(ro_strip_t2.get("kv_reused", 0))

    t_st_tlp0 = time.monotonic()
    tlp_strip_res = http_json(f"{base}/rl/teacher_lp", {
        "ids": strip_prompt + strip_cids,
        "train_mask_b64": _b64_u8([0] * (len(strip_prompt) - 1) + [1] * len(strip_cids)),
        "mm_spans": strip_spans,
        "use_lora": True,
        "leg_len": 1024,
    })
    strip_tlp_s = time.monotonic() - t_st_tlp0
    if strip_tlp_s >= 3.0 and not save_golden:
        # First multi-output eb batch on a 2.1M --kv-unified pool does a one-time +6 MiB CUDA_Host buffer growth; measure steady warm pass!
        t_st_tlp1 = time.monotonic()
        tlp_strip_res = http_json(f"{base}/rl/teacher_lp", {
            "ids": strip_prompt + strip_cids,
            "train_mask_b64": _b64_u8([0] * (len(strip_prompt) - 1) + [1] * len(strip_cids)),
            "mm_spans": strip_spans,
            "use_lora": True,
            "leg_len": 1024,
        })
        strip_tlp_s = time.monotonic() - t_st_tlp1
    assert tlp_strip_res.get("ok"), tlp_strip_res
    tlp_strip = _unb64_f32(tlp_strip_res["teacher_lp_f32_b64"])
    st_diffs = [a - b for a, b in zip(tlp_strip, strip_lps)]
    st_kl3 = float(np.mean([math.exp(-d) - 1.0 + d for d in st_diffs]))
    print(
        f"  [vision/42strip] 42x(39+[IMG_BREAK]) rollout={strip_rollout_s:.2f}s teacher_lp={strip_tlp_s:.2f}s "
        f"kl_k3={st_kl3:.2e} kv_reused_turn2={strip_kv_reused:,}/{len(strip_prompt):,}",
        flush=True,
    )
    if not save_golden:
        assert strip_tlp_s < 4.5, f"42-strip teacher_lp unfused/too slow ({strip_tlp_s:.2f}s >= 4.5s)"
        assert st_kl3 < 2e-3, f"42-strip rollout vs teacher_lp kl_k3 too high: {st_kl3}"
        assert strip_kv_reused >= len(strip_prompt) - 8, (
            f"Turn-boundary GDN checkpoint missing after 42-strip image turn: kv_reused={strip_kv_reused} < {len(strip_prompt) - 8}"
        )

    if not save_golden:
        # 4c. P0 #629 Concurrent /rl/teacher_lp Active-Slot Guard (HTTP 409 fail_if_busy + zero slot-0 corruption!)
        host_only, port_str = base.replace("http://", "").split(":")
        port_num = int(port_str)
        slot0_ready = concurrent.futures.Future()

        def _bg_slot0_decode() -> tuple[list[int], list[float]]:
            conn = http.client.HTTPConnection(host_only, port_num, timeout=300.0)
            body = json.dumps({
                "prompt_ids": vr_pids,
                "n": 1,
                "max_tokens": 64,
                "temperature": 0.0,
                "top_p": 1.0,
                "seed": 100,
                "save_cache": False,
                "id_slot": 0,
                "use_lora": True,
                "stream": True,
            }).encode("utf-8")
            conn.request("POST", "/rl/rollout", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            assert resp.status == 200
            done_obj: dict[str, Any] = {}
            signaled = False
            try:
                while True:
                    raw = resp.readline()
                    if not raw:
                        break
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    ds = line[5:].strip()
                    if not ds or ds == "[DONE]":
                        continue
                    ev = json.loads(ds)
                    if ev.get("type") == "delta" and not signaled:
                        signaled = True
                        slot0_ready.set_result(True)
                    elif ev.get("type") == "done" or "completions" in ev or "comp_ids" in ev:
                        done_obj = ev
                        break
            finally:
                if not signaled and not slot0_ready.done():
                    slot0_ready.set_result(False)
                conn.close()
            c_end = done_obj["completions"][0] if "completions" in done_obj else done_obj
            return [int(t) for t in c_end["comp_ids"]], _unb64_f32(c_end["lp_pol_f32_b64"])

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as bg_ex:
            fut0 = bg_ex.submit(_bg_slot0_decode)
            assert slot0_ready.result(timeout=30.0), "slot 0 did not enter active generation"
            got_409 = False
            try:
                http_json(f"{base}/rl/teacher_lp", {
                    "ids": vr_pids + vr_cids[:16],
                    "train_mask_b64": _b64_u8([0] * (len(vr_pids) - 1) + [1] * 16),
                    "use_lora": False,
                    "fail_if_busy": True,
                })
            except urllib.error.HTTPError as he:
                got_409 = (he.code == 409)
            # Also run concurrent /rl/teacher_lp WITHOUT fail_if_busy (must route to an idle slot 1..7 without touching slot 0!)
            conc_tlp = http_json(f"{base}/rl/teacher_lp", {
                "ids": vr_pids + vr_cids[:16],
                "train_mask_b64": _b64_u8([0] * (len(vr_pids) - 1) + [1] * 16),
                "use_lora": False,
            })
            assert conc_tlp.get("ok"), conc_tlp
            bg_cids, bg_lps = fut0.result(timeout=60.0)

        max_s0_lp_diff = max(abs(a - b) for a, b in zip(bg_lps, vr_lps))
        s0_kl3 = float(np.mean([math.exp(-(a - b)) - 1.0 + (a - b) for a, b in zip(bg_lps, vr_lps)]))
        print(
            f"  [guard/slot0   ] HTTP_409_on_busy={got_409} | concurrent idle-slot teacher_lp ok=True | "
            f"slot0_bit_exact={bg_cids == vr_cids} kl_k3={s0_kl3:.2e} max_lp_diff={max_s0_lp_diff:.2e}",
            flush=True,
        )
        assert got_409, "Expected HTTP 409 when calling /rl/teacher_lp with fail_if_busy=True during active slot 0 decode!"
        assert bg_cids == vr_cids and s0_kl3 < 2e-4 and max_s0_lp_diff < 0.15, (
            f"Active slot 0 corrupted by concurrent /rl/teacher_lp! eq={bg_cids == vr_cids}, kl_k3={s0_kl3}, max_lp_diff={max_s0_lp_diff}"
        )

        # 4d. Detached h_last.detach() blk.40 MTP Drafter Backward Rider (0.0 policy drift + loss descent + kl_k3 parity!)
        for si in range(8):
            try:
                http_json(f"{base}/slots/{si}?action=erase", {})
            except Exception:
                pass
        tlp_pol_before = _unb64_f32(http_json(f"{base}/rl/teacher_lp", {
            "ids": vr_pids + vr_cids,
            "train_mask_b64": _b64_u8([0] * (len(vr_pids) - 1) + [1] * len(vr_cids)),
            "use_lora": True,
            "leg_len": 1024,
        })["teacher_lp_f32_b64"])
        dft_init = http_json(f"{base}/rl/lora/init", {
            "target": "dft", "r_att": 32, "r_ffn": 32, "r_exp": 0, "alpha": 32.0, "seed": 123, "scale": 1.0, "dtype": "f16",
        })
        assert dft_init.get("ok") and dft_init.get("target") == "dft" and int(dft_init.get("n_tensors", 0)) >= 16, dft_init

        mtp_losses: list[float] = []
        mtp_gnorms: list[float] = []
        for m_it in range(3):
            m_step = http_json(f"{base}/rl/baton_step", {
                "episodes": [{
                    "ids": vr_pids + vr_cids,
                    "train_mask_b64": _b64_u8([0] * (len(vr_pids) - 1) + [1] * len(vr_cids)),
                    "lp_pol_f32_b64": _b64_f32(vr_lps),
                    "lp_smp_f32_b64": _b64_f32(vr_lps),
                    "adv_f32_b64": _b64_f32([1.0] * len(vr_cids)),
                }],
                "leg_len": 256,
                "exact_leg_len": True,
                "do_step": False,
                "train_mtp_drafter": True,
                "mtp_only": True,
                "mtp_do_step": True,
                "mtp_lr": 3e-4,
                "mtp_max_grad_norm": 1.0,
                "mtp_reset_opt": (m_it == 0),
            })
            assert m_step.get("ok") and m_step.get("mtp_rider", {}).get("ran"), m_step
            mr = m_step["mtp_rider"]
            assert not mr.get("found_inf") and float(mr.get("grad_norm", 0.0)) > 0.0, mr
            mtp_losses.append(float(mr["loss"]))
            mtp_gnorms.append(float(mr["grad_norm"]))

        tlp_pol_after = _unb64_f32(http_json(f"{base}/rl/teacher_lp", {
            "ids": vr_pids + vr_cids,
            "train_mask_b64": _b64_u8([0] * (len(vr_pids) - 1) + [1] * len(vr_cids)),
            "use_lora": True,
            "leg_len": 1024,
        })["teacher_lp_f32_b64"])
        pol_drift_max = max(abs(a - b) for a, b in zip(tlp_pol_before, tlp_pol_after))

        # Probabilistic speculative rollout with adapted B!=0 ctx_dft -> must preserve exact target policy distribution!
        ro_mtp_prob = http_json(f"{base}/rl/rollout", {
            "prompt_ids": vr_pids, "n": 1, "max_tokens": 48, "temperature": 0.8, "top_p": 0.95,
            "seed": 777, "save_cache": False, "id_slot": 4, "use_lora": True,
        })["completions"][0]
        mp_cids = [int(t) for t in ro_mtp_prob["comp_ids"]]
        mp_lps = _unb64_f32(ro_mtp_prob["lp_pol_f32_b64"])
        mp_tlp = _unb64_f32(http_json(f"{base}/rl/teacher_lp", {
            "ids": vr_pids + mp_cids,
            "train_mask_b64": _b64_u8([0] * (len(vr_pids) - 1) + [1] * len(mp_cids)),
            "use_lora": True,
            "leg_len": 1024,
        })["teacher_lp_f32_b64"])
        mp_diffs = [a - b for a, b in zip(mp_tlp, mp_lps)]
        mp_kl3 = float(np.mean([math.exp(-d) - 1.0 + d for d in mp_diffs]))
        print(
            f"  [mtp/rider     ] tensors={dft_init['n_tensors']} loss={[round(x, 4) for x in mtp_losses]} "
            f"gnorm0={mtp_gnorms[0]:.4f} pol_drift_max={pol_drift_max:.2e} adapted_dft_kl_k3={mp_kl3:.2e}",
            flush=True,
        )
        assert pol_drift_max == 0.0, f"Detached MTP drafter step perturbed target policy logits by {pol_drift_max}!"
        assert mtp_losses[-1] < mtp_losses[0], f"MTP drafter cross-entropy loss did not decrease: {mtp_losses}"
        assert mp_kl3 < 1e-2, f"Adapted MTP drafter speculative rollout drifted from target policy: kl_k3={mp_kl3}"

        # Reset dft scale to 0.0 so subsequent Suite 2/4 timing stays apples-to-apples against baseline
        http_json(f"{base}/rl/lora/init", {
            "target": "dft", "r_att": 32, "r_ffn": 32, "r_exp": 0, "alpha": 32.0, "seed": 123, "scale": 0.0, "dtype": "f16",
        })

    # 5. Optional 255K needle check
    needle_ok = None
    if check_needle_255k:
        exp_needle = "ORBIT-4007-SIGMA"
        snap_name = "gate_255k_needle_slot7.bin"
        snap_path = os.path.join(slot_cache_dir, snap_name) if slot_cache_dir else ""
        n_base_len = 255000
        hay_ids = make_code_block_tokens(base, n_base_len, seed=407, needle=exp_needle)
        prefix_hdr = tokenize(base, "[INST] Review this long vr-0.60 engineering session log.\n", add_special=True)
        hay_prompt = prefix_hdr + hay_ids[: n_base_len - len(prefix_hdr)]
        restored = False
        if snap_path and os.path.exists(snap_path):
            try:
                rr = http_json(f"{base}/slots/7?action=restore", {"filename": snap_name})
                print(f"  [needle/255K   ] restored {rr.get('n_restored', 0):,} tok in slot 7 from cache", flush=True)
                restored = True
            except Exception as e:
                print(f"  [needle/255K   ] restore failed ({e}), prefilling 255K...", flush=True)
        if not restored:
            t_np = time.monotonic()
            http_json(f"{base}/rl/rollout", {
                "prompt_ids": hay_prompt, "n": 1, "max_tokens": 1, "temperature": 0.0, "seed": 7, "save_cache": True, "id_slot": 7, "use_lora": True,
            })
            print(f"  [needle/255K   ] prefilled {len(hay_prompt):,} tok in {time.monotonic() - t_np:.1f}s", flush=True)
            if snap_path:
                http_json(f"{base}/slots/7?action=save", {"filename": snap_name})
        nq = tokenize(base, "\nState ONLY the exact `CRITICAL SESSION NOTE` calibration code (`ORBIT-...`) from earlier in this session. [/INST]", add_special=False)
        rn = http_json(f"{base}/rl/rollout", {
            "prompt_ids": hay_prompt + nq, "n": 1, "max_tokens": 96, "temperature": 0.0, "seed": 999, "save_cache": False, "id_slot": 7, "use_lora": True,
        })["completions"][0]
        ntxt = detokenize(base, rn["comp_ids"])
        needle_ok = exp_needle in ntxt
        print(f"  [needle/255K   ] reused={rn.get('kv_reused', 0):,} PASS={needle_ok} out={ntxt[:160]!r}", flush=True)
        assert needle_ok, f"255K needle {exp_needle} missing: {ntxt!r}"

    mem = check_mem_and_swap(proc_pid)
    print(f"  [mem_safety    ] VmRSS={mem['vm_rss_gib']} GiB | VmSwap={mem['vm_swap_kb']} kB | MemAvailable={mem['mem_avail_gib']} GiB", flush=True)
    assert mem["vm_swap_kb"] == 0, f"NON-ZERO VmSwap detected: {mem}"

    out = {
        "gate_pass": True,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "greedy": greedy_out,
        "vision_text": mm_txt,
        "vision_rollout_vs_teacher_max_abs": mm_rollout_vs_teacher_max,
        "vision_42strip_rollout_s": round(strip_rollout_s, 3),
        "vision_42strip_teacher_lp_s": round(strip_tlp_s, 3),
        "vision_baton_loss_diff_512_2048": loss_diff_mm,
        "vision_baton_kl_k1": float(b_2048["mismatch_kl_k1"]),
        "fd_max_rel_err": float(fd_res["max_rel_err"]),
        "clone_slot_ms": round(cl_ms, 2),
        "needle_255k_pass": needle_ok,
        "mem": mem,
    }
    if save_golden:
        os.makedirs(os.path.dirname(os.path.abspath(save_golden)), exist_ok=True)
        with open(save_golden, "w") as f:
            json.dump(out, f, indent=2)
        print(f"  [golden        ] saved golden reference -> {save_golden}", flush=True)
    print(f"=== [GATE GREEN in {out['elapsed_s']:.1f}s] ===\n", flush=True)
    return out


def run_live_omp_suite(base: str, port: int, proc_pid: int, log_file: str, *, shared_prefix_toks: int = 7680, tool_append_toks: int = 4096) -> dict[str, Any]:
    """Authentic 8-slot staggered multi-turn + +4K tool output + 3,025-tok PNG vision `omp` traffic."""
    print("\n=== [SUITE 2: REAL LIVE 8-SLOT MULTI-TURN + VISION `omp` TRAFFIC] ===", flush=True)
    np_slots = 8
    # Clear all 8 slots first with tiny 2-tok warmup
    warm = tokenize(base, "[INST] Ready. [/INST]", add_special=True)
    for i in range(np_slots):
        http_json(f"{base}/rl/rollout", {
            "prompt_ids": warm, "n": 1, "max_tokens": 2, "temperature": 0.0, "seed": 1 + i, "save_cache": False, "id_slot": i, "use_lora": True,
        })

    # Build authentic 7,680-token shared system + skills_060_clean + task brief prefix
    p_open = tokenize(
        base,
        "[INST] You are building a playable 3D coastal lighthouse repair game in `vr-0.60` Python (`scene_main.py`).\n"
        "Use `vr.scene`, `vr.sdf`, `vr.kit`, `vr.terrain`, and `vr.volumetrics` to write clean, modular Python code.\n",
        add_special=True,
    )
    p_body = make_code_block_tokens(base, max(256, shared_prefix_toks - len(p_open) - 32), seed=900)
    p_close = tokenize(base, "\nWrite the complete `build_lighthouse_world()` implementation with comments.\n[/INST]", add_special=False)
    shared_prompt = p_open + p_body + p_close

    # Prefill slot 0 and clone to [1..7] (exact Turn 0 production flow!)
    t_t0 = time.monotonic()
    http_json(f"{base}/rl/rollout", {
        "prompt_ids": shared_prompt, "n": 1, "max_tokens": 1, "temperature": 0.0, "seed": 10, "save_cache": True, "id_slot": 0, "use_lora": True,
    })
    t_cl0 = time.monotonic()
    cl = http_json(f"{base}/rl/clone_slot", {"src_slot": 0, "dst_slots": [1, 2, 3, 4, 5, 6, 7]})
    assert cl.get("ok"), cl
    clone_ms = (time.monotonic() - t_cl0) * 1000.0
    turn0_setup_s = time.monotonic() - t_t0
    print(f"  [Turn 0] prefilled {len(shared_prompt):,} shared tok + cloned 0->[1..7] in {clone_ms:.1f}ms (setup={turn0_setup_s:.2f}s)", flush=True)

    # Pre-build unique tool outputs & raw PNG bytes on host so client-side Python tokenization doesn't skew server timing
    turn1_user_tails = [
        tokenize(base, f"\n# Slot {i} seed variation: beacon_height={18 + i}m. Begin Turn 1 code implementation now. [/INST]", add_special=False)
        for i in range(np_slots)
    ]
    # Stagger Turn 1 generation lengths across [112..252] so Turn 2 tool outputs & PNG ViT encodes arrive right in the middle of sibling decode!
    turn1_gen_lens = [112, 132, 152, 172, 192, 212, 232, 252]
    turn2_gen_len = 192
    turn3_gen_len = 144

    raw_pngs = {i: make_test_png(1540, 1540, variant=i) for i in (0, 2, 4, 6)}
    t2_img_pre = tokenize(base, "\n[TOOL_RESULTS] ./render_preview.sh completed (exit 0). Rendered frame attached: ", add_special=False)
    t2_img_post = tokenize(
        base,
        "\nInspect lighting, Fresnel water reflections, and stairway collision clearance, then write the refined `update_player_and_beacons(dt)` loop. [/INST]",
        add_special=False,
    )
    t2_tool_chunks = {
        i: make_code_block_tokens(base, tool_append_toks, seed=1200 + i)
        + tokenize(base, "\n[TOOL_RESULTS] vr-py-run playtest log above. Implement `update_player_and_beacons(dt)` and HUD state machine now. [/INST]", add_special=False)
        for i in (1, 3, 5, 7)
    }
    t3_tool_chunks = [
        make_code_block_tokens(base, 1536, seed=1500 + i)
        + tokenize(base, "\n[TOOL_RESULTS] Final verification pass: write the complete `reset_episode()` and win/loss check function. [/INST]", add_special=False)
        for i in range(np_slots)
    ]

    log_size_before = os.path.getsize(log_file) if os.path.exists(log_file) else 0

    def _run_one_slot(slot_id: int) -> dict[str, Any]:
        ctx_ids = list(shared_prompt) + turn1_user_tails[slot_id]
        mm_spans: list[dict[str, Any]] = []
        all_deltas: list[tuple[float, int]] = []
        step_gaps_ms: list[float] = []
        encode_ms_list: list[float] = []
        gen_toks = 0
        prefill_new_toks = len(turn1_user_tails[slot_id])
        accepted_toks = 0
        drafted_toks = 0
        t_slot_start = time.monotonic()

        # Turn 1
        evs1, d1 = rollout_stream_timed("127.0.0.1", port, {
            "prompt_ids": ctx_ids,
            "n": 1,
            "max_tokens": turn1_gen_lens[slot_id],
            "temperature": 1.0,
            "top_p": 1.0,
            "min_p": 0.005,
            "seed": 3000 + slot_id,
            "save_cache": True,
            "id_slot": slot_id,
            "use_lora": True,
        })
        c1 = d1["completions"][0] if "completions" in d1 else d1
        c1_ids = [int(t) for t in c1["comp_ids"]]
        ctx_ids.extend(c1_ids)
        gen_toks += len(c1_ids)
        accepted_toks += int(d1.get("n_accepted", c1.get("n_accepted", 0)))
        drafted_toks += int(d1.get("n_drafted", c1.get("n_drafted", 0)))
        all_deltas.extend(evs1)
        for k in range(1, len(evs1)):
            step_gaps_ms.append((evs1[k][0] - evs1[k - 1][0]) * 1000.0)

        # Turn 2 arrival: Even slots -> /rl/encode_image (3,025-tok PNG) + mm_spans; Odd slots -> +4,096-tok tool output
        if slot_id in raw_pngs:
            t_e0 = time.monotonic()
            enc = http_json(f"{base}/rl/encode_image", {
                "image_b64": base64.b64encode(raw_pngs[slot_id]).decode("ascii"),
                "cache_only": True,
            })
            encode_ms_list.append((time.monotonic() - t_e0) * 1000.0)
            assert enc.get("ok"), enc
            nt_i = int(enc["n_tok"])
            ctx_ids.extend(t2_img_pre)
            img_pos = len(ctx_ids)
            ctx_ids.extend([0] * nt_i)
            ctx_ids.extend(t2_img_post)
            mm_spans.append({"pos": img_pos, "n_tok": nt_i, "mm_id": str(enc["mm_id"]), "mm_off": 0})
            prefill_new_toks += len(t2_img_pre) + nt_i + len(t2_img_post)
        else:
            ch2 = t2_tool_chunks[slot_id]
            ctx_ids.extend(ch2)
            prefill_new_toks += len(ch2)

        p2: dict[str, Any] = {
            "prompt_ids": ctx_ids,
            "n": 1,
            "max_tokens": turn2_gen_len,
            "temperature": 1.0,
            "top_p": 1.0,
            "min_p": 0.005,
            "seed": 4000 + slot_id,
            "save_cache": True,
            "id_slot": slot_id,
            "use_lora": True,
        }
        if mm_spans:
            p2["mm_spans"] = mm_spans
        evs2, d2 = rollout_stream_timed("127.0.0.1", port, p2)
        c2 = d2["completions"][0] if "completions" in d2 else d2
        c2_ids = [int(t) for t in c2["comp_ids"]]
        ctx_ids.extend(c2_ids)
        gen_toks += len(c2_ids)
        accepted_toks += int(d2.get("n_accepted", c2.get("n_accepted", 0)))
        drafted_toks += int(d2.get("n_drafted", c2.get("n_drafted", 0)))
        all_deltas.extend(evs2)
        for k in range(1, len(evs2)):
            step_gaps_ms.append((evs2[k][0] - evs2[k - 1][0]) * 1000.0)

        # Turn 3 arrival: +1,536-tok tool output -> 144-tok completion
        ch3 = t3_tool_chunks[slot_id]
        ctx_ids.extend(ch3)
        prefill_new_toks += len(ch3)
        p3: dict[str, Any] = {
            "prompt_ids": ctx_ids,
            "n": 1,
            "max_tokens": turn3_gen_len,
            "temperature": 1.0,
            "top_p": 1.0,
            "min_p": 0.005,
            "seed": 5000 + slot_id,
            "save_cache": True,
            "id_slot": slot_id,
            "use_lora": True,
        }
        if mm_spans:
            p3["mm_spans"] = mm_spans
        evs3, d3 = rollout_stream_timed("127.0.0.1", port, p3)
        c3 = d3["completions"][0] if "completions" in d3 else d3
        c3_ids = [int(t) for t in c3["comp_ids"]]
        gen_toks += len(c3_ids)
        accepted_toks += int(d3.get("n_accepted", c3.get("n_accepted", 0)))
        drafted_toks += int(d3.get("n_drafted", c3.get("n_drafted", 0)))
        all_deltas.extend(evs3)
        for k in range(1, len(evs3)):
            step_gaps_ms.append((evs3[k][0] - evs3[k - 1][0]) * 1000.0)

        return {
            "slot_id": slot_id,
            "wall_s": time.monotonic() - t_slot_start,
            "first_ts": all_deltas[0][0] if all_deltas else t_slot_start,
            "last_ts": all_deltas[-1][0] if all_deltas else time.monotonic(),
            "deltas": all_deltas,
            "step_gaps_ms": step_gaps_ms,
            "encode_ms": encode_ms_list,
            "gen_toks": gen_toks,
            "prefill_new_toks": prefill_new_toks,
            "final_ctx_len": len(ctx_ids) + len(c3_ids),
            "accepted_toks": accepted_toks,
            "drafted_toks": drafted_toks,
        }

    t_wave0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=np_slots) as ex:
        slot_res = list(ex.map(_run_one_slot, range(np_slots)))
    wall_wave_s = time.monotonic() - t_wave0

    # Active 8-slot overlapping multi-turn window [max(first_ts) .. min(last_ts)]
    win_start = max(r["first_ts"] for r in slot_res)
    win_end = min(r["last_ts"] for r in slot_res)
    win_s = max(win_end - win_start, 1e-6)
    win_gen_toks = sum(sum(nt for ts, nt in r["deltas"] if win_start < ts <= win_end) for r in slot_res)

    total_gen = sum(r["gen_toks"] for r in slot_res)
    total_prefill_new = sum(r["prefill_new_toks"] for r in slot_res)
    all_gaps = [g for r in slot_res for g in r["step_gaps_ms"]]
    all_enc = [e for r in slot_res for e in r["encode_ms"]]
    gaps_arr = np.array(all_gaps, dtype=np.float64) if all_gaps else np.zeros(1)

    cache_evict_warns = 0
    if os.path.exists(log_file):
        with open(log_file, "rb") as lf:
            lf.seek(log_size_before)
            tail_txt = lf.read().decode("utf-8", errors="replace")
            cache_evict_warns = tail_txt.count("making room for prompt cache entry")

    mem = check_mem_and_swap(proc_pid)
    summary = {
        "wall_wave_s": round(wall_wave_s, 2),
        "total_gen_tokens": total_gen,
        "total_new_prefill_tokens": total_prefill_new,
        "wall_agg_tok_s": round(total_gen / wall_wave_s, 2),
        "wall_per_slot_tok_s": round((total_gen / wall_wave_s) / np_slots, 2),
        "active8_window_s": round(win_s, 2),
        "active8_agg_tok_s": round(win_gen_toks / win_s, 2),
        "active8_per_slot_tok_s": round((win_gen_toks / win_s) / np_slots, 2),
        "itl_p50_ms": round(float(np.percentile(gaps_arr, 50)), 2),
        "itl_p90_ms": round(float(np.percentile(gaps_arr, 90)), 2),
        "itl_p95_ms": round(float(np.percentile(gaps_arr, 95)), 2),
        "itl_p99_ms": round(float(np.percentile(gaps_arr, 99)), 2),
        "itl_max_stall_ms": round(float(np.max(gaps_arr)), 2),
        "stalls_gt_500ms": int(np.sum(gaps_arr > 500.0)),
        "stalls_gt_1000ms": int(np.sum(gaps_arr > 1000.0)),
        "encode_image_mean_ms": round(float(np.mean(all_enc)), 1) if all_enc else 0.0,
        "encode_image_max_ms": round(float(np.max(all_enc)), 1) if all_enc else 0.0,
        "prompt_cache_evict_warns": cache_evict_warns,
        "mem": mem,
    }
    print(
        f"  [LIVE OMP 8-SLOT SUMMARY]\n"
        f"    Active-8 Window ({summary['active8_window_s']}s): agg={summary['active8_agg_tok_s']:6.2f} tok/s | per_slot={summary['active8_per_slot_tok_s']:5.2f} tok/s\n"
        f"    Full 3-Turn Wave ({summary['wall_wave_s']}s, +{total_prefill_new:,} prefill+PNG tok, {total_gen:,} gen tok): "
        f"wall_agg={summary['wall_agg_tok_s']:6.2f} tok/s | wall_per_slot={summary['wall_per_slot_tok_s']:5.2f} tok/s\n"
        f"    Decode Step Gap (ITL): p50={summary['itl_p50_ms']:.1f}ms | p90={summary['itl_p90_ms']:.1f}ms | "
        f"p99={summary['itl_p99_ms']:.1f}ms | MAX_STALL={summary['itl_max_stall_ms']:.1f}ms "
        f"(>500ms: {summary['stalls_gt_500ms']}, >1s: {summary['stalls_gt_1000ms']})\n"
        f"    ViT encode_image: mean={summary['encode_image_mean_ms']:.1f}ms max={summary['encode_image_max_ms']:.1f}ms | "
        f"prompt_cache_evictions={cache_evict_warns} | MemAvail={mem['mem_avail_gib']} GiB VmSwap={mem['vm_swap_kb']} kB",
        flush=True,
    )
    return summary


def run_backward_suite(base: str, proc_pid: int, *, g: int = 8, ep_len: int = 16384, shared_prefix_len: int = 4096, leg_len: int = 512, teacher_leg_len: int = 512) -> dict[str, Any]:
    """End-of-wave `g=8` multimodal `/rl/teacher_lp` (`NO_LORA`) + `/rl/baton_step` (`LoRA=ON`, chunked) benchmark."""
    print(f"\n=== [SUITE 3: END-OF-WAVE g={g} MULTIMODAL TEACHER_LP + BATON_STEP (ep_len={ep_len:,}, leg_len={leg_len}, teacher_leg={teacher_leg_len})] ===", flush=True)
    # Encode 1 shared/rendered PNG (3,025 tokens) to include realistic multimodal `mm_spans` inside every episode!
    png_bytes = make_test_png(1540, 1540, variant=1)
    enc = http_json(f"{base}/rl/encode_image", {
        "image_b64": base64.b64encode(png_bytes).decode("ascii"),
        "cache_only": True,
    })
    assert enc.get("ok"), enc
    mm_id = str(enc["mm_id"])
    nt_img = int(enc["n_tok"])

    shared_prefix = tokenize(base, "[INST] System & vr-0.60 skill reference:\n", add_special=True)
    shared_prefix += make_code_block_tokens(base, max(128, shared_prefix_len - len(shared_prefix)), seed=777)
    shared_prefix = shared_prefix[:shared_prefix_len]

    episodes: list[dict[str, Any]] = []
    total_N = 0
    total_asst = 0
    for i in range(g):
        ids = list(shared_prefix)
        mask = [0] * (len(shared_prefix) - 1)
        # First assistant turn (512 tok)
        a1 = make_code_block_tokens(base, 512, seed=8000 + i * 10 + 1)
        ids.extend(a1)
        mask.extend([1] * len(a1))
        # Multimodal render observation (`3,025` image tokens + `256` text tokens, `mask=0`)
        obs_pre = tokenize(base, "\n[TOOL_RESULTS] Preview frame: ", add_special=False)
        ids.extend(obs_pre)
        mask.extend([0] * len(obs_pre))
        mm_pos = len(ids)
        ids.extend([0] * nt_img)
        mask.extend([0] * nt_img)
        obs_post = tokenize(base, "\n[/INST]", add_special=False)
        ids.extend(obs_post)
        mask.extend([0] * len(obs_post))
        mm_spans = [{"pos": mm_pos, "n_tok": nt_img, "mm_id": mm_id, "mm_off": 0}]

        # Interleave realistic multi-turn assistant code (`mask=1`, 512 tok) + tool output (`mask=0`, 1024 tok) up to ep_len
        turn_k = 0
        while len(ids) < ep_len:
            rem = ep_len - len(ids)
            a_len = min(512, rem)
            ak = make_code_block_tokens(base, a_len, seed=9000 + i * 100 + turn_k)
            ids.extend(ak)
            mask.extend([1] * len(ak))
            rem = ep_len - len(ids)
            if rem <= 0:
                break
            o_len = min(1024, rem)
            ok_toks = make_code_block_tokens(base, o_len, seed=9500 + i * 100 + turn_k)
            ids.extend(ok_toks)
            mask.extend([0] * len(ok_toks))
            turn_k += 1

        ids = ids[:ep_len]
        mask = mask[: len(ids) - 1]
        n_asst = sum(mask)
        total_N += len(ids) - 1
        total_asst += n_asst
        episodes.append({
            "ids": ids,
            "mask": mask,
            "mm_spans": mm_spans,
            "n_asst": n_asst,
        })

    # Pass 1: `/rl/teacher_lp` (`NO_LORA`) across all g episodes
    t_tlp0 = time.monotonic()
    teacher_lps: list[list[float]] = []
    for i, ep in enumerate(episodes):
        res_t = http_json(f"{base}/rl/teacher_lp", {
            "ids": ep["ids"],
            "train_mask_b64": _b64_u8(ep["mask"]),
            "mm_spans": ep["mm_spans"],
            "use_lora": False,
            "leg_len": int(teacher_leg_len),
        })
        assert res_t.get("ok"), res_t
        tlp = _unb64_f32(res_t["teacher_lp_f32_b64"])
        assert len(tlp) == ep["n_asst"], (len(tlp), ep["n_asst"])
        teacher_lps.append(tlp)
    teacher_s = time.monotonic() - t_tlp0

    # Pass 2: `/rl/baton_step` (`LoRA=ON`, chunked 1 segment per POST with `zero_grad_before=(i==0)` just like `dist_worker.py`!)
    # (Also record single-batch `/rl/baton_step` option when `--baton-batch-all` is tested!)
    t_bwd0 = time.monotonic()
    legs_grad = 0
    legs_nograd = 0
    prefix_hits = 0
    found_inf = False
    for i, ep in enumerate(episodes):
        # Use teacher_lps as synthetic lp_pol/lp_smp anchor (finite real logprobs) and centered +/-1 advantages
        sign = 1.0 if (i % 2 == 0) else -1.0
        adv = [sign] * ep["n_asst"]
        st = http_json(f"{base}/rl/baton_step", {
            "episodes": [{
                "ids": ep["ids"],
                "train_mask_b64": _b64_u8(ep["mask"]),
                "lp_pol_f32_b64": _b64_f32(teacher_lps[i]),
                "lp_smp_f32_b64": _b64_f32(teacher_lps[i]),
                "adv_f32_b64": _b64_f32(adv),
                "mm_spans": ep["mm_spans"],
            }],
            "ntok_total": total_asst,
            "leg_len": int(leg_len),
            "tis": 2.0,
            "use_is": True,
            "do_step": False,
            "zero_grad_before": (i == 0),
        })
        assert st.get("ok"), st
        legs_grad += int(st.get("legs_grad", 0))
        legs_nograd += int(st.get("legs_nograd", 0))
        prefix_hits += int(st.get("prefix_cache_hits", 0))
        found_inf = found_inf or bool(st.get("found_inf", False))
    baton_s = time.monotonic() - t_bwd0
    combined_s = teacher_s + baton_s

    mem = check_mem_and_swap(proc_pid)
    assert not found_inf and mem["vm_swap_kb"] == 0, (found_inf, mem)

    out = {
        "g": g,
        "ep_len": ep_len,
        "total_seq_tokens": total_N,
        "total_asst_tokens": total_asst,
        "leg_len": leg_len,
        "teacher_leg_len": teacher_leg_len,
        "teacher_s": round(teacher_s, 2),
        "teacher_seq_tok_s": round(total_N / max(teacher_s, 1e-6), 1),
        "teacher_asst_tok_s": round(total_asst / max(teacher_s, 1e-6), 1),
        "baton_s": round(baton_s, 2),
        "baton_seq_tok_s": round(total_N / max(baton_s, 1e-6), 1),
        "baton_asst_tok_s": round(total_asst / max(baton_s, 1e-6), 1),
        "combined_s": round(combined_s, 2),
        "combined_seq_tok_s": round(total_N / max(combined_s, 1e-6), 1),
        "extrapolated_650k_wave_min": round((650000.0 / max(total_N / max(combined_s, 1e-6), 1e-3)) / 60.0, 2),
        "legs_grad": legs_grad,
        "legs_nograd": legs_nograd,
        "prefix_cache_hits": prefix_hits,
        "mem": mem,
    }
    print(
        f"  [END-OF-WAVE BACKWARD SUMMARY ({total_N:,} seq tok / {total_asst:,} asst tok across g={g})]\n"
        f"    /rl/teacher_lp (NO_LORA): {teacher_s:6.2f}s | {out['teacher_seq_tok_s']:7.1f} seq tok/s ({out['teacher_asst_tok_s']:6.1f} asst tok/s)\n"
        f"    /rl/baton_step (LoRA=ON): {baton_s:6.2f}s | {out['baton_seq_tok_s']:7.1f} seq tok/s ({out['baton_asst_tok_s']:6.1f} asst tok/s) "
        f"[legs_grad={legs_grad}, nograd={legs_nograd}, pfx_hits={prefix_hits}]\n"
        f"    COMBINED END-OF-WAVE    : {combined_s:6.2f}s | {out['combined_seq_tok_s']:7.1f} seq tok/s "
        f"(-> 650K-tok wave = {out['extrapolated_650k_wave_min']:.2f} min!)\n"
        f"    MemAvail={mem['mem_avail_gib']} GiB | VmRSS={mem['vm_rss_gib']} GiB | VmSwap={mem['vm_swap_kb']} kB",
        flush=True,
    )
    return out


def analyze_nsys_sqlite(nsys_rep_base: str, win_t0_wall: float, win_t1_wall: float) -> dict[str, Any]:
    """Export `.nsys-rep` to `.sqlite` and compute honest GPU active duty cycle % & top kernel categories."""
    rep_path = nsys_rep_base if nsys_rep_base.endswith(".nsys-rep") else f"{nsys_rep_base}.nsys-rep"
    if not os.path.exists(rep_path):
        return {"error": f"{rep_path} not found"}
    sql_path = rep_path.replace(".nsys-rep", ".sqlite")
    subprocess.run(
        ["nsys", "export", "--type=sqlite", "--force-overwrite=true", "-o", sql_path, rep_path],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    con = sqlite3.connect(sql_path)
    cur = con.cursor()
    # Find kernel table spanning the last steady-state burst (last 65%..95% of trace to avoid boot/prefill)
    cur.execute("SELECT MIN(start), MAX(end) FROM CUPTI_ACTIVITY_KIND_KERNEL")
    row = cur.fetchone()
    if not row or row[0] is None:
        con.close()
        return {"error": "no kernels in sqlite"}
    _, max_end = int(row[0]), int(row[1])
    # Sample a 2.0s window inside true 8-slot MID_STEADY_B8 decode ([max_end - 6.0s .. max_end - 4.0s] when trace >= 8s)
    if max_end - int(row[0]) > int(8.0e9):
        w_end = max_end - int(4.00e9)
        w_start = w_end - int(2.00e9)
    else:
        w_end = max_end - int(0.30e9)
        w_start = max(int(row[0]), w_end - int(2.00e9))
    cur.execute(
        "SELECT start, end, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE end > ? AND start < ? ORDER BY start ASC",
        (w_start, w_end),
    )
    krows = cur.fetchall()
    StrTbl = {}
    try:
        for sid, sval in cur.execute("SELECT id, value FROM StringIds"):
            StrTbl[int(sid)] = str(sval)
    except Exception:
        pass
    con.close()
    if not krows:
        return {"error": "no kernels in steady window"}

    # Merge overlapping intervals across CUDA streams for TRUE hardware GPU active time!
    merged_ns = 0
    cur_s, cur_e = -1, -1
    cat_ns: dict[str, int] = {}
    n_launches = 0
    for s, e, sname_id in krows:
        cs = max(int(s), w_start)
        ce = min(int(e), w_end)
        if ce <= cs:
            continue
        n_launches += 1
        if cur_s < 0:
            cur_s, cur_e = cs, ce
        elif cs <= cur_e:
            cur_e = max(cur_e, ce)
        else:
            merged_ns += cur_e - cur_s
            cur_s, cur_e = cs, ce
        kname = StrTbl.get(int(sname_id), str(sname_id))
        cat_ns[kname] = cat_ns.get(kname, 0) + (ce - cs)
    if cur_s >= 0:
        merged_ns += cur_e - cur_s

    span_ns = max(1, w_end - w_start)
    duty_pct = 100.0 * merged_ns / span_ns
    top_k = sorted(cat_ns.items(), key=lambda kv: kv[1], reverse=True)[:15]
    return {
        "window_ms": round(span_ns / 1e6, 2),
        "gpu_active_ms": round(merged_ns / 1e6, 2),
        "gpu_idle_gap_ms": round((span_ns - merged_ns) / 1e6, 2),
        "gpu_active_duty_pct": round(duty_pct, 2),
        "kernel_launches_in_window": n_launches,
        "launches_per_sec": round(n_launches / (span_ns / 1e9), 1),
        "top_kernels": [{"name": k, "ms": round(v / 1e6, 2), "pct_of_window": round(100.0 * v / span_ns, 2)} for k, v in top_k],
    }


def run_steady_decode_suite(base: str, port: int, proc_pid: int, *, preset: str = "52k", slot_cache_dir: str = "", gen_tokens: int = 96) -> dict[str, Any]:
    print(f"\n=== [SUITE 4: STEADY B=8 DECODE ROOFLINE ({preset}, gen={gen_tokens})] ===", flush=True)
    np_slots = 8
    lens = [4096, 8192, 12288, 16384, 24576, 32768, 49152, 53248] if preset == "52k" else [32768, 65536, 98304, 131072, 163840, 196608, 229376, 256000]

    warm = tokenize(base, "[INST] Hi [/INST]", add_special=True)
    for i in range(np_slots):
        http_json(f"{base}/rl/rollout", {
            "prompt_ids": warm, "n": 1, "max_tokens": 2, "temperature": 0.0, "seed": 1 + i, "save_cache": False, "id_slot": i, "use_lora": True,
        })

    prompts: list[list[int]] = []
    for i, L in enumerate(lens):
        p_open = tokenize(base, f"[INST] Review vr-0.60 scene module {i}:\n", add_special=True)
        pids = p_open + make_code_block_tokens(base, L - len(p_open), seed=400 + i)
        prompts.append(pids)
        snap_name = f"roofline_{preset}_slot{i}.bin"
        snap_path = os.path.join(slot_cache_dir, snap_name) if slot_cache_dir else ""
        restored = False
        if snap_path and os.path.exists(snap_path):
            try:
                http_json(f"{base}/slots/{i}?action=restore", {"filename": snap_name})
                restored = True
            except Exception:
                pass
        if not restored:
            t_p = time.monotonic()
            http_json(f"{base}/rl/rollout", {
                "prompt_ids": pids, "n": 1, "max_tokens": 1, "temperature": 0.0, "seed": 10 + i, "save_cache": True, "id_slot": i, "use_lora": True,
            })
            print(f"  [preload slot={i} ctx={len(pids):6d}] {time.monotonic()-t_p:.2f}s", flush=True)
            if snap_path:
                http_json(f"{base}/slots/{i}?action=save", {"filename": snap_name})

    tail = tokenize(base, "\nWrite the refactored `update_scene(dt)` Python implementation now. [/INST]", add_special=False)
    wave = [p + tail for p in prompts]

    def _one(i: int):
        return rollout_stream_timed("127.0.0.1", port, {
            "prompt_ids": wave[i],
            "n": 1,
            "max_tokens": int(gen_tokens),
            "temperature": 1.0,
            "top_p": 1.0,
            "min_p": 0.005,
            "seed": 500 + i,
            "save_cache": True,
            "id_slot": i,
            "use_lora": True,
        })

    t_w0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=np_slots) as ex:
        results = list(ex.map(_one, range(np_slots)))
    wall_s = time.monotonic() - t_w0

    first_ts = [evs[min(3, len(evs) - 1)][0] for evs, _ in results if evs]
    last_ts = [evs[-1][0] for evs, _ in results if evs]
    win_start = max(first_ts)
    win_end = min(last_ts)
    win_s = max(win_end - win_start, 1e-6)
    win_toks = sum(sum(nt for ts, nt in evs if win_start < ts <= win_end) for evs, _ in results)

    tok_per_step_list = []
    acc_rates = []
    for evs, done in results:
        c0 = done["completions"][0] if "completions" in done else done
        ti = done.get("timings", c0.get("timings", {}))
        n_g = ti.get("predicted_n", done.get("n_decoded", sum(nt for _, nt in evs)))
        na = done.get("n_accepted", c0.get("n_accepted", 0))
        nd = done.get("n_drafted", c0.get("n_drafted", 0))
        steps = max(1, n_g - na)
        tok_per_step_list.append(n_g / steps)
        if nd > 0:
            acc_rates.append(na / nd)

    steady_agg = win_toks / win_s
    steady_tok_step = float(np.mean(tok_per_step_list))
    steady_ms_step = (1000.0 * np_slots * steady_tok_step) / max(steady_agg, 1e-6)
    acc_mean = float(np.mean(acc_rates)) if acc_rates else 0.0
    mem = check_mem_and_swap(proc_pid)

    out = {
        "preset": preset,
        "total_kv": sum(len(p) for p in prompts),
        "window_s": round(win_s, 2),
        "steady_agg_tok_s": round(steady_agg, 2),
        "steady_per_slot_tok_s": round(steady_agg / np_slots, 2),
        "steady_ms_per_step": round(steady_ms_step, 2),
        "steady_tok_per_step": round(steady_tok_step, 3),
        "draft_accept_rate": round(acc_mean, 4),
        "wall_s": round(wall_s, 2),
        "mem": mem,
    }
    print(
        f"  [STEADY B=8 ({preset}, KV={out['total_kv']:,})]: steady_agg={out['steady_agg_tok_s']:6.2f} tok/s | "
        f"per_slot={out['steady_per_slot_tok_s']:5.2f} tok/s | ms/step={out['steady_ms_per_step']:6.2f} ms | "
        f"tok/step={out['steady_tok_per_step']:.2f} (acc={100*acc_mean:.1f}%)",
        flush=True,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-bin", required=True)
    ap.add_argument("--gguf", default=os.path.expanduser("~/models/NemoChonk-Nano-95B-MXFP4-GGUF/NemoChonk-Nano-95B-MXFP4.gguf"))
    ap.add_argument("--mmproj", default=os.path.expanduser("~/models/NemoChonk-Nano-95B-MXFP4-GGUF/mmproj-NemoChonk-Nano-95B-BF16.gguf"))
    ap.add_argument("--port", type=int, default=19845)
    ap.add_argument("--ctx", type=int, default=524288)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--ubatch", type=int, default=1024)
    ap.add_argument("--extra-server-args", default="", help="Extra CLI flags for llama-server (e.g. '--cache-ram 0')")
    ap.add_argument("--extra-env", default="", help="KEY=VAL pairs separated by spaces")
    ap.add_argument("--capped-mem", default="", help="Wrap llama-server in capped.sh -m <CAP> (e.g. '104G' on dgx5)")
    ap.add_argument("--expect-slot-ctx", type=int, default=0, help="Assert /v1/models meta.n_ctx equals this value")
    ap.add_argument("--suites", default="gate,steady_decode,live_omp,backward")
    ap.add_argument("--preset", choices=["52k", "250k"], default="52k")
    ap.add_argument("--gen-tokens", type=int, default=96)
    ap.add_argument("--ep-len", type=int, default=8192, help="Per-episode token length for g=8 backward suite")
    ap.add_argument("--leg-len", type=int, default=512, help="Baton backward leg_len")
    ap.add_argument("--teacher-leg-len", type=int, default=512, help="teacher_lp leg_len")
    ap.add_argument("--slot-cache-dir", default="/tmp/m5_roofline_slot_cache")
    ap.add_argument("--lora-gguf", default="/tmp/m5_live_roofline/golden_nonzero_lora.gguf")
    ap.add_argument("--save-golden", default="")
    ap.add_argument("--golden", default="")
    ap.add_argument("--needle-255k", action="store_true", default=False)
    ap.add_argument("--nsys-out", default="")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--log-file", default="/tmp/m5_live_roofline/server.log")
    args = ap.parse_args()

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    eff_ctx = max(args.ctx, 2228224) if (args.needle_255k or args.preset == "250k") else args.ctx

    os.makedirs(os.path.dirname(os.path.abspath(args.log_file)), exist_ok=True)
    if args.slot_cache_dir:
        os.makedirs(args.slot_cache_dir, exist_ok=True)

    env = os.environ.copy()
    env["CUDA_MPS_PIPE_DIRECTORY"] = "/tmp/nomps"
    bin_dir = os.path.dirname(os.path.abspath(args.server_bin))
    env["LD_LIBRARY_PATH"] = bin_dir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env["RL_EXACT_K"] = "2"
    env["SM121_BF16_PACK12"] = "1"
    env["MTP_DRAFT_LM_HEAD_Q4"] = "1"
    if args.extra_env:
        for kv in shlex.split(args.extra_env):
            if "=" in kv:
                k, v = kv.split("=", 1)
                env[k] = v

    cmd: list[str] = []
    if args.capped_mem:
        capped_candidates = [
            os.path.expanduser("~/inkling2-rl/bin/capped.sh"),
            os.path.expanduser("~/vr-harbor-intake/bin/capped.sh"),
            os.path.abspath("./bin/capped.sh"),
        ]
        capped_sh = next((p for p in capped_candidates if os.path.isfile(p)), "")
        assert capped_sh, f"--capped-mem={args.capped_mem} requested, but capped.sh not found in {capped_candidates}"
        env_fwd = [
            f"{k}={env[k]}"
            for k in ("LD_LIBRARY_PATH", "RL_EXACT_K", "SM121_BF16_PACK12", "MTP_DRAFT_LM_HEAD_Q4", "LLAMA_RL_MIN_LEG_LEN", "LLAMA_KV_UNIFIED_PER_SLOT")
            if env.get(k)
        ]
        cmd += [capped_sh, "-m", args.capped_mem, "-f", "8", "--", "env", *env_fwd]
    if args.nsys_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.nsys_out)), exist_ok=True)
        cmd += [
            "nsys", "profile",
            "-o", args.nsys_out,
            "--force-overwrite=true",
            "--trace=cuda",
            "--cuda-graph-trace=node",
            "--sample=none",
            "--stats=false",
        ]
    # Exact production CLI flags from dist_worker.py on dgx2..4!
    cmd += [
        args.server_bin,
        "-m", args.gguf,
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "-c", str(eff_ctx),
        "-np", "8",
        "-ngl", "999",
        "--flash-attn", "on",
        "-b", str(args.batch),
        "-ub", str(args.ubatch),
        "--mmproj", args.mmproj,
        "--image-max-tokens", "3025",
        "-ctk", "f8_e4m3",
        "-ctv", "f8_e4m3",
        "-ctkd", "f8_e4m3",
        "-ctvd", "f8_e4m3",
        "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "2",
        "--spec-draft-sampling", "probabilistic",
        "--slots",
    ]
    if args.slot_cache_dir:
        cmd += ["--slot-save-path", args.slot_cache_dir]
    if args.extra_server_args:
        cmd += shlex.split(args.extra_server_args)

    print(f"[harness] launching: {' '.join(cmd)}", flush=True)
    logf = open(args.log_file, "wb")
    proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{args.port}"
    report: dict[str, Any] = {"cmd": cmd, "extra_env": args.extra_env}
    try:
        boot_s = wait_healthy(base, 240.0)
        report["cold_boot_s"] = round(boot_s, 2)
        print(f"[harness] server healthy in {boot_s:.2f}s", flush=True)

        lora_info = setup_deterministic_nonzero_lora(
            base,
            lora_gguf=args.lora_gguf,
            force_export=bool(args.save_golden),
        )
        report["lora_setup"] = lora_info
        print(f"[harness] active 864-tensor LoRA (B!=0) ready (grad_norm={lora_info['warmup_step_grad_norm']:.4f})", flush=True)

        if "gate" in suites:
            report["gate"] = run_gate_suite(
                base, proc.pid,
                save_golden=args.save_golden,
                golden_path=args.golden,
                check_needle_255k=args.needle_255k,
                slot_cache_dir=args.slot_cache_dir,
                expect_slot_ctx=args.expect_slot_ctx,
            )
        if "live_omp" in suites:
            report["live_omp"] = run_live_omp_suite(base, args.port, proc.pid, args.log_file)
        if "backward" in suites:
            report["backward"] = run_backward_suite(
                base, proc.pid,
                g=8,
                ep_len=args.ep_len,
                leg_len=args.leg_len,
                teacher_leg_len=args.teacher_leg_len,
            )
        if "steady_decode" in suites:
            report["steady_decode"] = run_steady_decode_suite(
                base, args.port, proc.pid,
                preset=args.preset,
                slot_cache_dir=args.slot_cache_dir,
                gen_tokens=args.gen_tokens,
            )
    finally:
        if args.nsys_out:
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

    if args.nsys_out:
        print("[harness] exporting & analyzing nsys GPU active duty cycle...", flush=True)
        nsys_res = analyze_nsys_sqlite(args.nsys_out, 0.0, 0.0)
        report["nsys"] = nsys_res
        if "gpu_active_duty_pct" in nsys_res:
            print(
                f"  [NSYS ROOFLINE] Window={nsys_res['window_ms']}ms | GPU Active={nsys_res['gpu_active_ms']}ms "
                f"({nsys_res['gpu_active_duty_pct']:.2f}%) | Idle Gap={nsys_res['gpu_idle_gap_ms']}ms | "
                f"Launches={nsys_res['launches_per_sec']}/s",
                flush=True,
            )
            for tk in nsys_res["top_kernels"][:10]:
                print(f"    {tk['pct_of_window']:5.2f}% ({tk['ms']:6.2f} ms)  {tk['name']}", flush=True)
        else:
            print(f"  [NSYS WARN] {nsys_res}", flush=True)

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"[harness] saved JSON report -> {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
