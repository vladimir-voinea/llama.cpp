#!/usr/bin/env python3
"""
Honest Track 3 Production Benchmark for Mistral 5 Nano (NemoChonk-Nano-95B-MXFP4):
  - Preset `52k` : B=8 mixed [4K, 8K, 12K, 16K, 24K, 32K, 48K, 52K] (200.7K live KV, -c 524288)
  - Preset `250k`: B=8 mixed [32K, 64K, 96K, 128K, 160K, 192K, 224K, 250K] (~1.15M live KV, -c 2228224)
  - Preset `250k_b16`: B=16 mixed [16K..128K] (~1.15M live KV, -c 2228224)

Uses SSE streaming on POST /rl/rollout so we measure BOTH:
  1. True 8-slot overlapping steady-state window [max(first_delta_t) .. min(last_delta_t)]:
     exact steady_agg tok/s, steady_ms/step, steady_tok/step, per_slot_steady tok/s
  2. Full wave wall_agg tok/s, incremental +2K/+8K prefill tok/s, VmRSS / VmSwap / MemAvailable
  3. Optional slot-save/restore cache (--slot-cache-dir) so repeated hillclimb iterations
     restore 1.15M KV in seconds instead of 20-minute cold prefills!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import http.client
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


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 1800.0) -> Any:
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


def make_nonrepeating_haystack(base: str, target_tokens: int, seed: int, needle: str | None = None) -> list[int]:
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
    tag_prefix = tokenize(base, " [REC-", add_special=False)
    tag_suffix = tokenize(base, "]", add_special=False)
    digit_toks = [tokenize(base, str(d), add_special=False) for d in range(10)]

    prefix = tokenize(base, "[INST] Analyze the archival engineering logs below and write a detailed structured report on all anomalies and kernel scheduling bottlenecks.\n", add_special=True)
    suffix = tokenize(
        base,
        "\nProvide a thorough technical synthesis with numbered findings, memory-bandwidth calculations, and exact calibration codes if present. [/INST]",
        add_special=False,
    )
    needle_toks = tokenize(base, f"\nCRITICAL RECORD: Calibration code is {needle}.\n", add_special=False) if needle else []

    body_budget = max(64, target_tokens - len(prefix) - len(suffix) - len(needle_toks))
    needle_pos = int(body_budget * 0.45) if needle else -1
    body: list[int] = []
    rec_id = seed * 1000000 + 1
    inserted = False
    while len(body) < body_budget:
        if needle and not inserted and len(body) >= needle_pos:
            body.extend(needle_toks)
            inserted = True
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


def make_vr_code_transcript(base: str, target_tokens: int, seed: int, needle: str | None = None) -> list[int]:
    """Authentic Track 3 multi-turn vr-0.60 Python/SDF scene-building & editing transcript."""
    rng = random.Random(seed)
    scenes = [
        ("lighthouse_cliff", "Coastal Basalt Lighthouse at Dusk", "basalt_column_cluster", "lantern_gallery_lamp"),
        ("alpine_observatory", "Snowbound Alpine Dome Observatory", "granite_ridge_sdf", "telescope_slit_glow"),
        ("harbor_drydock", "Foggy Victorian Iron Drydock", "riveted_hull_ribs", "sodium_crane_flood"),
        ("canyon_viaduct", "Masonry Stone Viaduct at Golden Hour", "arched_pier_course", "rail_signal_beacon"),
        ("botanical_glasshouse", "Wrought-Iron Victorian Conservatory", "ribbed_glass_vault", "warm_pathway_bollards"),
        ("fjord_boathouse", "Weathered Timber Fjord Boathouse", "tarred_plank_siding", "pier_oil_lantern"),
        ("clocktower_square", "Rain-Slicked Cobblestone Clocktower", "limestone_buttress", "dial_backlit_amber"),
        ("basalt_sea_arch", "Stormy Basalt Sea Arch & Keep", "columnar_sea_stack", "watchtower_brazier"),
    ]
    mod_name, title, geo_fn, light_fn = scenes[seed % len(scenes)]

    # Build a rich, authentic vr-0.60 Python scene file that will appear at the end of the prompt
    # (so the model is actively refactoring/extending real vr.scene / vr.sdf / vr.kit code!)
    active_code = f'''# File: {mod_name}/scene_main.py
import math
import vr
from vr import scene, sdf, kit, terrain, volumetrics

SCENE_TITLE = "{title}"
CALIBRATION_TAG = "{needle or f'SCENE-{seed:04d}-VR60'}"

def build_materials(palette_warmth: float = 1.0):
    wet_rock = scene.Material.rock(
        color=(0.14, 0.15, 0.17),
        roughness=0.22,
        wetness=0.78,
        moss_amount=0.18,
        scale=2.4,
    )
    weathered_masonry = scene.Material.brick(
        color=(0.48, 0.44, 0.39),
        mortar_color=(0.24, 0.23, 0.21),
        roughness=0.76,
        wear=0.42,
        scale=1.6,
    )
    aged_timber = scene.Material.planks(
        color=(0.26, 0.18, 0.12),
        roughness=0.68,
        grain_contrast=0.45,
        weathering=0.55,
    )
    dark_iron = scene.Material.metal(
        color=(0.11, 0.12, 0.14),
        metallic=0.92,
        roughness=0.38,
        rust=0.24,
    )
    warm_glass = scene.Material.glass(
        color=(1.0, 0.84, 0.56),
        emission=(4.8 * palette_warmth, 2.9 * palette_warmth, 1.1 * palette_warmth),
        roughness=0.08,
    )
    return {{
        "wet_rock": wet_rock,
        "masonry": weathered_masonry,
        "timber": aged_timber,
        "iron": dark_iron,
        "glass": warm_glass,
    }}

def {geo_fn}(root: scene.Group, mats: dict, seed_offset: int = {seed}):
    """Construct multi-scale geological formation using vr.sdf boolean & domain warp."""
    field = sdf.box(size=(18.0, 12.0, 14.0))
    for idx in range(14):
        angle = (idx / 14.0) * math.tau + seed_offset * 0.13
        rad = 6.5 + (idx % 3) * 2.1
        h = 7.0 + (idx % 5) * 2.4
        col = sdf.hex_prism(radius=1.15 + 0.18 * (idx % 2), height=h)
        col = sdf.translate(col, (math.cos(angle) * rad, h * 0.5 - 2.0, math.sin(angle) * rad))
        field = sdf.smooth_union(field, col, k=0.42)
    field = sdf.displace_fbm(field, freq=0.45, amp=0.38, octaves=4)
    mesh = sdf.mesh(field, bounds=((-22, -4, -22), (22, 18, 22)), voxel_size=0.18)
    node = root.add_mesh(mesh, material=mats["wet_rock"], name="{geo_fn}_primary")
    return node

def build_stone_stairway(root: scene.Group, mats: dict, n_steps: int = 28):
    steps_group = root.add_group("stone_stairway")
    for s in range(n_steps):
        t = s / max(1, n_steps - 1)
        x = -9.5 + t * 8.2
        y = 1.2 + t * 6.8
        z = 4.6 - math.sin(t * math.pi * 0.65) * 3.1
        step = kit.stone_slab(width=2.1, height=0.26, depth=0.48, bevel=0.03, wear=0.35)
        steps_group.add(step, pos=(x, y, z), rot_y=0.32 * t, material=mats["masonry"])
    return steps_group

def {light_fn}(world: scene.Scene, mats: dict, intensity: float = 185.0):
    lamp_pos = (0.0, 19.4, 0.0)
    world.add_point_light(pos=lamp_pos, color=(1.0, 0.72, 0.36), intensity=intensity, radius=0.45)
    world.add_spot_light(
        pos=lamp_pos,
        target=(28.0, 4.5, -18.0),
        color=(1.0, 0.82, 0.52),
        intensity=intensity * 3.4,
        inner_angle=8.0,
        outer_angle=22.0,
    )
    world.set_fog(volumetrics.Fog(density=0.014, height_falloff=0.08, anisotropy=0.68, scatter_tint=(0.42, 0.54, 0.72)))
    return lamp_pos
'''

    # Gather real source excerpts from ~/sovereign-llama-cpp for deep repo history (unique per-turn context)
    repo_chunks: list[str] = []
    for root_dir in (os.path.expanduser("~/sovereign-llama-cpp/scripts"), os.path.expanduser("~/sovereign-llama-cpp/common")):
        if os.path.isdir(root_dir):
            for fn in sorted(os.listdir(root_dir)):
                if fn.endswith((".py", ".h", ".cpp")):
                    p = os.path.join(root_dir, fn)
                    try:
                        with open(p, "r", errors="ignore") as f:
                            txt = f.read(18000)
                        if len(txt) > 800:
                            repo_chunks.append(f"\n// === FILE: {fn} ===\n" + txt)
                    except Exception:
                        pass
                if len(repo_chunks) >= 24:
                    break

    if not repo_chunks:
        repo_chunks = [active_code]

    prefix = tokenize(
        base,
        f"[INST] You are an expert `vr-0.60` Python 3D graphics engineer working in the `{mod_name}` workspace ({title}).\n"
        f"Below are the previous multi-turn file reads, `vr-play` QA logs, and reference modules from this session.\n",
        add_special=True,
    )
    active_toks = tokenize(base, "\n=== CURRENT ACTIVE FILE (read via @@:open) ===\n" + active_code, add_special=False)
    suffix = tokenize(
        base,
        f"\nTASK: Refactor `{mod_name}/scene_main.py` cleanly. Provide the complete updated `build_materials`, "
        f"`{geo_fn}`, `build_stone_stairway` (adding wrought-iron handrail posts + horizontal rail bars using `mats[\"iron\"]`), "
        f"and `{light_fn}` (adding warm dusk volumetric contrast and Fresnel water reflections), preserving `CALIBRATION_TAG` and all function signatures.",
        add_special=False,
    )
    needle_toks = tokenize(base, f"\n# CRITICAL SESSION NOTE: Calibration code is {needle}.\n", add_special=False) if needle else []

    chunk_toks = [tokenize(base, c, add_special=False) for c in repo_chunks]
    turn_hdr_toks = [tokenize(base, f"\n# --- Turn {t} workspace snapshot ({mod_name}) ---\n", add_special=False) for t in range(1, 48)]
    body_budget = max(128, target_tokens - len(prefix) - len(active_toks) - len(suffix) - len(needle_toks))
    needle_pos = int(body_budget * 0.45) if needle else -1

    body: list[int] = []
    turn_idx = 0
    inserted = False
    while len(body) < body_budget:
        if needle and not inserted and len(body) >= needle_pos:
            body.extend(needle_toks)
            inserted = True
        body.extend(turn_hdr_toks[turn_idx % len(turn_hdr_toks)])
        ch = chunk_toks[(seed + turn_idx) % len(chunk_toks)]
        # Take a deterministic slice so each turn adds diverse code lines
        off = rng.randrange(0, max(1, len(ch) // 2))
        body.extend(ch[off:off + 2048])
        turn_idx += 1
    body = body[:body_budget]
    if needle and not inserted:
        mid = len(body) // 2
        body = body[:mid] + needle_toks + body[mid:body_budget - len(needle_toks)]
    return prefix + body + active_toks + suffix


def make_tool_append(base: str, n_new_tokens: int, seed: int) -> list[int]:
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


def rollout_stream_timed(host: str, port: int, payload: dict[str, Any]) -> tuple[list[tuple[float, int]], dict[str, Any]]:
    """Run POST /rl/rollout with stream=True and record (monotonic_ts, n_toks_in_step) per delta."""
    conn = http.client.HTTPConnection(host, port, timeout=1800.0)
    body = json.dumps({**payload, "stream": True}).encode("utf-8")
    conn.request("POST", "/rl/rollout", body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    assert resp.status == 200, f"HTTP {resp.status}: {resp.read().decode('utf-8', 'replace')[:300]}"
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
            if line.startswith("data: "):
                ev = json.loads(line[6:])
                et = ev.get("type")
                if et == "delta":
                    events.append((time.monotonic(), len(ev.get("token_ids", []))))
                elif et == "done":
                    done_ev = ev
                    break
                elif et == "error":
                    raise RuntimeError(f"SSE error: {ev}")
    finally:
        conn.close()
    return events, done_ev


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-bin", default=os.path.expanduser("~/sovereign-llama-cpp/build/bin/llama-server"))
    ap.add_argument("--gguf", default=os.path.expanduser("~/models/NemoChonk-Nano-95B-MXFP4-GGUF/NemoChonk-Nano-95B-MXFP4.gguf"))
    ap.add_argument("--port", type=int, default=19840)
    ap.add_argument("--preset", choices=["52k", "250k", "250k_b16"], default="52k")
    ap.add_argument("--workload", choices=["haystack", "vr_code"], default="haystack")
    ap.add_argument("--kv-unified", action="store_true", default=False)
    ap.add_argument("--ctx", type=int, default=0, help="Override total -c (0 = preset default)")
    ap.add_argument("--ubatch", type=int, default=512)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--mtp-k", type=int, default=2)
    ap.add_argument("--min-n-rs-seq", type=int, default=0, help="Set LLAMA_MIN_N_RS_SEQ so one slot cache works across mtp_k=0..N")
    ap.add_argument("--spec-type", default="draft-mtp")
    ap.add_argument("--draft-model", default="", help="External draft GGUF (-md), e.g. DFlash2")
    ap.add_argument("--spec-probabilistic", action="store_true", default=False)
    ap.add_argument("--draft-kv-fp8", action="store_true", default=False)
    ap.add_argument("--ngram-max", type=int, default=8)
    ap.add_argument("--ngram-min", type=int, default=3)
    ap.add_argument("--ngram-match", type=int, default=6)
    ap.add_argument("--ngram-simple-n", type=int, default=4)
    ap.add_argument("--ngram-simple-m", type=int, default=4)
    ap.add_argument("--rl-exact-k", type=int, default=2)
    ap.add_argument("--lora", action="store_true", default=True)
    ap.add_argument("--no-lora", dest="lora", action="store_false")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--temps", default="", help="Comma-separated list of temps to evaluate sequentially on the warm KV cache (e.g. '1.0,0.7,0.0')")
    ap.add_argument("--check-needle", action="store_true", default=False, help="Verify exact ORBIT-* needle retrieval on the longest slot")
    ap.add_argument("--top-p", type=float, default=-1.0)
    ap.add_argument("--min-p", type=float, default=-1.0)
    ap.add_argument("--gen-tokens", type=int, default=128)
    ap.add_argument("--slot-cache-dir", default="", help="Persist/restore slot KV snapshots here to skip 20m prefill")
    ap.add_argument("--nsys-out", default="")
    ap.add_argument("--log-file", default="/tmp/m5_b8/server.log")
    ap.add_argument("--skip-incr", action="store_true", default=False)
    args = ap.parse_args()

    if args.preset == "52k":
        lens = [4096, 8192, 12288, 16384, 24576, 32768, 49152, 53248]
        default_ctx = 524288
        np_slots = 8
    elif args.preset == "250k":
        lens = [32768, 65536, 98304, 131072, 163840, 196608, 229376, 256000]
        default_ctx = 2228224
        np_slots = 8
    else:
        lens = [16384, 24576, 32768, 40960, 49152, 57344, 65536, 73728,
                81920, 90112, 98304, 106496, 114688, 122880, 126976, 131072]
        default_ctx = 2228224
        np_slots = 16

    ctx = args.ctx if args.ctx > 0 else default_ctx
    os.makedirs(os.path.dirname(args.log_file), exist_ok=True)
    if args.slot_cache_dir:
        os.makedirs(args.slot_cache_dir, exist_ok=True)

    env = os.environ.copy()
    env["CUDA_MPS_PIPE_DIRECTORY"] = "/tmp/nomps"
    bin_dir = os.path.dirname(os.path.abspath(args.server_bin))
    env["LD_LIBRARY_PATH"] = bin_dir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env["RL_EXACT_K"] = str(args.rl_exact_k)
    env["SM121_BF16_PACK12"] = "1"
    env["MTP_DRAFT_LM_HEAD_Q4"] = "1"
    if args.min_n_rs_seq > 0:
        env["LLAMA_MIN_N_RS_SEQ"] = str(args.min_n_rs_seq)

    cmd: list[str] = []
    if args.nsys_out:
        cmd += [
            "nsys", "profile",
            "-o", args.nsys_out,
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
        "-np", str(np_slots),
        "-c", str(ctx),
        "-ctk", "f8_e4m3",
        "-ctv", "f8_e4m3",
        "-b", str(args.batch),
        "-ub", str(args.ubatch),
        "--slots",
    ]
    if args.kv_unified:
        cmd += ["--kv-unified", "--kv-unified-per-slot", str(min(ctx, 278528))]
    if args.slot_cache_dir:
        cmd += ["--slot-save-path", args.slot_cache_dir]
    if args.mtp_k > 0 or args.spec_type != "draft-mtp":
        cmd += ["--spec-type", args.spec_type]
        if args.draft_model:
            cmd += ["-md", args.draft_model, "-ngld", "999"]
        if ("draft-mtp" in args.spec_type or "draft-dflash" in args.spec_type or args.draft_model) and args.mtp_k > 0:
            cmd += ["--spec-draft-n-max", str(args.mtp_k), "--spec-draft-p-min", "0.0"]
        if args.spec_probabilistic:
            cmd += ["--spec-draft-sampling", "probabilistic"]
        if args.draft_kv_fp8:
            cmd += ["-ctkd", "f8_e4m3", "-ctvd", "f8_e4m3"]
        elif args.draft_model:
            cmd += ["-ctkd", "f16", "-ctvd", "f16"]
        if "ngram-mod" in args.spec_type:
            cmd += ["--spec-ngram-mod-n-match", str(args.ngram_match), "--spec-ngram-mod-n-min", str(args.ngram_min), "--spec-ngram-mod-n-max", str(args.ngram_max)]
        if "ngram-simple" in args.spec_type:
            cmd += ["--spec-ngram-simple-size-n", str(args.ngram_simple_n), "--spec-ngram-simple-size-m", str(args.ngram_simple_m)]

    print(f"[b8_bench] preset={args.preset} workload={args.workload} B={np_slots} total_kv={sum(lens):,} kv_unified={args.kv_unified} ctx={ctx} ub={args.ubatch} spec={args.spec_type} mtp={args.mtp_k} prob={args.spec_probabilistic} rs_min={args.min_n_rs_seq} ek={args.rl_exact_k} lora={args.lora} temp={args.temp}", flush=True)
    logf = open(args.log_file, "wb")
    proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{args.port}"
    try:
        boot_s = wait_healthy(base, 240.0)
        print(f"[b8_bench] healthy in {boot_s:.1f}s", flush=True)
        if args.lora:
            lr = http_json(f"{base}/rl/lora/init", {
                "r_att": 32, "r_ffn": 32, "r_exp": 4, "alpha": 32.0, "seed": 42, "scale": 1.0, "dtype": "f16",
            })
            assert lr.get("ok"), lr
            print(f"[b8_bench] LoRA init ok ({lr['n_tensors']} tensors, {lr['vram_mib']:.1f} MiB)", flush=True)

        # Warmup 2 tokens on EVERY slot with active LoRA so slot.lora matches before action=restore!
        warm = tokenize(base, "[INST] Hi [/INST]", add_special=True)
        for i in range(np_slots):
            run_rollout(base, warm, max_tokens=2, temperature=0.0, seed=1 + i, id_slot=i, save_cache=False, use_lora=args.lora)

        # Build / restore all B slots
        prompts: list[list[int]] = []
        t_pre0 = time.monotonic()
        for i, L in enumerate(lens):
            needle = f"ORBIT-{4000+i}-SIGMA" if i == len(lens) - 1 else None
            if args.workload == "vr_code":
                pids = make_vr_code_transcript(base, L, seed=400 + i, needle=needle)
            else:
                pids = make_nonrepeating_haystack(base, L, seed=400 + i, needle=needle)
            prompts.append(pids)
            if args.workload == "haystack" and args.min_n_rs_seq == 0:
                snap_name = f"slot_{args.preset}_mtp{args.mtp_k}_{'uni' if args.kv_unified else 'nonuni'}_{i}.bin"
            else:
                rs_tag = args.min_n_rs_seq if args.min_n_rs_seq > 0 else args.mtp_k
                snap_name = f"slot_{args.preset}_{args.workload}_rs{rs_tag}_{'uni' if args.kv_unified else 'nonuni'}_{i}.bin"
            snap_path = os.path.join(args.slot_cache_dir, snap_name) if args.slot_cache_dir else ""
            restored = False
            if snap_path and os.path.exists(snap_path):
                t_r0 = time.monotonic()
                try:
                    rr = http_json(f"{base}/slots/{i}?action=restore", {"filename": snap_name})
                    print(f"  [restore slot={i:2d} ctx={len(pids):6d}] restored in {time.monotonic()-t_r0:.2f}s ({rr.get('n_restored', 0)} tok)", flush=True)
                    restored = True
                except Exception as e:
                    print(f"  [restore slot={i:2d}] failed ({e}), falling back to prefill", flush=True)
            if not restored:
                r0 = run_rollout(base, pids, max_tokens=1, temperature=0.0, seed=10 + i, id_slot=i, save_cache=True, use_lora=args.lora)
                t0_d = r0["completions"][0].get("timings", {})
                pps = (t0_d.get("prompt_n", 0) / max(t0_d.get("prompt_ms", 1.0) / 1000.0, 1e-6))
                print(f"  [preload slot={i:2d} ctx={len(pids):6d}] prefill={pps:7.1f} tok/s ({t0_d.get('prompt_ms',0)/1e3:6.2f}s)", flush=True)
                if snap_path:
                    try:
                        t_s0 = time.monotonic()
                        http_json(f"{base}/slots/{i}?action=save", {"filename": snap_name})
                        print(f"    saved {snap_name} in {time.monotonic()-t_s0:.2f}s", flush=True)
                    except Exception as e:
                        print(f"    save failed ({e})", flush=True)
        print(f"[b8_bench] all {np_slots} slots ready in {time.monotonic()-t_pre0:.1f}s (total_kv={sum(len(p) for p in prompts):,})", flush=True)

        # Optional incremental +2048/+8192 tool-result prefill on longest slot (leaving room for gen_tokens)
        if not args.skip_incr:
            last_i = np_slots - 1
            for add_n in (2048, 8192):
                ext = prompts[last_i] + make_tool_append(base, add_n, seed=800 + add_n)
                ri = run_rollout(base, ext, max_tokens=16, temperature=args.temp, seed=88, id_slot=last_i, save_cache=True, use_lora=args.lora)
                ci = ri["completions"][0]
                ti = ci.get("timings", {})
                pps = ti.get("prompt_n", 0) / max(ti.get("prompt_ms", 1.0) / 1000.0, 1e-6)
                dps = ti.get("predicted_n", 0) / max(ti.get("predicted_ms", 1.0) / 1000.0, 1e-6)
                print(f"  [INCR +{add_n:4d} on slot {last_i} ({len(prompts[last_i]):6d}, reused={ci.get('kv_reused',0):6d})] prefill={pps:7.1f} tok/s ({ti.get('prompt_ms',0)/1e3:.2f}s) | decode={dps:5.2f} tok/s", flush=True)

        # Concurrent B-slot SSE wave(s) (true steady-state overlapping window measurement!)
        temp_list = [float(x) for x in args.temps.split(",") if x.strip()] if args.temps else [float(args.temp)]
        for w_idx, cur_temp in enumerate(temp_list):
            if args.workload == "vr_code":
                tag_str = "" if len(temp_list) == 1 else f" (pass {w_idx + 1})"
                vr_close = tokenize(base, f" Return the full updated Python code block now{tag_str}. [/INST]", add_special=False)
                wave = [p0 + vr_close for p0 in prompts]
            else:
                wave = [p0 + make_tool_append(base, 16, seed=700 + w_idx * 100 + i) for i, p0 in enumerate(prompts)]

            top_p_val = args.top_p if args.top_p >= 0.0 else (1.0 if cur_temp >= 1.0 else 0.95)
            top_k_val = 0 if cur_temp >= 1.0 else 64
            min_p_val = args.min_p if args.min_p >= 0.0 else (0.005 if cur_temp >= 1.0 else 0.0)

            def _one(i: int):
                return rollout_stream_timed("127.0.0.1", args.port, {
                    "prompt_ids": wave[i],
                    "n": 1,
                    "max_tokens": int(args.gen_tokens),
                    "temperature": float(cur_temp),
                    "top_p": float(top_p_val),
                    "top_k": int(top_k_val),
                    "min_p": float(min_p_val),
                    "seed": 500 + i,
                    "save_cache": True,
                    "id_slot": i,
                    "use_lora": bool(args.lora),
                })

            t_w0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=np_slots) as ex:
                results = list(ex.map(_one, range(np_slots)))
            wall_s = time.monotonic() - t_w0

            # Compute TRUE B-slot overlapping steady-state window:
            # Skip the first 3 deltas of every slot (so all B slots are definitely past +16 prefill)
            # and stop at the earliest slot's last delta (so concurrency is strictly == B throughout!)
            first_ts = [evs[min(3, len(evs) - 1)][0] for evs, _ in results if evs]
            last_ts  = [evs[-1][0] for evs, _ in results if evs]
            win_start = max(first_ts)
            win_end   = min(last_ts)
            win_s     = max(win_end - win_start, 1e-6)

            win_toks_total = 0
            tok_per_step_list = []
            total_gen = 0
            for i, (evs, done) in enumerate(results):
                in_win = [(ts, nt) for (ts, nt) in evs if win_start < ts <= win_end]
                wt = sum(nt for _, nt in in_win)
                win_toks_total += wt
                total_gen += done.get("n_decoded", sum(nt for _, nt in evs))
                ti = done.get("timings", {})
                n_g = ti.get("predicted_n", done.get("n_decoded", 0))
                g_ms = ti.get("predicted_ms", 0.0)
                na = done.get("n_accepted", 0)
                steps = max(1, n_g - na)
                tps_i = n_g / steps
                tok_per_step_list.append(tps_i)
                slot_steady_tps = wt / win_s if win_s > 0 else 0.0
                print(
                    f"    slot {i:2d} (ctx={len(prompts[i]):6d}, reused={done.get('kv_reused',0):6d}): "
                    f"steady={slot_steady_tps:5.2f} tok/s ({wt:3d} tok / {win_s:.2f}s) | "
                    f"avg_ms/step={g_ms/steps:6.2f} | tok/step={tps_i:.2f}",
                    flush=True,
                )

            steady_agg = win_toks_total / win_s
            steady_tok_step = float(np.mean(tok_per_step_list)) if tok_per_step_list else 1.0
            steady_ms_step = (1000.0 * np_slots * steady_tok_step) / max(steady_agg, 1e-6)
            wall_agg = total_gen / wall_s
            print(
                f"\n[SUMMARY preset={args.preset} B={np_slots} kv_uni={args.kv_unified} ub={args.ubatch} spec={args.spec_type} mtp={args.mtp_k} ek={args.rl_exact_k} lora={args.lora} temp={cur_temp}]\n"
                f"  STEADY B={np_slots} (overlap window {win_s:.2f}s): "
                f"steady_agg={steady_agg:6.2f} tok/s | per_slot={steady_agg/np_slots:5.2f} tok/s | "
                f"steady_ms/step={steady_ms_step:6.2f} ms | tok/step={steady_tok_step:.2f}\n"
                f"  FULL WAVE: wall_agg={wall_agg:6.2f} tok/s ({total_gen} tok / {wall_s:.2f}s)",
                flush=True,
            )

        if args.check_needle:
            last_i = np_slots - 1
            exp_needle = f"ORBIT-{4000 + last_i}-SIGMA"
            nq = tokenize(base, "\nIGNORE refactoring for a moment and state ONLY the exact `CRITICAL SESSION NOTE` / `CRITICAL RECORD` calibration code (`ORBIT-...`) from earlier in this session. [/INST]", add_special=False)
            rn = run_rollout(base, prompts[last_i] + nq, max_tokens=256, temperature=0.0, seed=999, id_slot=last_i, save_cache=True, use_lora=args.lora)
            cn = rn["completions"][0]
            txt_n = http_json(f"{base}/detokenize", {"tokens": cn["comp_ids"]}).get("content", "")
            ok_n = exp_needle in txt_n
            print(f"[NEEDLE {len(prompts[last_i]):,} tok slot={last_i}] expected={exp_needle} reused={cn.get('kv_reused',0)} PASS={ok_n} out={txt_n[:240]!r}", flush=True)
            assert ok_n, f"Needle {exp_needle} missing at {len(prompts[last_i])} tokens! Output: {txt_n!r}"

        # Memory check
        pid = proc.pid
        if args.nsys_out:
            # Find child llama-server pid
            try:
                pid = int(subprocess.check_output(["pgrep", "-P", str(proc.pid)]).decode().split()[0])
            except Exception:
                pass
        rss = swp = "?"
        try:
            with open(f"/proc/{pid}/status") as f:
                st = dict(line.split(":", 1) for line in f if ":" in line)
            rss = st.get("VmRSS", "").strip()
            swp = st.get("VmSwap", "").strip()
        except Exception:
            pass
        with open("/proc/meminfo") as f:
            mi = {line.split(":")[0]: int(line.split()[1]) for line in f if ":" in line and len(line.split()) >= 2}
        print(f"[MEM] server VmRSS={rss} | server VmSwap={swp} | host MemAvailable={mi.get('MemAvailable',0)/1048576:.1f} GiB", flush=True)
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


if __name__ == "__main__":
    main()
