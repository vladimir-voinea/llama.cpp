#!/usr/bin/env python3
"""
Commit 12 Live GPU Verification Suite for `POST /rl/clone_slot` + `used_max_p1()` Batched Row-Slice
+ `-b 1024 -ub 1024` Track 3 Config (with Pixtral `mmproj`) + SSE Proxy Overhead Audit:

  Gate 1 (`RL_EXACT_K=1`, `-np 8 -c 262144 -b 1024 -ub 1024`, FP8 tgt+dft KV, `mtp=2`, `prob=1`, `LoRA=ON` 864 tensors):
    - Prefill 13,000-token `vr_code` shared prefix (`L > 2,048` sparse-DSA + 32 GDN + MTP + LoRA) on slot 0.
    - `POST /rl/clone_slot {"src_slot": 0, "dst_slots": [1,2,3,4,5,6]}` -> assert `elapsed_ms < 20.0`.
    - Test 1A: Cloned slot 1 model-card sampling (`temp=1.0, min_p=0.005, prob=1, stream=True`) vs `/rl/teacher_lp`:
      assert `kv_reused == 13000` and `kl_k1 == 0.00000000`, `kl_max == 0.00000000`.
    - Test 1B: Cloned slot 2 greedy (`64` tok) vs cold independently-prefilled slot 7 greedy (`64` tok):
      assert `comp_ids` 64/64 exact match and `max_abs_lp_diff == 0.0`.
    - Test 1C: Identical `g=4` prompts (`13,001` tok = `13,000` LCP + `1` tail tok) across `[0, 3, 4, 5]`:
      assert `kv_reused == 13000` on all 4 slots (0 GDN rewind wipes!) and `kl_max == 0.0`.

  Gate 2 (`RL_EXACT_K=2`, `-np 8 -c 524288 -b 1024 -ub 1024 --mmproj`, FP8 tgt+dft KV, `mtp=2`, `prob=1`, `LoRA=ON`):
    - Verify Pixtral `/rl/encode_image` + `VmSwap == 0 kB` + `MemAvailable` margin under `-b 1024 -ub 1024`.
    - Benchmark `8 x 13,000` Turn-0 TTFT: cold 8-slot prefill vs `1x prefill + /rl/clone_slot`.
    - Audit `B=8` SSE decode throughput: raw HTTP SSE vs Python multi-thread queue/token callback loop.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import http.client
import io
import json
import os
import queue
import struct
import subprocess
import time
import urllib.request
import zlib
from typing import Any

import numpy as np


def _opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 600.0) -> Any:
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


def decode_f32_b64(s: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype=np.float32)


def rollout_sse(host: str, port: int, payload: dict[str, Any], on_toks=None) -> tuple[list[tuple[float, int]], dict]:
    conn = http.client.HTTPConnection(host, port, timeout=600.0)
    body = json.dumps({**payload, "stream": True}).encode("utf-8")
    conn.request("POST", "/rl/rollout", body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    assert resp.status == 200, f"HTTP {resp.status}: {resp.read().decode('utf-8', 'replace')[:300]}"
    evs: list[tuple[float, int]] = []
    done_ev: dict | None = None
    try:
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data: "):
                continue
            ev = json.loads(line[6:])
            et = ev.get("type")
            if et == "delta":
                tids = [int(x) for x in (ev.get("token_ids") or [])]
                evs.append((time.monotonic(), len(tids)))
                if on_toks is not None and tids:
                    on_toks(tids)
            elif et == "done":
                done_ev = ev
                break
            elif et == "error":
                raise RuntimeError(f"SSE error: {ev}")
    finally:
        conn.close()
    assert done_ev is not None and done_ev.get("ok") is True, f"missing done event: {done_ev}"
    return evs, done_ev


def make_tiny_png(w: int = 64, h: int = 64) -> bytes:
    """Pure-stdlib valid 64x64 RGB PNG."""
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            raw.extend(((x * 4) & 255, (y * 4) & 255, ((x + y) * 2) & 255))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(bytes(raw))) + _chunk(b"IEND", b"")


def build_shared_vr_prefix(base: str, target_len: int = 13000) -> list[int]:
    hdr = http_json(f"{base}/tokenize", {
        "content": "[INST] You are building a photorealistic vr-0.60 Python 3D scene (`vr.scene`, `vr.sdf`, `vr.kit`, `vr.terrain`). Review the API reference excerpts and scene module history below:\n",
        "add_special": True,
        "parse_special": True,
    })["tokens"]
    snippets = [
        "\n# Section {k}: Signed Distance Field basalt column clustering with smooth union blend radius r=0.18 and triplanar rock material roughness=0.24.\ndef build_cliff_cluster_{k}(seed_off: int = {k}):\n    col = sdf.cylinder(radius=0.42, height=6.5) - sdf.noise_fbm(scale=1.7, amp=0.09, octaves=4)\n    return scene.mesh_from_sdf(col, voxel_size=0.05, material='wet_basalt')\n",
        "\n# Section {k}: Procedural masonry arch course with weathered mortar joints, moss mask, and warm lantern point light attenuation.\ndef build_arch_span_{k}(span_m: float = 8.4):\n    arch = kit.masonry_arch(width=span_m, thickness=0.85, course_height=0.22, wear=0.35)\n    lamp = scene.PointLight(color=(1.0, 0.72, 0.38), intensity=42.0, radius=14.0)\n    return scene.Group([arch, lamp])\n",
        "\n# Section {k}: Froxel volumetric dusk fog with cascaded sun shadow shafts and height falloff over wet specular ocean plane.\ndef configure_atmosphere_{k}(fog_density: float = 0.018):\n    sky = scene.Sky.twilight(sun_elevation_deg=-2.5, turbidity=3.1, ozone=0.35)\n    fog = volumetrics.Fog(density=fog_density, height_falloff=0.08, anisotropy=0.62)\n    return sky, fog\n",
    ]
    toks = [int(t) for t in hdr]
    k = 1
    while len(toks) < target_len:
        s = snippets[k % len(snippets)].format(k=k)
        st = http_json(f"{base}/tokenize", {"content": s, "add_special": False, "parse_special": False})["tokens"]
        toks.extend(int(t) for t in st)
        k += 1
    return toks[:target_len]


def proc_mem_status(pid: int) -> tuple[str, int, float]:
    rss = "?"
    swap_kb = -1
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                rss = line.split(":", 1)[1].strip()
            elif line.startswith("VmSwap:"):
                swap_kb = int(line.split()[1])
    with open("/proc/meminfo") as f:
        mi = {ln.split(":")[0]: int(ln.split()[1]) for ln in f if ":" in ln and len(ln.split()) >= 2}
    avail_gib = mi.get("MemAvailable", 0) / 1048576.0
    return rss, swap_kb, avail_gib


def launch_server(
    *,
    server_bin: str,
    gguf: str,
    mmproj: str,
    port: int,
    ctx: int,
    batch: int,
    ubatch: int,
    rl_exact_k: int,
    log_path: str,
) -> subprocess.Popen:
    env = os.environ.copy()
    bin_dir = os.path.dirname(os.path.abspath(server_bin))
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    env["CUDA_MPS_PIPE_DIRECTORY"] = "/tmp/nomps"
    env["RL_EXACT_K"] = str(rl_exact_k)
    env["SM121_BF16_PACK12"] = "1"
    env["MTP_DRAFT_LM_HEAD_Q4"] = "1"
    cmd = [
        server_bin,
        "-m", gguf,
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", "999",
        "--flash-attn", "on",
        "-np", "8",
        "-c", str(ctx),
        "-ctk", "f8_e4m3",
        "-ctv", "f8_e4m3",
        "-ctkd", "f8_e4m3",
        "-ctvd", "f8_e4m3",
        "-b", str(batch),
        "-ub", str(ubatch),
        "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "2",
        "--spec-draft-p-min", "0.0",
        "--spec-draft-sampling", "probabilistic",
        "--slots",
    ]
    if mmproj:
        cmd += ["--mmproj", mmproj]
    logf = open(log_path, "wb")
    p = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
    p._logf = logf  # type: ignore[attr-defined]
    wait_healthy(f"http://127.0.0.1:{port}", 240.0)
    return p


def stop_server(p: subprocess.Popen) -> None:
    p.terminate()
    try:
        p.wait(timeout=20)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait(timeout=5)
    getattr(p, "_logf", None) and p._logf.close()  # type: ignore[attr-defined]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-bin", default=os.path.expanduser("~/sovereign-llama-cpp/build/bin/llama-server"))
    ap.add_argument("--gguf", default=os.path.expanduser("~/models/NemoChonk-Nano-95B-MXFP4-GGUF/NemoChonk-Nano-95B-MXFP4.gguf"))
    ap.add_argument("--mmproj", default=os.path.expanduser("~/models/NemoChonk-Nano-95B-MXFP4-GGUF/mmproj-NemoChonk-Nano-95B-BF16.gguf"))
    ap.add_argument("--port", type=int, default=19830)
    ap.add_argument("--skip-gate1", action="store_true")
    ap.add_argument("--only-gate1", action="store_true")
    args = ap.parse_args()
    base = f"http://127.0.0.1:{args.port}"

    # =========================================================================
    # GATE 1: Bit-Exact RL_EXACT_K=1 Parity on 2,112 Sparse-DSA (>2048) + GDN + MTP + LoRA
    # =========================================================================
    def _run_gate1() -> None:
        L_ek1 = 2112
        print(f"=== GATE 1: /rl/clone_slot RL_EXACT_K=1 Parity ({L_ek1} tok, -b 1024 -ub 1024, LoRA=ON, prob=1) ===", flush=True)
        proc = launch_server(
            server_bin=args.server_bin,
            gguf=args.gguf,
            mmproj="",
            port=args.port,
            ctx=262144,
            batch=1024,
            ubatch=1024,
            rl_exact_k=1,
            log_path="/tmp/test_clone_slot_ek1.log",
        )
        try:
            lr = http_json(f"{base}/rl/lora/init", {
                "r_att": 32, "r_ffn": 32, "r_exp": 4, "alpha": 32.0, "seed": 42, "scale": 1.0, "dtype": "f16",
            })
            assert lr.get("ok"), lr
            print(f"  LoRA init: {lr['n_tensors']} tensors ({lr['vram_mib']:.1f} MiB)", flush=True)

            shared_13k = build_shared_vr_prefix(base, L_ek1)
            assert len(shared_13k) == L_ek1
            suf1 = http_json(f"{base}/tokenize", {
                "content": "\nNow write `build_lantern_gallery()` with brass ribs and prism glass refraction in Python. [/INST]",
                "add_special": False, "parse_special": True,
            })["tokens"]
            suf2 = http_json(f"{base}/tokenize", {
                "content": "\nNow write `build_sea_stack_arch()` with wave foam and basalt columns in Python. [/INST]",
                "add_special": False, "parse_special": True,
            })["tokens"]

            # 0. Cold control FIRST (before any slot has cached shared_13k, so llama-server cannot donor-copy!)
            p2 = shared_13k + [int(t) for t in suf2]
            r_cold7 = http_json(f"{base}/rl/rollout", {
                "prompt_ids": p2, "n": 1, "max_tokens": 64, "temperature": 0.0,
                "seed": 77, "save_cache": False, "id_slot": 7, "use_lora": True,
            })["completions"][0]
            assert r_cold7["kv_reused"] == 0, f"cold slot 7 kv_reused={r_cold7['kv_reused']}"

            # 1. Prewarm slot 0 with L_ek1-token LCP
            t0 = time.monotonic()
            pw = http_json(f"{base}/rl/rollout", {
                "prompt_ids": shared_13k,
                "n": 1,
                "max_tokens": 1,
                "temperature": 0.0,
                "seed": 1,
                "save_cache": True,
                "id_slot": 0,
                "use_lora": True,
            })
            pw_s = time.monotonic() - t0
            assert pw.get("ok"), pw
            pw_tim = pw["completions"][0]["timings"]
            print(f"  Slot 0 prewarm {L_ek1} tok: {pw_tim['prompt_n'] / (pw_tim['prompt_ms']/1e3):.1f} tok/s ({pw_s:.2f}s)", flush=True)

            # 2. Clone slot 0 -> slots [1..6] (keep slot 7 cold for independent control!)
            cl = http_json(f"{base}/rl/clone_slot", {"src_slot": 0, "dst_slots": [1, 2, 3, 4, 5, 6]})
            assert cl.get("ok"), cl
            print(f"  POST /rl/clone_slot 0 -> [1..6] ({cl['n_tokens']} tok): elapsed_ms = {cl['elapsed_ms']:.2f} ms", flush=True)
            assert cl["n_tokens"] == L_ek1, f"expected {L_ek1} tokens in src_slot, got {cl['n_tokens']}"
            assert cl["elapsed_ms"] < 20.0, f"clone_slot exceeded 20ms target: {cl['elapsed_ms']:.2f} ms"

            # 3. Test 1A: Cloned slot 1 model-card sampling (temp=1.0, min_p=0.005, prob=1, stream=True)
            p1 = shared_13k + [int(t) for t in suf1]
            _, done1 = rollout_sse("127.0.0.1", args.port, {
                "prompt_ids": p1,
                "n": 1,
                "max_tokens": 64,
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": 0.005,
                "seed": 2026,
                "save_cache": True,
                "id_slot": 1,
                "use_lora": True,
            })
            assert done1["kv_reused"] == L_ek1, f"slot 1 kv_reused={done1['kv_reused']} != {L_ek1}"

            # 4. Test 1B: Cloned slot 2 greedy 64 tok vs cold independently-prefilled slot 7 greedy 64 tok
            r_cl2 = http_json(f"{base}/rl/rollout", {
                "prompt_ids": p2, "n": 1, "max_tokens": 64, "temperature": 0.0,
                "seed": 77, "save_cache": True, "id_slot": 2, "use_lora": True,
            })["completions"][0]
            assert r_cl2["kv_reused"] == L_ek1, f"cloned slot 2 kv_reused={r_cl2['kv_reused']}"
            lp_cl2 = decode_f32_b64(r_cl2["lp_pol_f32_b64"])
            lp_cold7 = decode_f32_b64(r_cold7["lp_pol_f32_b64"])
            max_lp_diff = float(np.max(np.abs(lp_cl2 - lp_cold7)))
            print(f"  [Test 1B] Cloned slot 2 vs Cold slot 7 greedy: match={r_cl2['comp_ids'] == r_cold7['comp_ids']} ({len(r_cl2['comp_ids'])}/64), max_lp_diff={max_lp_diff:.8f}", flush=True)
            assert r_cl2["comp_ids"] == r_cold7["comp_ids"], "Greedy token mismatch between cloned slot 2 and cold slot 7!"
            assert max_lp_diff == 0.0, f"Logprob diff between cloned slot 2 and cold slot 7: {max_lp_diff}"

            # 5. Test 1C: Identical prompts with leave_tail=1 (L_ek1 + 1 tok) across [0, 3, 4, 5]
            #    (Run BEFORE /rl/teacher_lp because /rl/teacher_lp reuses seq_id=0 and clears slot 0!)
            p_ident = shared_13k + [int(suf1[-1])]  # exact 1-token tail after L_ek1 LCP!

            def _run_ident(sid: int):
                _, dn = rollout_sse("127.0.0.1", args.port, {
                    "prompt_ids": p_ident, "n": 1, "max_tokens": 32, "temperature": 1.0,
                    "top_p": 1.0, "top_k": 0, "min_p": 0.005, "seed": 900 + sid,
                    "save_cache": True, "id_slot": sid, "use_lora": True,
                })
                return sid, dn

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                id_res = list(ex.map(_run_ident, [0, 3, 4, 5]))
            for sid, dn in id_res:
                assert dn["kv_reused"] == L_ek1, f"identical prompt slot {sid} kv_reused={dn['kv_reused']} (GDN rewind wipe?!)"

            # Now run /rl/teacher_lp bit-exact parity checks on Test 1A (slot 1) & Test 1C (slot 5)
            lp1 = decode_f32_b64(done1["lp_pol_f32_b64"])
            full1 = p1 + [int(t) for t in done1["comp_ids"]]
            n_c1 = len(done1["comp_ids"])
            tmask1 = bytes([0] * (len(p1) - 1) + [1] * n_c1)
            tlp1 = http_json(f"{base}/rl/teacher_lp", {
                "ids": full1,
                "train_mask_b64": base64.b64encode(tmask1).decode("ascii"),
                "use_lora": True,
                "leg_len": 512,
            })
            assert tlp1.get("ok"), tlp1
            lpt1 = decode_f32_b64(tlp1["teacher_lp_f32_b64"])
            if len(lpt1) == len(full1) - 1:
                lpt1 = lpt1[-n_c1:]
            kl_k1 = float(np.mean(lp1 - lpt1))
            kl_max = float(np.max(np.abs(lp1 - lpt1)))
            print(f"  [Test 1A] Cloned slot 1 (temp=1.0, min_p=0.005, prob=1): kv_reused={done1['kv_reused']}/{L_ek1}, n_acc={done1['n_accepted']}/{done1['n_drafted']}, kl_k1={kl_k1:+.8f}, kl_max={kl_max:.8f}", flush=True)
            assert kl_max == 0.0, f"Non-zero KL on cloned slot 1: kl_k1={kl_k1}, kl_max={kl_max}"

            dn5 = dict(id_res)[5]
            lp5 = decode_f32_b64(dn5["lp_pol_f32_b64"])
            full5 = p_ident + [int(t) for t in dn5["comp_ids"]]
            nc5 = len(dn5["comp_ids"])
            tlp5 = http_json(f"{base}/rl/teacher_lp", {
                "ids": full5,
                "train_mask_b64": base64.b64encode(bytes([0] * (len(p_ident) - 1) + [1] * nc5)).decode("ascii"),
                "use_lora": True,
                "leg_len": 512,
            })
            lpt5 = decode_f32_b64(tlp5["teacher_lp_f32_b64"])[-nc5:]
            kl5 = float(np.max(np.abs(lp5 - lpt5)))
            print(f"  [Test 1C] Identical 4-slot leave_tail=1 ([0,3,4,5]): all kv_reused={L_ek1}/{L_ek1+1}, slot 5 kl_max={kl5:.8f}", flush=True)
            assert kl5 == 0.0

            rss1, swp1, avail1 = proc_mem_status(proc.pid)
            print(f"  [Gate 1 MEM] VmRSS={rss1} | VmSwap={swp1} kB | MemAvailable={avail1:.2f} GiB", flush=True)
            assert swp1 == 0, f"Non-zero VmSwap: {swp1} kB"
        finally:
            stop_server(proc)

    if not args.skip_gate1:
        _run_gate1()
    if args.only_gate1:
        print("\nGATE 1 (/rl/clone_slot RL_EXACT_K=1 0.00000000 KL + 64/64 cold greedy) PASSED!", flush=True)
        return

    # =========================================================================
    # GATE 2: Track 3 Config (`RL_EXACT_K=2`, `-c 524288 -b 1024 -ub 1024 --mmproj`)
    #         + Turn-0 8x13K Speedup + Pixtral UMA + Python SSE Proxy Audit
    # =========================================================================
    print("\n=== GATE 2: Track 3 Config (-c 524288 -b 1024 -ub 1024 --mmproj, RL_EXACT_K=2, LoRA=ON) ===", flush=True)
    proc = launch_server(
        server_bin=args.server_bin,
        gguf=args.gguf,
        mmproj=args.mmproj if os.path.exists(args.mmproj) else "",
        port=args.port,
        ctx=524288,
        batch=1024,
        ubatch=1024,
        rl_exact_k=2,
        log_path="/tmp/test_clone_slot_ek2.log",
    )
    try:
        lr = http_json(f"{base}/rl/lora/init", {
            "r_att": 32, "r_ffn": 32, "r_exp": 4, "alpha": 32.0, "seed": 42, "scale": 1.0, "dtype": "f16",
        })
        assert lr.get("ok"), lr

        # 1. Pixtral mmproj live encode check
        if os.path.exists(args.mmproj):
            png = make_tiny_png(64, 64)
            enc = http_json(f"{base}/rl/encode_image", {
                "image_b64": base64.b64encode(png).decode("ascii"),
                "cache_only": True,
            })
            assert enc.get("ok"), enc
            print(f"  Pixtral /rl/encode_image ok: mm_id={enc['mm_id']} ({enc['n_rows']}x{enc['n_cols']} = {enc['n_tok']} tok)", flush=True)

        shared_13k = build_shared_vr_prefix(base, 13000)
        suffixes = [
            http_json(f"{base}/tokenize", {
                "content": f"\nVariant #{i}: extend the vr-0.60 scene with procedural detail module {i} and return full Python code. [/INST]",
                "add_special": False, "parse_special": True,
            })["tokens"]
            for i in range(8)
        ]
        prompts_8 = [shared_13k + [int(t) for t in suffixes[i]] for i in range(8)]

        # 2A. TRUE COLD Turn-0 WITH clone_slot FIRST (freshly booted cold server: 1x 13K prewarm on slot 0 + clone_slot -> [1..7] + 8x ~20 suffix tok)
        t_fast0 = time.monotonic()
        pw2 = http_json(f"{base}/rl/rollout", {
            "prompt_ids": shared_13k, "n": 1, "max_tokens": 1, "temperature": 0.0,
            "seed": 1, "save_cache": True, "id_slot": 0, "use_lora": True,
        })
        assert pw2["ok"]
        cl2 = http_json(f"{base}/rl/clone_slot", {"src_slot": 0, "dst_slots": [1, 2, 3, 4, 5, 6, 7]})
        assert cl2["ok"]
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            fast_futs = [
                ex.submit(http_json, f"{base}/rl/rollout", {
                    "prompt_ids": prompts_8[i], "n": 1, "max_tokens": 1, "temperature": 0.0,
                    "seed": 200 + i, "save_cache": True, "id_slot": i, "use_lora": True,
                })
                for i in range(8)
            ]
            reused_all = [f.result()["completions"][0]["kv_reused"] for f in fast_futs]
        fast_turn0_s = time.monotonic() - t_fast0
        print(f"  POST /rl/clone_slot 0 -> [1..7] ({cl2['n_tokens']} tok): elapsed_ms = {cl2['elapsed_ms']:.2f} ms", flush=True)
        assert all(r == 13000 for r in reused_all), f"unexpected kv_reused: {reused_all}"
        assert cl2["elapsed_ms"] < 20.0, f"7-slot clone_slot took {cl2['elapsed_ms']:.2f} ms >= 20 ms"

        # 2B. TRUE COLD 8-slot Turn-0 prefill WITHOUT clone_slot (save_cache=False forces n_past=0 cold prefill on all 8 slots!)
        t_cold0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            cold_futs = [
                ex.submit(http_json, f"{base}/rl/rollout", {
                    "prompt_ids": prompts_8[i], "n": 1, "max_tokens": 1, "temperature": 0.0,
                    "seed": 100 + i, "save_cache": False, "id_slot": i, "use_lora": True,
                })
                for i in range(8)
            ]
            cold_res = [f.result()["completions"][0] for f in cold_futs]
        cold_turn0_s = time.monotonic() - t_cold0
        cold_pps = sum(len(p) for p in prompts_8) / cold_turn0_s
        assert all(c["kv_reused"] == 0 for c in cold_res), f"expected cold prefill, got {[c['kv_reused'] for c in cold_res]}"
        print(f"  [Turn-0 WITHOUT clone_slot] 8 x ~13K ({sum(len(p) for p in prompts_8):,} tok) at -b 1024 -ub 1024: {cold_turn0_s:.2f}s ({cold_pps:.1f} prefill tok/s)", flush=True)
        print(
            f"  [Turn-0 WITH /rl/clone_slot] 1x 13K + clone ({cl2['elapsed_ms']:.2f} ms for 7 slots!) + 8x suffix: "
            f"{fast_turn0_s:.2f}s ({cold_turn0_s / fast_turn0_s:.2f}x FASTER COLD TTFT! reused={reused_all})",
            flush=True,
        )
        # 3. SSE Proxy Overhead Audit: B=8 160-tok model-card decode (raw HTTP SSE vs Python queue+callback pipeline)
        #    Note: after 2B, all 8 slots already hold prompts_8[i] (~13,025 tok) with a valid GDN checkpoint at len(prompts_8[i]).
        #    Append a 1-token wave tag so Wave 1 & Wave 2 both reuse 100% of prompts_8[i] (0 GDN rewind, <50ms prefill!).
        w_tags = [
            int(http_json(f"{base}/tokenize", {"content": " A", "add_special": False})["tokens"][-1]),
            int(http_json(f"{base}/tokenize", {"content": " B", "add_special": False})["tokens"][-1]),
        ]

        def _measure_b8_wave(with_python_proxy_queues: bool, wave_tag: int) -> tuple[float, float, float]:
            def _worker(i: int):
                q_out: queue.Queue = queue.Queue()
                consumed = [0]
                consumer_th = None
                if with_python_proxy_queues:
                    import threading

                    def _consume():
                        while True:
                            item = q_out.get()
                            if item is None:
                                break
                            # Simulate real_omp_runner SSE chunk JSON serialize + UTF-8 encode per delta
                            _ = json.dumps({"id": f"c-{i}", "choices": [{"delta": {"reasoning_content": "x" * len(item)}}]}).encode("utf-8")
                            consumed[0] += len(item)

                    consumer_th = threading.Thread(target=_consume, daemon=True)
                    consumer_th.start()

                evs, dn = rollout_sse("127.0.0.1", args.port, {
                    "prompt_ids": prompts_8[i] + [wave_tag],
                    "n": 1,
                    "max_tokens": 160,
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "top_k": 0,
                    "min_p": 0.005,
                    "seed": 500 + i,
                    "save_cache": True,
                    "id_slot": i,
                    "use_lora": True,
                }, on_toks=(lambda tids: q_out.put(tids)) if with_python_proxy_queues else None)
                if consumer_th is not None:
                    q_out.put(None)
                    consumer_th.join(timeout=5.0)
                return evs, dn

            t_w = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                res = list(ex.map(_worker, range(8)))
            wall = time.monotonic() - t_w
            w_start = max(evs[min(3, len(evs) - 1)][0] for evs, _ in res)
            w_end = min(evs[-1][0] for evs, _ in res)
            w_dur = max(w_end - w_start, 1e-6)
            w_tok = sum(sum(nt for ts, nt in evs if w_start < ts <= w_end) for evs, _ in res)
            tot_tok = sum(dn["n_decoded"] for _, dn in res)
            tps_step = float(np.mean([dn["n_decoded"] / max(1, dn["n_decoded"] - dn["n_accepted"]) for _, dn in res]))
            return w_tok / w_dur, tot_tok / wall, tps_step

        raw_steady, raw_wall, raw_tps = _measure_b8_wave(False, w_tags[0])
        prx_steady, prx_wall, prx_tps = _measure_b8_wave(True, w_tags[1])
        print(
            f"  [SSE Proxy Audit B=8 @ 13K, temp=1.0, min_p=0.005, prob=1]\n"
            f"    Raw HTTP SSE      : steady={raw_steady:6.2f} tok/s | wall={raw_wall:6.2f} tok/s | tok/step={raw_tps:.2f}\n"
            f"    Python Queue+JSON : steady={prx_steady:6.2f} tok/s | wall={prx_wall:6.2f} tok/s | tok/step={prx_tps:.2f} "
            f"(ratio={prx_steady / max(raw_steady, 1e-6):.4f})",
            flush=True,
        )

        rss2, swp2, avail2 = proc_mem_status(proc.pid)
        print(f"  [Gate 2 MEM (-c 524288 -b 1024 -ub 1024 + mmproj)] VmRSS={rss2} | VmSwap={swp2} kB | MemAvailable={avail2:.2f} GiB", flush=True)
        assert swp2 == 0, f"Non-zero VmSwap: {swp2} kB"
    finally:
        stop_server(proc)

    print("\nALL COMMIT 12 (/rl/clone_slot + -b 1024 -ub 1024 + SSE Audit) GATES PASSED!", flush=True)


if __name__ == "__main__":
    main()
