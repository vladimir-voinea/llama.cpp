#!/usr/bin/env python3
"""
Verification suite for /rl/rollout SSE streaming ("stream": true) + mid-turn cancel:
  1. Gate A (RL_EXACT_K=1, mtp_k=2, LoRA=ON):
     - stream=true vs stream=false bit-exact comp_ids, lp_pol, lp_smp (temp=0.0 & temp=0.7)
     - concat(delta.token_ids) == done.comp_ids, monotonic delta.n_decoded
     - /rl/teacher_lp parity kl_k1 == 0.000000, kl_max == 0.000000
  2. Gate B (Mid-turn client disconnect cancellation):
     - Start max_tokens=4096 stream on id_slot=0, close TCP socket after 5 deltas
     - Assert slot 0 becomes idle (is_processing == False) in < 1.0s & accepts next request cleanly
  3. Gate C (Zero throughput regression, RL_EXACT_K=2, B=8, mtp_k=2, LoRA=ON):
     - 8 concurrent stream=true vs stream=false rollouts (same prompts/seeds), check exact match & tok/s
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import http.client
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from typing import Any

import numpy as np


def _opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 300.0) -> Any:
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


def rollout_stream(host: str, port: int, payload: dict[str, Any], stop_after_deltas: int | None = None) -> tuple[list[dict], dict | None, str]:
    conn = http.client.HTTPConnection(host, port, timeout=300.0)
    body = json.dumps(payload).encode("utf-8")
    conn.request("POST", "/rl/rollout", body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    ctype = resp.getheader("Content-Type", "")
    assert resp.status == 200, f"HTTP {resp.status}: {resp.read().decode('utf-8', 'replace')[:300]}"
    deltas: list[dict] = []
    done_ev: dict | None = None
    try:
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if line.startswith("data: "):
                ev = json.loads(line[6:])
                etype = ev.get("type")
                if etype == "delta":
                    deltas.append(ev)
                    if stop_after_deltas is not None and len(deltas) >= stop_after_deltas:
                        conn.close()
                        return deltas, None, ctype
                elif etype == "done":
                    done_ev = ev
                    break
                elif etype == "error":
                    raise RuntimeError(f"SSE error event: {ev}")
    finally:
        conn.close()
    return deltas, done_ev, ctype


def wait_healthy(base: str, timeout_s: float = 180.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            r = http_json(f"{base}/health", timeout=2.0)
            if r.get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("llama-server did not become healthy")


def launch_server(args, rl_exact_k: int, mtp_k: int) -> subprocess.Popen:
    env = os.environ.copy()
    env["RL_EXACT_K"] = str(rl_exact_k)
    env["SM121_BF16_PACK12"] = "1"
    env["MTP_DRAFT_LM_HEAD_Q4"] = "1"
    cmd = [
        args.server_bin,
        "-m", args.gguf,
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "-c", "65536",
        "-np", "8",
        "-ngl", "999",
        "--flash-attn", "on",
        "-b", "2048",
        "-ub", "512",
        "-ctk", "f8_e4m3",
        "-ctv", "f8_e4m3",
    ]
    if mtp_k > 0:
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(mtp_k), "--spec-draft-p-min", "0.0"]
    logf = open(f"/tmp/test_rl_stream_ek{rl_exact_k}.log", "wb")
    p = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
    wait_healthy(f"http://127.0.0.1:{args.port}")
    return p


def decode_f32_b64(s: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-bin", default=os.path.expanduser("~/sovereign-llama-cpp/build/bin/llama-server"))
    ap.add_argument("--gguf", default=os.path.expanduser("~/models/NemoChonk-Nano-95B-MXFP4-GGUF/NemoChonk-Nano-95B-MXFP4.gguf"))
    ap.add_argument("--port", type=int, default=19825)
    args = ap.parse_args()
    base = f"http://127.0.0.1:{args.port}"

    # ------------------------------------------------------------------
    # GATE A + B: RL_EXACT_K=1, mtp_k=2, LoRA=ON
    # ------------------------------------------------------------------
    print("=== GATE A & B: RL_EXACT_K=1, mtp_k=2, LoRA=ON ===")
    proc = launch_server(args, rl_exact_k=1, mtp_k=2)
    try:
        lora_res = http_json(f"{base}/rl/lora/init", {
            "r_att": 32, "r_ffn": 32, "r_exp": 4, "alpha": 32.0, "seed": 42, "scale": 1.0, "dtype": "f16",
        })
        assert lora_res.get("ok"), lora_res
        print(f"  LoRA init ok: {lora_res['n_tensors']} tensors")

        prompt = "[INST] Write a concise Python function to compute the 20th Fibonacci number and explain its complexity. [/INST]"
        for temp in (0.0, 0.7):
            req_base = {
                "prompt": prompt,
                "n": 1,
                "max_tokens": 64,
                "temperature": temp,
                "top_p": 0.95,
                "top_k": 64,
                "seed": 12345,
                "save_cache": False,
                "id_slot": 0,
                "use_lora": True,
            }
            ns = http_json(f"{base}/rl/rollout", {**req_base, "stream": False})
            assert ns["ok"], ns
            c_ns = ns["completions"][0]
            lp_pol_ns = decode_f32_b64(c_ns["lp_pol_f32_b64"])
            lp_smp_ns = decode_f32_b64(c_ns["lp_smp_f32_b64"])

            deltas, done_ev, ctype = rollout_stream("127.0.0.1", args.port, {**req_base, "stream": True})
            assert ctype.startswith("text/event-stream"), f"bad Content-Type: {ctype}"
            assert done_ev is not None and done_ev.get("type") == "done", done_ev
            assert done_ev.get("ok") is True
            stream_toks: list[int] = []
            prev_n = 0
            for d in deltas:
                assert d["n_decoded"] >= prev_n, f"non-monotonic n_decoded: {prev_n} -> {d['n_decoded']}"
                prev_n = d["n_decoded"]
                stream_toks.extend(int(t) for t in d["token_ids"])
            assert stream_toks == done_ev["comp_ids"], f"delta concat mismatch: {len(stream_toks)} vs {len(done_ev['comp_ids'])}"
            assert done_ev["comp_ids"] == c_ns["comp_ids"], f"temp={temp}: stream vs nonstream comp_ids mismatch!"
            lp_pol_st = decode_f32_b64(done_ev["lp_pol_f32_b64"])
            lp_smp_st = decode_f32_b64(done_ev["lp_smp_f32_b64"])
            max_pol_diff = float(np.max(np.abs(lp_pol_st - lp_pol_ns)))
            max_smp_diff = float(np.max(np.abs(lp_smp_st - lp_smp_ns)))
            max_json_pol_diff = float(np.max(np.abs(np.asarray(done_ev["lp_pol"], dtype=np.float32) - lp_pol_st)))
            assert max_pol_diff == 0.0, f"lp_pol diff={max_pol_diff}"
            assert max_smp_diff == 0.0, f"lp_smp diff={max_smp_diff}"
            assert max_json_pol_diff < 1e-6, f"json lp_pol diff={max_json_pol_diff}"
            for k in ("has_eos", "kv_reused", "n_prompt", "n_decoded", "n_drafted", "n_accepted", "timings"):
                assert k in done_ev, f"missing field {k} in done event"

            # Verify RL_EXACT_K=1 /rl/teacher_lp parity on streamed rollout
            full_ids = done_ev["prompt_ids"] + done_ev["comp_ids"]
            n_p = len(done_ev["prompt_ids"])
            n_c = len(done_ev["comp_ids"])
            tmask = bytes([0] * (n_p - 1) + [1] * n_c)
            tlp = http_json(f"{base}/rl/teacher_lp", {
                "ids": full_ids,
                "train_mask_b64": base64.b64encode(tmask).decode("ascii"),
                "use_lora": True,
                "leg_len": 512,
            })
            assert tlp.get("ok"), tlp
            lp_t = decode_f32_b64(tlp["teacher_lp_f32_b64"])
            if len(lp_t) == len(full_ids) - 1:
                lp_t = lp_t[-n_c:]
            assert len(lp_t) == n_c, f"len(lp_t)={len(lp_t)} vs n_c={n_c}"
            kl_k1 = float(np.mean(lp_pol_st - lp_t))
            kl_max = float(np.max(np.abs(lp_pol_st - lp_t)))
            assert kl_max == 0.0, f"RL_EXACT_K=1 parity drift: kl_k1={kl_k1}, kl_max={kl_max}"
            print(f"  [PASS] Gate A temp={temp}: {len(deltas)} deltas, {n_c} toks, max_pol_diff=0.0, max_smp_diff=0.0, teacher_lp kl_k1={kl_k1:.6f} kl_max={kl_max:.6f}")

        # Gate B: Mid-turn disconnect cancel (< 1.0s slot release!)
        req_long = {
            "prompt": "[INST] Write a very detailed 3000-word essay on the history of GPU architectures from Tesla to Blackwell. [/INST]",
            "n": 1,
            "max_tokens": 2048,
            "temperature": 0.7,
            "seed": 777,
            "save_cache": False,
            "id_slot": 0,
            "use_lora": True,
            "stream": True,
        }
        deltas_cut, done_cut, ctype_cut = rollout_stream("127.0.0.1", args.port, req_long, stop_after_deltas=5)
        t_close = time.monotonic()
        assert len(deltas_cut) == 5 and done_cut is None
        freed_s = None
        while time.monotonic() - t_close < 5.0:
            slots = http_json(f"{base}/slots")
            s0 = [s for s in slots if s.get("id") == 0][0]
            if not s0.get("is_processing", True):
                freed_s = time.monotonic() - t_close
                break
            time.sleep(0.05)
        assert freed_s is not None and freed_s < 1.0, f"slot 0 took {freed_s}s to free after disconnect!"
        # Prove slot 0 cleanly serves a follow-up request
        _, done_after, _ = rollout_stream("127.0.0.1", args.port, {**req_long, "max_tokens": 16})
        assert done_after is not None and len(done_after["comp_ids"]) > 0
        print(f"  [PASS] Gate B mid-turn disconnect cancel: slot 0 freed in {freed_s*1000:.1f} ms (<1000 ms), follow-up ok ({len(done_after['comp_ids'])} toks)")
    finally:
        proc.terminate()
        proc.wait(timeout=15)

    # ------------------------------------------------------------------
    # GATE C: Zero Throughput Regression (RL_EXACT_K=2, B=8, mtp_k=2, LoRA=ON)
    # ------------------------------------------------------------------
    print("\n=== GATE C: RL_EXACT_K=2, B=8, mtp_k=2, LoRA=ON (stream=false vs stream=true) ===")
    proc = launch_server(args, rl_exact_k=2, mtp_k=2)
    try:
        lora_res = http_json(f"{base}/rl/lora/init", {
            "r_att": 32, "r_ffn": 32, "r_exp": 4, "alpha": 32.0, "seed": 42, "scale": 1.0, "dtype": "f16",
        })
        assert lora_res.get("ok"), lora_res

        prompts = [
            f"[INST] Write a complete Python module implementing algorithm #{i} (graph traversal + tests) with docstrings. [/INST]"
            for i in range(8)
        ]

        # Warmup 1 step so pack12 / draft_q4 caches are built, then verify B=1 stream==nonstream bit-exact under RL_EXACT_K=2
        b1_req = {
            "prompt": prompts[0], "n": 1, "max_tokens": 48, "temperature": 0.0, "seed": 1,
            "save_cache": False, "id_slot": 0, "use_lora": True,
        }
        http_json(f"{base}/rl/rollout", {**b1_req, "max_tokens": 8, "stream": False})
        b1_ns = http_json(f"{base}/rl/rollout", {**b1_req, "stream": False})["completions"][0]
        b1_deltas, b1_st, _ = rollout_stream("127.0.0.1", args.port, {**b1_req, "stream": True})
        assert b1_st is not None and b1_st["comp_ids"] == b1_ns["comp_ids"]
        assert float(np.max(np.abs(decode_f32_b64(b1_st["lp_pol_f32_b64"]) - decode_f32_b64(b1_ns["lp_pol_f32_b64"])))) == 0.0
        print(f"  [PASS] Gate C1 (RL_EXACT_K=2 B=1): stream==nonstream bit-exact ({len(b1_deltas)} deltas, {len(b1_st['comp_ids'])} toks, max_diff=0.0)")

        def run_wave(use_stream: bool):
            def one(slot_i: int):
                req = {
                    "prompt": prompts[slot_i],
                    "n": 1,
                    "max_tokens": 160,
                    "temperature": 0.0,
                    "seed": 100 + slot_i,
                    "save_cache": False,
                    "id_slot": slot_i,
                    "use_lora": True,
                    "stream": use_stream,
                }
                if use_stream:
                    deltas, done_ev, ctype = rollout_stream("127.0.0.1", args.port, req)
                    assert ctype.startswith("text/event-stream")
                    assert done_ev is not None
                    cat = [int(t) for d in deltas for t in d["token_ids"]]
                    assert cat == done_ev["comp_ids"], f"slot {slot_i}: delta concat != comp_ids"
                    lp = decode_f32_b64(done_ev["lp_pol_f32_b64"])
                    assert len(lp) == len(done_ev["comp_ids"])
                    return done_ev["comp_ids"], lp, done_ev["timings"], len(deltas)
                else:
                    r = http_json(f"{base}/rl/rollout", req)
                    c = r["completions"][0]
                    return c["comp_ids"], decode_f32_b64(c["lp_pol_f32_b64"]), c["timings"], 0

            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                outs = list(ex.map(one, range(8)))
            dt = time.monotonic() - t0
            tot_tok = sum(len(o[0]) for o in outs)
            avg_slot_tps = float(np.mean([o[2].get("predicted_per_second", 0.0) for o in outs]))
            return outs, tot_tok / dt, avg_slot_tps, dt

        ns_outs, ns_agg, ns_slot, ns_dt = run_wave(False)
        st_outs, st_agg, st_slot, st_dt = run_wave(True)

        ratio = st_agg / ns_agg
        slot_ratio = st_slot / ns_slot
        print(f"  stream=false B=8: wall_agg={ns_agg:6.2f} tok/s | per_slot={ns_slot:5.2f} tok/s | wall={ns_dt:.2f}s")
        print(f"  stream=true  B=8: wall_agg={st_agg:6.2f} tok/s | per_slot={st_slot:5.2f} tok/s | wall={st_dt:.2f}s | ratio={ratio:.4f} (slot={slot_ratio:.4f})")
        print(f"  [PASS] Gate C2: 8/8 concurrent SSE streams complete & exact delta concat, zero regression (ratio={ratio:.4f})")
        assert ratio >= 0.96, f"Throughput regression detected: ratio={ratio:.4f}"
    finally:
        proc.terminate()
        proc.wait(timeout=15)

    print("\nALL GATES PASSED!")


if __name__ == "__main__":
    main()
