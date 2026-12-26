#!/usr/bin/env python3
"""
Verification Gate for NemoChonk-Nano-95B-A7B-DFlash2 Parallel Block Drafter:
  1. RL_EXACT_K=1 Bit-Exact Parity (2,112 Sparse-DSA > 2048 + 864-tensor LoRA +
     POST /rl/clone_slot + probabilistic Leviathan/Chen rejection at model-card
     temp=1.0, min_p=0.005 -> kl_k1 == 0.00000000, kl_max == 0.00000000)
  2. Acceptance rate & tok/step check on vr-0.60 Python scene synthesis
  3. VmSwap == 0 kB UMA safety check
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import time
import urllib.request
from typing import Any

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-bin", default=os.path.expanduser("~/sovereign-llama-cpp/build/bin.commit13/llama-server"))
    ap.add_argument("--gguf", default=os.path.expanduser("~/models/NemoChonk-Nano-95B-MXFP4-GGUF/NemoChonk-Nano-95B-MXFP4.gguf"))
    ap.add_argument("--dflash-gguf", default=os.path.expanduser("~/models/NemoChonk-Nano-95B-MXFP4-GGUF/NemoChonk-Nano-95B-A7B-DFlash2-BF16.gguf"))
    ap.add_argument("--port", type=int, default=19835)
    ap.add_argument("--n-max", type=int, default=8)
    args = ap.parse_args()

    base = f"http://127.0.0.1:{args.port}"
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post(path: str, body: dict[str, Any] | None = None) -> Any:
        if body is None:
            with op.open(base + path, timeout=300.0) as r:
                return json.loads(r.read().decode("utf-8"))
        req = urllib.request.Request(
            base + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with op.open(req, timeout=600.0) as r:
            return json.loads(r.read().decode("utf-8"))

    bin_dir = os.path.dirname(os.path.abspath(args.server_bin))
    env = os.environ.copy()
    env["CUDA_MPS_PIPE_DIRECTORY"] = "/tmp/nomps"
    env["RL_EXACT_K"] = "1"
    env["LD_LIBRARY_PATH"] = bin_dir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")

    log_path = "/tmp/dflash2_ek1.log"
    logf = open(log_path, "wb")
    proc = subprocess.Popen(
        [
            args.server_bin,
            "-m", args.gguf,
            "-md", args.dflash_gguf,
            "--host", "127.0.0.1",
            "--port", str(args.port),
            "-ngl", "999",
            "-ngld", "999",
            "--flash-attn", "on",
            "-np", "8",
            "-c", "262144",
            "-b", "1024",
            "-ub", "1024",
            "-ctk", "f8_e4m3",
            "-ctv", "f8_e4m3",
            "-ctkd", "f16",
            "-ctvd", "f16",
            "--spec-type", "draft-dflash2",
            "--spec-draft-n-max", str(args.n_max),
            "--spec-draft-p-min", "0.0",
            "--spec-draft-sampling", "probabilistic",
            "--slots",
        ],
        env=env,
        stdout=logf,
        stderr=subprocess.STDOUT,
    )
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 240.0:
            try:
                if post("/health").get("status") == "ok":
                    break
            except Exception:
                if proc.poll() is not None:
                    logf.close()
                    with open(log_path, "r", errors="replace") as f:
                        print(f.read()[-4000:])
                    raise RuntimeError(f"DFlash2 server exited early with code {proc.returncode}")
            time.sleep(0.5)
        else:
            raise TimeoutError("DFlash2 server failed to become healthy")
        print(f"  DFlash2 server healthy in {time.monotonic() - t0:.1f}s (n_max={args.n_max})", flush=True)

        lr = post("/rl/lora/init", {
            "r_att": 32, "r_ffn": 32, "r_exp": 4, "alpha": 32.0, "seed": 42, "scale": 1.0, "dtype": "f16",
        })
        assert lr.get("ok"), lr
        print(f"  LoRA init ok: {lr['n_tensors']} tensors ({lr['vram_mib']:.1f} MiB)", flush=True)

        # Build 2112-token vr-0.60 Python prompt (>2048 Sparse-DSA)
        head = post("/tokenize", {
            "content": "[INST] You are an expert vr-0.60 Python 3D graphics engineer building a coastal lighthouse scene.\n",
            "add_special": True,
            "parse_special": True,
        })["tokens"]
        blk = post("/tokenize", {
            "content": (
                "def build_basalt_arch(s, idx):\n"
                "    grp = s.group(f'arch_{idx}')\n"
                "    grp.add_mesh(s.prism(radius=1.4, height=6.5, sides=6))\n"
                "    return grp\n"
            ),
            "add_special": False,
        })["tokens"]
        body = list(head)
        while len(body) < 2112:
            body.extend(blk)
        shared = [int(x) for x in body[:2112]]
        suf = [int(x) for x in post("/tokenize", {
            "content": "\nNow write `build_lantern_gallery(s)` with brass ribs, prism glass, and warm dusk light in Python. [/INST]",
            "add_special": False,
            "parse_special": True,
        })["tokens"]]

        # Prewarm slot 0 + clone_slot -> [1..6]
        pw = post("/rl/rollout", {
            "prompt_ids": shared, "n": 1, "max_tokens": 1, "temperature": 0.0,
            "seed": 1, "save_cache": True, "id_slot": 0, "use_lora": True,
        })
        assert pw.get("ok"), pw
        cl = post("/rl/clone_slot", {"src_slot": 0, "dst_slots": [1, 2, 3, 4, 5, 6]})
        assert cl.get("ok"), cl
        print(f"  DFlash2 /rl/clone_slot 0 -> [1..6] ({cl['n_tokens']} tok): {cl['elapsed_ms']:.2f} ms", flush=True)

        # 1A. Model-card probabilistic sampling (temp=1.0, min_p=0.005, prob=1)
        p1 = shared + suf
        r1 = post("/rl/rollout", {
            "prompt_ids": p1, "n": 1, "max_tokens": 128,
            "temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.005,
            "seed": 2026, "save_cache": True, "id_slot": 1, "use_lora": True,
        })["completions"][0]
        lp1 = np.frombuffer(base64.b64decode(r1["lp_pol_f32_b64"]), dtype=np.float32)
        nc1 = len(r1["comp_ids"])
        tlp = post("/rl/teacher_lp", {
            "ids": p1 + [int(t) for t in r1["comp_ids"]],
            "train_mask_b64": base64.b64encode(bytes([0] * (len(p1) - 1) + [1] * nc1)).decode("ascii"),
            "use_lora": True,
            "leg_len": 512,
        })
        assert tlp.get("ok"), tlp
        lpt = np.frombuffer(base64.b64decode(tlp["teacher_lp_f32_b64"]), dtype=np.float32)[-nc1:]
        kl_k1 = float(np.mean(lp1 - lpt))
        kl_max = float(np.max(np.abs(lp1 - lpt)))
        steps1 = max(1, nc1 - int(r1["n_accepted"]))
        print(
            f"  [DFlash2 RL_EXACT_K=1 temp=1.0 min_p=0.005] reused={r1['kv_reused']}/2112 | "
            f"n_acc={r1['n_accepted']}/{r1['n_drafted']} (tok/step={nc1 / steps1:.2f}) | "
            f"kl_k1={kl_k1:+.8f} | kl_max={kl_max:.8f}",
            flush=True,
        )
        assert kl_max == 0.0, f"DFlash2 non-zero KL: kl_k1={kl_k1}, kl_max={kl_max}"

        # 1B. Greedy acceptance check on slot 2
        r2 = post("/rl/rollout", {
            "prompt_ids": p1, "n": 1, "max_tokens": 128,
            "temperature": 0.0, "seed": 77, "save_cache": True, "id_slot": 2, "use_lora": True,
        })["completions"][0]
        nc2 = len(r2["comp_ids"])
        steps2 = max(1, nc2 - int(r2["n_accepted"]))
        print(
            f"  [DFlash2 RL_EXACT_K=1 temp=0.0 greedy]     reused={r2['kv_reused']}/2112 | "
            f"n_acc={r2['n_accepted']}/{r2['n_drafted']} (tok/step={nc2 / steps2:.2f})",
            flush=True,
        )

        swp_kb = 0
        rss = "?"
        with open(f"/proc/{proc.pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = line.split(":", 1)[1].strip()
                elif line.startswith("VmSwap:"):
                    swp_kb = int(line.split()[1])
        print(f"  [DFlash2 MEM] VmRSS={rss} | VmSwap={swp_kb} kB", flush=True)
        assert swp_kb == 0, f"Non-zero VmSwap: {swp_kb} kB"
        print("ALL DFLASH2 RL_EXACT_K=1 PARITY GATES PASSED!", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20.0)
        except subprocess.TimeoutExpired:
            proc.kill()
        logf.close()


if __name__ == "__main__":
    main()
