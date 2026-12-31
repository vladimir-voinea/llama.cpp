#!/usr/bin/env python3
"""
Zero-Loss Live `gpu1:18920` State Rehydrator for `dgx5:8912` (`dist_worker.py`).

While `dgx5:8912` is paused (`POST /pause {"unload_engine": false}`) at `requests_processing == 0`,
swapping/restarting `gpu1:18920` onto a newly optimized `llama-server` binary requires restoring:
  1. Exact active LoRA GGUF (`/mnt/models/.glimmer_bench_cache/active_lora_live.gguf`, `scale=1.0`)
  2. Every unique raw PNG blob across `live_omp_sessions_glimmer/rsid_*/r*/blobs/*` via `POST /rl/encode_image`
     (which hashes raw image bytes deterministically via 64-bit FNV-1a -> bit-identical `mm_id`s!)
before calling `POST http://127.0.0.1:8912/resume`.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import glob
import json
import os
import time
import urllib.request
from typing import Any


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 180.0) -> Any:
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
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


def fnv1a_64_hex(raw: bytes) -> str:
    h = 0xCBF29CE484222325
    for b in raw:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-url", required=True, help="e.g. http://gpu1:18920")
    ap.add_argument("--lora-path-on-server", default="/mnt/models/.glimmer_bench_cache/active_lora_live.gguf")
    ap.add_argument("--blobs-glob", default="~/vr-harbor-intake/live_omp_sessions_glimmer/rsid_*/r*/blobs/*")
    args = ap.parse_args()

    base = args.llama_url.rstrip("/")
    t0 = time.monotonic()
    h = _http_json(f"{base}/health", timeout=10.0)
    assert h.get("status") == "ok", f"unhealthy server: {h}"

    # 1. Load active LoRA directly from gpu1 SSD path (<0.5s!)
    lr = _http_json(f"{base}/rl/lora/load", {"path": args.lora_path_on_server, "scale": 1.0})
    assert lr.get("ok"), f"/rl/lora/load failed: {lr}"
    print(f"[rehydrate] LoRA loaded in {time.monotonic()-t0:.2f}s: {lr}", flush=True)

    # 2. Deduplicate raw blob files by content FNV-1a 64-bit hash and re-encode in parallel
    files = sorted(glob.glob(os.path.expanduser(args.blobs_glob)))
    by_hash: dict[str, bytes] = {}
    for fp in files:
        if not os.path.isfile(fp):
            continue
        raw = open(fp, "rb").read()
        if not raw:
            continue
        by_hash[fnv1a_64_hex(raw)] = raw

    t_img = time.monotonic()

    def _enc_one(item: tuple[str, bytes]) -> str:
        exp_id, raw = item
        res = _http_json(
            f"{base}/rl/encode_image",
            {"image_b64": base64.b64encode(raw).decode("ascii"), "cache_only": True},
        )
        assert res.get("ok") and res.get("mm_id") == exp_id, f"mm_id mismatch: expected {exp_id}, got {res}"
        return exp_id

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        encoded_ids = list(ex.map(_enc_one, by_hash.items()))

    print(
        f"[rehydrate] re-encoded {len(encoded_ids)}/{len(by_hash)} unique blobs (from {len(files)} slot files) "
        f"in {time.monotonic()-t_img:.2f}s — ALL mm_ids verified bit-identical!",
        flush=True,
    )


if __name__ == "__main__":
    main()
