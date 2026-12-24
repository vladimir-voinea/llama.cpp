#!/usr/bin/env python3
"""Drop-in External RL Engine Client for Volta Baton `llama-server` (V100-SXM2-32GB).

Provides a clean Python interface matching `ink_rl`'s Baton GRPO/OPD/TIS loop
(`train_glimmer_colab.py` / Glimmer Track 3 RSI) without touching `ink_rl/` core:
  - `init_lora(...)` / `load_lora(...)` / `export_lora(...)`
  - `set_steering(...)` / `clear_steering()`
  - `rollout(...)` -> `(prompt_ids, comp_ids, lp_pol, lp_smp, lora_version)`
  - `teacher_lp(...)` -> `NO_LORA` (or active-LoRA) exact target logprobs + optional steering
  - `baton_step(...)` -> native C++/CUDA 52-layer Baton backward + FP32 AdamW + in-place FP16 sync
  - `fd_grad_check(...)` -> live 52-layer central finite-difference gradient check
"""

from __future__ import annotations

import array
import base64
import json
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence


def _b64_f32(vals: Sequence[float]) -> str:
    buf = array.array("f", vals)
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _unb64_f32(b64: str) -> List[float]:
    if not b64:
        return []
    raw = base64.b64decode(b64)
    buf = array.array("f")
    buf.frombytes(raw)
    return list(buf)


def _b64_u8(vals: Sequence[int]) -> str:
    return base64.b64encode(bytes(1 if v else 0 for v in vals)).decode("ascii")


@dataclass
class RolloutResult:
    prompt_ids: List[int]
    comp_ids: List[int]
    lp_pol: List[float]
    lp_smp: List[float]
    text: str
    lora_version: int
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BatonEpisode:
    ids: List[int]
    train_mask: List[int]
    lp_pol: Optional[List[float]] = None
    lp_smp: Optional[List[float]] = None
    adv: Optional[List[float]] = None
    mm_spans: Optional[List[Dict[str, Any]]] = None

    def to_payload(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "ids": [int(x) for x in self.ids],
            "train_mask_b64": _b64_u8(self.train_mask),
        }
        if self.lp_pol is not None:
            d["lp_pol_f32_b64"] = _b64_f32(self.lp_pol)
        if self.lp_smp is not None:
            d["lp_smp_f32_b64"] = _b64_f32(self.lp_smp)
        if self.adv is not None:
            d["adv_f32_b64"] = _b64_f32(self.adv)
        if self.mm_spans:
            d["mm_spans"] = self.mm_spans
        return d


class LlamaCppBatonClient:
    """Lightweight stdlib-only HTTP client for `llama-server` Volta Baton RL endpoints."""

    def __init__(self, base_url: str = "http://127.0.0.1:8097", timeout: float = 600.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        # Bypass local HTTP_PROXY for direct LAN/loopback URLs
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _req(self, method: str, path: str, body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers={"Content-Type": "application/json"} if data is not None else {},
            method=method,
        )
        with self._opener.open(req, timeout=self.timeout) as resp:
            raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}

    def health(self) -> Dict[str, Any]:
        return self._req("GET", "/health")

    def init_lora(
        self,
        r_att: int = 32,
        r_ffn: int = 32,
        r_exp: int = 0,
        alpha: Optional[float] = None,
        seed: int = 42,
        scale: float = 1.0,
        dtype: str = "f16",
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "r_att": int(r_att),
            "r_ffn": int(r_ffn),
            "r_exp": int(r_exp),
            "seed": int(seed),
            "scale": float(scale),
            "dtype": dtype,
        }
        if alpha is not None:
            payload["alpha"] = float(alpha)
        res = self._req("POST", "/rl/lora/init", payload)
        if not res.get("ok"):
            raise RuntimeError(f"/rl/lora/init failed: {res}")
        return res

    def load_lora(self, path: str, scale: Optional[float] = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"path": path}
        if scale is not None:
            payload["scale"] = float(scale)
        res = self._req("POST", "/rl/lora/load", payload)
        if not res.get("ok"):
            raise RuntimeError(f"/rl/lora/load failed: {res}")
        return res

    def export_lora(self, path: str) -> Dict[str, Any]:
        res = self._req("POST", "/rl/lora/export", {"path": path})
        if not res.get("ok"):
            raise RuntimeError(f"/rl/lora/export failed: {res}")
        return res

    def set_steering(self, layer_vectors: Dict[int, Sequence[float]]) -> Dict[str, Any]:
        enc = {str(int(il)): _b64_f32(vec) for il, vec in layer_vectors.items()}
        res = self._req("POST", "/rl/steering/set", {"steering_vectors": enc})
        if not res.get("ok"):
            raise RuntimeError(f"/rl/steering/set failed: {res}")
        return res

    def clear_steering(self) -> Dict[str, Any]:
        res = self._req("POST", "/rl/steering/set", {"steering_vectors": {}})
        if not res.get("ok"):
            raise RuntimeError(f"/rl/steering/set clear failed: {res}")
        return res

    def rollout(
        self,
        prompt: Optional[str] = None,
        prompt_ids: Optional[Sequence[int]] = None,
        max_tokens: int = 128,
        temperature: float = 0.8,
        top_p: float = 0.95,
        top_k: int = 0,
        seed: Optional[int] = None,
        id_slot: Optional[int] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> RolloutResult:
        payload: Dict[str, Any] = {
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": int(top_k),
        }
        if prompt_ids is not None:
            payload["prompt_ids"] = [int(x) for x in prompt_ids]
        elif prompt is not None:
            payload["prompt"] = prompt
        else:
            raise ValueError("Provide prompt or prompt_ids")
        if seed is not None:
            payload["seed"] = int(seed)
        if id_slot is not None:
            payload["id_slot"] = int(id_slot)
        if extra:
            payload.update(extra)
        res = self._req("POST", "/rl/rollout", payload)
        if not res.get("ok") or not res.get("completions"):
            raise RuntimeError(f"/rl/rollout failed: {res}")
        c0 = res["completions"][0]
        return RolloutResult(
            prompt_ids=[int(x) for x in res.get("prompt_ids", [])],
            comp_ids=[int(x) for x in c0["comp_ids"]],
            lp_pol=_unb64_f32(c0.get("lp_pol_f32_b64", "")),
            lp_smp=_unb64_f32(c0.get("lp_smp_f32_b64", "")),
            text=c0.get("text", c0.get("content", "")),
            lora_version=int(res.get("lora_version", 0)),
            raw=res,
        )

    def rollout_group(
        self,
        prompt: Optional[str] = None,
        prompt_ids: Optional[Sequence[int]] = None,
        n: int = 4,
        max_tokens: int = 128,
        temperature: float = 0.8,
        top_p: float = 0.95,
        top_k: int = 0,
        seed: Optional[int] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> List[RolloutResult]:
        payload: Dict[str, Any] = {
            "n": int(n),
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": int(top_k),
        }
        if prompt_ids is not None:
            payload["prompt_ids"] = [int(x) for x in prompt_ids]
        elif prompt is not None:
            payload["prompt"] = prompt
        else:
            raise ValueError("Provide prompt or prompt_ids")
        if seed is not None:
            payload["seed"] = int(seed)
        if extra:
            payload.update(extra)
        res = self._req("POST", "/rl/rollout", payload)
        if not res.get("ok") or not res.get("completions"):
            raise RuntimeError(f"/rl/rollout failed: {res}")
        pids = [int(x) for x in res.get("prompt_ids", [])]
        lv = int(res.get("lora_version", 0))
        return [
            RolloutResult(
                prompt_ids=pids,
                comp_ids=[int(x) for x in c["comp_ids"]],
                lp_pol=_unb64_f32(c.get("lp_pol_f32_b64", "")),
                lp_smp=_unb64_f32(c.get("lp_smp_f32_b64", "")),
                text=c.get("text", c.get("content", "")),
                lora_version=lv,
                raw=c,
            )
            for c in res["completions"]
        ]

    def teacher_lp(
        self,
        ids: Sequence[int],
        train_mask: Optional[Sequence[int]] = None,
        use_lora: bool = False,
        leg_len: int = 512,
        steering_vectors: Optional[Dict[int, Sequence[float]]] = None,
    ) -> List[float]:
        payload: Dict[str, Any] = {
            "ids": [int(x) for x in ids],
            "use_lora": bool(use_lora),
            "leg_len": int(leg_len),
        }
        if train_mask is not None:
            payload["train_mask_b64"] = _b64_u8(train_mask)
        if steering_vectors:
            payload["steering_vectors"] = {
                str(int(il)): _b64_f32(vec) for il, vec in steering_vectors.items()
            }
        res = self._req("POST", "/rl/teacher_lp", payload)
        if not res.get("ok"):
            raise RuntimeError(f"/rl/teacher_lp failed: {res}")
        return _unb64_f32(res["teacher_lp_f32_b64"])

    def baton_step(
        self,
        episodes: Iterable[BatonEpisode],
        *,
        ntok_total: Optional[int] = None,
        leg_len: int = 512,
        tis: float = 2.0,
        use_is: bool = True,
        lr: float = 3e-5,
        beta1: float = 0.9,
        beta2: float = 0.95,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        max_grad_norm: float = 1.0,
        do_step: bool = True,
        zero_grad_before: bool = True,
        reset_opt: bool = False,
    ) -> Dict[str, Any]:
        ep_list = [e.to_payload() for e in episodes]
        payload: Dict[str, Any] = {
            "episodes": ep_list,
            "leg_len": int(leg_len),
            "tis": float(tis),
            "use_is": bool(use_is),
            "lr": float(lr),
            "beta1": float(beta1),
            "beta2": float(beta2),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
            "max_grad_norm": float(max_grad_norm),
            "do_step": bool(do_step),
            "zero_grad_before": bool(zero_grad_before),
            "reset_opt": bool(reset_opt),
        }
        if ntok_total is not None:
            payload["ntok_total"] = int(ntok_total)
        res = self._req("POST", "/rl/baton_step", payload)
        if not res.get("ok"):
            raise RuntimeError(f"/rl/baton_step failed: {res}")
        return res

    def fd_grad_check(
        self,
        ids: Sequence[int],
        train_mask: Sequence[int],
        adv: Sequence[float],
        leg_len: int = 512,
        fd_eps: float = 2e-2,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "ids": [int(x) for x in ids],
            "train_mask_b64": _b64_u8(train_mask),
            "adv_f32_b64": _b64_f32(adv),
            "leg_len": int(leg_len),
            "fd_eps": float(fd_eps),
        }
        res = self._req("POST", "/rl/baton_fd_check", payload)
        if not res.get("ok"):
            raise RuntimeError(f"/rl/baton_fd_check failed: {res}")
        return res
