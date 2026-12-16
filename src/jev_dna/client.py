"""Minimal async client for Jev System One plus the JevDNA request builders.

The API key is read only from the TYPESAFE_API_KEY environment variable.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import random
import time
import uuid
from dataclasses import dataclass, field

import httpx

from .traits import STYLE_NOTE, TRAIT_KEYS, trait_questions

API_URL = "https://api.typesafe.ai/v1/systemone"
MODEL = "jev-latest"
USD_PER_INPUT_TOKEN = 0.042 / 1_000_000  # docs.typesafe.ai/models: output tokens are free
RETRY_STATUS = {429, 500, 502, 503, 529}


class JevError(RuntimeError):
    pass


@dataclass
class Request:
    state: object
    questions: dict[str, dict]
    assets: dict[str, dict] = field(default_factory=dict)

    def body(self) -> dict:
        body = {"model": MODEL, "state": self.state, "questions": self.questions}
        if self.assets:
            body["assets"] = self.assets
        return body


def req_fingerprint(req: Request, model: str = MODEL) -> str:
    """Canonical SHA-256 fingerprint of a Jev request (including model and image contents)."""
    key_map: dict[str, str] = {}
    canon_assets: dict[str, dict] = {}
    for key, asset in sorted(req.assets.items()):
        digest = hashlib.sha256(json.dumps(asset, sort_keys=True).encode()).hexdigest()[:12]
        cname = f"asset_{digest}"
        key_map[key] = cname
        canon_assets[cname] = asset

    def _canon(obj):
        if isinstance(obj, str):
            out = obj
            for old, new in key_map.items():
                out = out.replace(old, new)
            return out
        if isinstance(obj, list):
            return [_canon(x) for x in obj]
        if isinstance(obj, dict):
            return {k: _canon(v) for k, v in obj.items()}
        return obj

    payload = {"model": model, "state": _canon(req.state), "questions": _canon(req.questions), "assets": canon_assets}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


@dataclass
class Response:
    model: str
    answers: dict[str, dict]
    input_tokens: int
    output_tokens: int
    latency_s: float

    @property
    def cost_usd(self) -> float:
        return self.input_tokens * USD_PER_INPUT_TOKEN

    def usage(self) -> dict:
        return {
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "latency_s": round(self.latency_s, 3),
            "cost_usd": round(self.cost_usd, 6),
            "questions": len(self.answers),
        }


def has_api_key() -> bool:
    return bool(os.environ.get("TYPESAFE_API_KEY"))


class JevClient:
    def __init__(self, concurrency: int = 12, timeout: float = 60.0, max_retries: int = 6):
        key = os.environ.get("TYPESAFE_API_KEY")
        if not key:
            raise JevError("TYPESAFE_API_KEY is not set; export it to run live queries, or use the recorded data/ replay.")
        self._headers = {
            "Authorization": f"Bearer {key}",
            "TypeSafe-Danger-Zone-Images": "true",
            "Content-Type": "application/json",
        }
        self._sem = asyncio.Semaphore(concurrency)
        self._timeout = timeout
        self._retries = max_retries
        self._http: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "JevClient":
        self._http = httpx.AsyncClient(timeout=self._timeout, headers=self._headers)
        return self

    async def __aexit__(self, *exc) -> None:
        assert self._http is not None
        await self._http.aclose()

    async def ask(self, req: Request) -> Response:
        assert self._http is not None, "use `async with JevClient() as jev:`"
        async with self._sem:
            for attempt in range(self._retries + 1):
                t0 = time.perf_counter()
                try:
                    r = await self._http.post(API_URL, json=req.body())
                except httpx.TransportError as e:
                    if attempt == self._retries:
                        raise JevError(f"network error after {attempt + 1} attempts: {e}") from e
                else:
                    if r.status_code == 200:
                        data = r.json()
                        usage = data.get("usage", {})
                        return Response(data["model"], data["answers"], usage.get("input_tokens", 0),
                                        usage.get("output_tokens", 0), time.perf_counter() - t0)
                    if r.status_code not in RETRY_STATUS or attempt == self._retries:
                        raise JevError(f"Jev returned HTTP {r.status_code}: {r.text[:500]}")
                await asyncio.sleep(min(20.0, 0.5 * 2**attempt) * (0.5 + random.random()))
        raise AssertionError("unreachable")


def ask_once(req: Request) -> Response:
    """Send one request from synchronous code (CLI commands, HTTP handler threads)."""
    async def run() -> Response:
        async with JevClient(concurrency=1) as jev:
            return await jev.ask(req)
    return asyncio.run(run())


def image_asset(png: bytes) -> tuple[str, dict]:
    ref = f"img-{uuid.uuid4()}"
    return ref, {"type": "image", "format": "png", "data_base64": base64.b64encode(png).decode("ascii")}


def dna_request_image(png: bytes) -> Request:
    ref, asset = image_asset(png)
    return Request({"note": STYLE_NOTE, "icon": ref}, trait_questions("icon"), {ref: asset})


def dna_request_text(description: str) -> Request:
    state = {"note": STYLE_NOTE, "icon": f"An icon described in words: {description}"}
    return Request(state, trait_questions("icon"))


def dna_request_batch(pngs: list[bytes]) -> Request:
    """One request scoring every trait for several glyphs: len(pngs) * 16 nouls."""
    icons, assets, questions = {}, {}, {}
    for i, png in enumerate(pngs):
        ref, asset = image_asset(png)
        icons[f"g{i}"] = ref
        assets[ref] = asset
        questions |= trait_questions(f"icons.g{i}", prefix=f"g{i}.")
    return Request({"note": STYLE_NOTE, "icons": icons}, questions, assets)


def parse_dna(answers: dict[str, dict], prefix: str = "") -> list[float]:
    return [float(answers[f"{prefix}{k}"]["noul"]) for k in TRAIT_KEYS]
