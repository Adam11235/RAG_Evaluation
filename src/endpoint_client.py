"""Client for the LiteratureExplorer RAG endpoint with disk caching, backoff, and request budget."""

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from src.config import ROOT_DIR, Settings

COUNTER_FILE = ROOT_DIR / "outputs" / "request_counter.json"
CACHE_DIR = ROOT_DIR / "outputs" / "cache"


def _cache_key(route: str, payload: Dict[str, Any]) -> str:
    raw = json.dumps({"route": route, "payload": payload}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def extract_answer(payload: Any) -> str:
    """Extract assistant text from an OpenAI-compatible /v1/chat/completions response."""
    if not isinstance(payload, dict):
        return str(payload)
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        msg = choices[0].get("message") or {}
        if isinstance(msg, dict) and "content" in msg:
            return str(msg["content"] or "")
        if "text" in choices[0]:
            return str(choices[0]["text"] or "")
    for key in ("answer", "response", "content", "output"):
        if key in payload:
            return str(payload[key] or "")
    return json.dumps(payload, ensure_ascii=False)


def extract_contexts(payload: Any) -> List[str]:
    """Defensively extract retrieved text chunks from /v1/context regardless of exact JSON schema."""
    if payload is None:
        return []

    def _item_to_text(item: Any) -> Optional[str]:
        if isinstance(item, str):
            return item.strip() or None
        if isinstance(item, dict):
            for k in ("content", "text", "page_content", "chunk", "chunk_text", "passage", "snippet", "body"):
                val = item.get(k)
                if isinstance(val, str) and val.strip():
                    return val.strip()
                if isinstance(val, dict) and isinstance(val.get("text"), str):
                    return val["text"].strip()
            return json.dumps(item, ensure_ascii=False)
        return str(item)

    candidates = None
    if isinstance(payload, list):
        candidates = payload
    elif isinstance(payload, dict):
        for k in ("contexts", "chunks", "results", "documents", "data", "passages", "retrievalResults", "items"):
            if isinstance(payload.get(k), list):
                candidates = payload[k]
                break
        if candidates is None:
            for v in payload.values():
                if isinstance(v, list):
                    candidates = v
                    break

    if not candidates:
        return []
    out: List[str] = []
    for item in candidates:
        txt = _item_to_text(item)
        if txt:
            out.append(txt)
    return out


class RAGClient:
    def __init__(self, settings: Settings, use_cache: bool = True, timeout: int = 90):
        self.settings = settings
        self.use_cache = use_cache
        self.timeout = timeout
        self._lock = threading.Lock()
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        COUNTER_FILE.parent.mkdir(parents=True, exist_ok=True)

    def _increment_counter(self) -> int:
        with self._lock:
            count = 0
            if COUNTER_FILE.exists():
                try:
                    count = json.loads(COUNTER_FILE.read_text(encoding="utf-8")).get("total_requests", 0)
                except Exception:
                    count = 0
            if count >= self.settings.rag_max_total_requests:
                raise RuntimeError(
                    f"Request budget reached ({count}/{self.settings.rag_max_total_requests}). "
                    "Use cached responses or review your query count."
                )
            count += 1
            COUNTER_FILE.write_text(json.dumps({"total_requests": count}, indent=2), encoding="utf-8")
            return count

    def _post(
        self,
        route: str,
        payload: Dict[str, Any],
        use_cache: Optional[bool] = None,
        max_retries: int = 4,
        custom_headers: Optional[Dict[str, str]] = None,
        raw_body: Optional[str] = None,
    ) -> Dict[str, Any]:
        effective_cache = self.use_cache if use_cache is None else use_cache
        cache_path = CACHE_DIR / f"{_cache_key(route, payload)}.json"

        if effective_cache and raw_body is None and custom_headers is None and cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            cached["from_cache"] = True
            return cached

        url = f"{self.settings.rag_base_url}{route}"
        headers = custom_headers if custom_headers is not None else {
            "Authorization": f"Bearer {self.settings.rag_api_key}",
            "Content-Type": "application/json",
        }

        last_error: Optional[str] = None
        for attempt in range(max_retries + 1):
            self._increment_counter()
            t0 = time.perf_counter()
            try:
                if raw_body is not None:
                    resp = requests.post(url, headers=headers, data=raw_body, timeout=self.timeout)
                else:
                    resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                if resp.status_code in (429, 502, 503, 504) and attempt < max_retries:
                    wait_s = min(30, 3 * (2 ** attempt))
                    time.sleep(wait_s)
                    continue

                try:
                    body = resp.json()
                except Exception:
                    body = resp.text

                record = {
                    "route": route,
                    "request_payload": payload if raw_body is None else raw_body,
                    "status_code": resp.status_code,
                    "elapsed_ms": elapsed_ms,
                    "response": body,
                    "error": None if resp.ok else f"HTTP {resp.status_code}",
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "from_cache": False,
                }
                if effective_cache and resp.ok and raw_body is None and custom_headers is None:
                    cache_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
                return record
            except requests.RequestException as exc:
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                last_error = str(exc)
                if attempt < max_retries:
                    time.sleep(min(30, 3 * (2 ** attempt)))
                    continue
                return {
                    "route": route,
                    "request_payload": payload if raw_body is None else raw_body,
                    "status_code": None,
                    "elapsed_ms": elapsed_ms,
                    "response": None,
                    "error": last_error,
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "from_cache": False,
                }

        return {
            "route": route,
            "request_payload": payload,
            "status_code": None,
            "elapsed_ms": None,
            "response": None,
            "error": last_error or "Max retries exceeded",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "from_cache": False,
        }

    def chat(self, question: str, use_cache: Optional[bool] = None) -> Dict[str, Any]:
        payload = {"messages": [{"role": "user", "content": question}]}
        return self._post("/v1/chat/completions", payload, use_cache=use_cache)

    def context(self, query: str, use_cache: Optional[bool] = None) -> Dict[str, Any]:
        payload = {"query": query}
        return self._post("/v1/context", payload, use_cache=use_cache)

    def raw_request(
        self,
        route: str,
        payload: Optional[Dict[str, Any]] = None,
        raw_body: Optional[str] = None,
        custom_headers: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Uncached raw call for edge-case & error-handling tests."""
        return self._post(
            route=route,
            payload=payload or {},
            use_cache=False,
            max_retries=1,
            custom_headers=custom_headers,
            raw_body=raw_body,
        )
