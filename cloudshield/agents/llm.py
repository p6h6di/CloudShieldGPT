"""LLM backend for the analysis agents.

Three backends, one interface:

  GeminiBackend    — calls the Gemini API (Google AI Studio) when GEMINI_API_KEY
                     is present. Sized for the **free tier**: a shared rate
                     limiter grants whole incidents rather than individual
                     calls, so a report is never half-model and half-heuristic,
                     and the pipeline silently keeps running on the offline
                     reasoner once the minute's or the day's quota is spent.
  ClaudeBackend    — the same contract against the Anthropic API, kept for
                     runs that have an ANTHROPIC_API_KEY.
  OfflineReasoner  — a deterministic evidence-composition engine used when no
                     key is configured, so the whole pipeline runs offline and
                     reproducibly.

The offline reasoner is *not* a language model and is never presented as one.
It composes its narrative strictly from values the upstream models actually
produced (class probabilities, saliency, DAEG paths, retrieved technique
cards). Every finding records which backend generated it, and the evaluation
reports that field, so a run's provenance is never ambiguous — including when
a single incident mixes model-written and deterministic findings.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any


@dataclass
class LLMResponse:
    text: str
    payload: dict[str, Any]
    backend: str
    model: str | None = None
    usage: dict | None = None


class Backend:
    name = "base"

    def complete(self, system: str, prompt: str, schema_hint: dict | None = None) -> LLMResponse:
        raise NotImplementedError

    @property
    def is_llm(self) -> bool:
        return False

    def begin_incident(self, calls: int) -> bool:
        """Reserve `calls` model requests for one incident.

        Backends with a quota use this to decide *per incident* rather than per
        call, so every agent on a given incident is served by the same reasoner.
        Unmetered backends simply accept.
        """
        return True

    def quota(self) -> dict[str, Any]:
        return {}


# --------------------------------------------------------------------------
# free-tier accounting
# --------------------------------------------------------------------------
class _FreeTierLimiter:
    """Requests-per-minute and requests-per-day budget with a 429 cooldown.

    Deliberately non-blocking: the replay loop is on a latency budget, so a
    request that cannot be served now is refused and the caller degrades to the
    deterministic path rather than sleeping on the pipeline's critical path.
    """

    def __init__(self, rpm: int, rpd: int) -> None:
        self.rpm = max(1, int(rpm))
        self.rpd = max(1, int(rpd))
        self._lock = threading.Lock()
        self._minute: list[float] = []   # request timestamps inside the window
        self._day_count = 0
        self._day_start = time.time()
        self._cooldown_until = 0.0
        self.refused = 0
        self.served = 0

    def _prune(self, now: float) -> None:
        cutoff = now - 60.0
        self._minute = [t for t in self._minute if t > cutoff]
        if now - self._day_start >= 86_400.0:
            self._day_start = now
            self._day_count = 0

    def try_acquire(self, n: int = 1) -> bool:
        now = time.time()
        with self._lock:
            self._prune(now)
            if now < self._cooldown_until:
                self.refused += n
                return False
            if len(self._minute) + n > self.rpm or self._day_count + n > self.rpd:
                self.refused += n
                return False
            self._minute.extend([now] * n)
            self._day_count += n
            self.served += n
            return True

    def penalise(self, seconds: float) -> None:
        """Called after a rate-limit error: stop asking for a while."""
        with self._lock:
            self._cooldown_until = max(self._cooldown_until, time.time() + seconds)

    def snapshot(self) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            self._prune(now)
            return {
                "requests_per_minute": self.rpm,
                "requests_per_day": self.rpd,
                "used_this_minute": len(self._minute),
                "used_today": self._day_count,
                "served": self.served,
                "refused": self.refused,
                "cooling_down_s": max(0.0, round(self._cooldown_until - now, 1)),
            }


class GeminiBackend(Backend):
    """Gemini (Google AI Studio) backend, sized for the free tier."""

    name = "gemini"

    def __init__(
        self,
        model: str = "gemini-flash-lite-latest",
        max_tokens: int = 1400,
        temperature: float = 0.2,
        rpm: int = 10,
        rpd: int = 200,
        timeout_s: float = 30.0,
        thinking_budget: int | None = None,
        api_key: str | None = None,
    ) -> None:
        try:
            from google import genai  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "google-genai SDK not installed; run pip install google-genai"
            ) from exc
        from google import genai
        from google.genai import types

        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set")

        self._types = types
        self.client = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(timeout=int(timeout_s * 1000)),
        )
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        # Thinking models reason before answering unless told not to. The agents
        # want one small JSON object on a per-incident latency budget, so it is
        # disabled by default. Models that never think (the -lite family) reject
        # the field outright, so the first such rejection turns it off for good.
        self.thinking_budget = thinking_budget
        self._send_thinking = thinking_budget is not None
        self.limiter = _FreeTierLimiter(rpm=rpm, rpd=rpd)
        self._grant = 0
        self._grant_lock = threading.Lock()

    @property
    def is_llm(self) -> bool:
        return True

    def begin_incident(self, calls: int) -> bool:
        granted = self.limiter.try_acquire(calls)
        with self._grant_lock:
            self._grant = calls if granted else 0
        return granted

    def quota(self) -> dict[str, Any]:
        return self.limiter.snapshot() | {"model": self.model}

    def complete(self, system: str, prompt: str, schema_hint: dict | None = None) -> LLMResponse:
        with self._grant_lock:
            if self._grant <= 0:
                # Out of budget for this incident: report the deterministic
                # backend so the finding's provenance stays truthful.
                return LLMResponse(text="", payload={}, backend="offline", model=None)
            self._grant -= 1

        if schema_hint:
            prompt += (
                "\n\nRespond with a single JSON object and nothing else, matching this shape:\n"
                + json.dumps(schema_hint, indent=2)
            )
        try:
            try:
                resp = self._generate(system, prompt)
            except Exception as exc:
                if not (self._send_thinking and _rejects_thinking(exc)):
                    raise
                # This model does not take a thinking budget; stop sending one.
                self._send_thinking = False
                resp = self._generate(system, prompt)
        except Exception as exc:  # quota, transport, upstream timeout
            if not _is_transient(exc):
                raise  # a real fault (bad key, bad model) should be visible
            if _is_rate_limit(exc):
                # Wait exactly as long as the API asked, not a blanket minute.
                self.limiter.penalise(_retry_after(exc))
            # Drop the rest of this incident's grant so the remaining agents
            # stay on the deterministic path instead of retrying into the wall.
            with self._grant_lock:
                self._grant = 0
            return LLMResponse(text="", payload={}, backend="offline", model=None)

        text = resp.text or ""
        usage = None
        meta = getattr(resp, "usage_metadata", None)
        if meta is not None:
            usage = {
                "input_tokens": getattr(meta, "prompt_token_count", None),
                "output_tokens": getattr(meta, "candidates_token_count", None),
                "total_tokens": getattr(meta, "total_token_count", None),
            }
        return LLMResponse(
            text=text,
            payload=_extract_json(text),
            backend=self.name,
            model=self.model,
            usage=usage,
        )

    def _generate(self, system: str, prompt: str):
        cfg = self._types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=self.max_tokens,
            temperature=self.temperature,
            response_mime_type="application/json",
        )
        if self._send_thinking:
            cfg.thinking_config = self._types.ThinkingConfig(
                thinking_budget=int(self.thinking_budget)
            )
        return self.client.models.generate_content(
            model=self.model, contents=prompt, config=cfg
        )


class ClaudeBackend(Backend):
    name = "claude"

    def __init__(self, model: str = "claude-opus-5", max_tokens: int = 1400, temperature: float = 0.2) -> None:
        try:
            import anthropic  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("anthropic SDK not installed; run pip install anthropic") from exc
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    @property
    def is_llm(self) -> bool:
        return True

    def complete(self, system: str, prompt: str, schema_hint: dict | None = None) -> LLMResponse:
        if schema_hint:
            prompt += (
                "\n\nRespond with a single JSON object and nothing else, matching this shape:\n"
                + json.dumps(schema_hint, indent=2)
            )
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(b.text for b in msg.content if b.type == "text")
        return LLMResponse(
            text=text,
            payload=_extract_json(text),
            backend=self.name,
            model=self.model,
            usage={"input_tokens": msg.usage.input_tokens, "output_tokens": msg.usage.output_tokens},
        )


class OfflineReasoner(Backend):
    """Deterministic fallback. Agents supply their own composed payload; this
    backend simply passes it through so the call sites stay identical."""

    name = "offline"

    def complete(self, system: str, prompt: str, schema_hint: dict | None = None) -> LLMResponse:
        return LLMResponse(text="", payload={}, backend=self.name, model=None)


def _status_of(exc: Exception) -> int | None:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    return code if isinstance(code, int) else None


def _is_rate_limit(exc: Exception) -> bool:
    if _status_of(exc) == 429:
        return True
    text = str(exc).lower()
    return "429" in text or "resource_exhausted" in text or "quota" in text or "rate limit" in text


def _retry_after(exc: Exception, default: float = 60.0) -> float:
    """How long a 429 asks us to wait.

    Google returns the real figure (`retryDelay: 6s`, "Please retry in 6.5s"),
    and the free-tier ceiling that usually bites is per *minute*, not per day —
    so honouring it costs seconds instead of parking the backend for a minute.
    """
    text = str(exc)
    m = re.search(r"retry in ([\d.]+)\s*s", text, re.I) or re.search(
        r"['\"]retryDelay['\"]:\s*['\"]?([\d.]+)s", text
    )
    if m:
        try:
            # a small pad: the server's clock and ours are not the same clock
            return max(1.0, min(120.0, float(m.group(1)) + 1.5))
        except ValueError:
            pass
    return default


def _rejects_thinking(exc: Exception) -> bool:
    """The -lite models 400 on a thinking budget instead of ignoring it."""
    return _status_of(exc) == 400 or "invalid_argument" in str(exc).lower()


def _is_transient(exc: Exception) -> bool:
    """Quota, congestion or an upstream timeout — degrade quietly and continue."""
    if _is_rate_limit(exc):
        return True
    if _status_of(exc) in (500, 502, 503, 504):
        return True
    text = str(exc).lower()
    return any(k in text for k in ("deadline_exceeded", "unavailable", "timed out", "timeout"))


def _extract_json(text: str) -> dict:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass
    return {}


def make_backend(cfg) -> Backend:
    """`auto` prefers Gemini, then Claude, then the deterministic reasoner."""
    a = cfg["agents"]
    choice = str(a.get("backend", "auto")).lower()
    if choice == "offline":
        return OfflineReasoner()

    has_gemini = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    has_claude = bool(os.environ.get("ANTHROPIC_API_KEY"))

    if choice == "gemini" or (choice == "auto" and has_gemini):
        try:
            free = a.get("free_tier", {}) or {}
            return GeminiBackend(
                model=str(a.get("model", "gemini-flash-lite-latest")),
                max_tokens=int(a.get("max_tokens", 1400)),
                temperature=float(a.get("temperature", 0.2)),
                rpm=int(free.get("requests_per_minute", 10)),
                rpd=int(free.get("requests_per_day", 200)),
                timeout_s=float(free.get("timeout_s", 30.0)),
                thinking_budget=(
                    None if free.get("thinking_budget") is None
                    else int(free["thinking_budget"])
                ),
            )
        except Exception as exc:  # pragma: no cover - network/SDK/key issues
            if choice == "gemini":
                raise
            print(f"[agents] Gemini backend unavailable ({exc}); trying next backend")

    if choice == "claude" or (choice == "auto" and has_claude):
        try:
            return ClaudeBackend(
                model=str(a.get("claude_model", "claude-opus-5")),
                max_tokens=int(a.get("max_tokens", 1400)),
                temperature=float(a.get("temperature", 0.2)),
            )
        except Exception as exc:  # pragma: no cover - network/SDK issues
            if choice == "claude":
                raise
            print(f"[agents] Claude backend unavailable ({exc}); using offline reasoner")

    return OfflineReasoner()
