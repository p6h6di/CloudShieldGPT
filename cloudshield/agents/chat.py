"""Grounded security assistant.

A Gemini-backed chat service that answers questions about the *running* system
rather than about security in general. It is given a small set of tools that
read live pipeline state — status, the incident buffer, explainable reports,
the DAEG, the technique knowledge base, the evaluation artefacts and the
feature schema — and the system prompt requires every factual claim to come
from one of them.

Design notes:

* Tools are plain Python functions; the SDK's automatic function calling drives
  the loop. Each call is recorded so the UI can show what the answer was built
  from — an assistant that cites its reads is auditable, one that does not is
  a liability.
* The same free-tier discipline as the agent layer applies: a non-blocking
  budget, a cooldown on 429, and a clear refusal instead of a silent stall.
* There is no offline chat fallback. Without an API key the assistant reports
  itself unavailable; it never fabricates a model that is not there.
"""
# NOTE: deliberately no `from __future__ import annotations`. The SDK type-checks
# tool arguments with isinstance() against each function's annotations, so string
# annotations make every tool that takes a required argument fail with
# "isinstance() arg 2 must be a type" — which the model then reports to the user
# as a vague internal error. Python 3.10+ evaluates `X | None` natively, so the
# import buys nothing here.

import functools
import json
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from ..data.schema import CLASS_LABELS, FEATURES, FEATURE_INDEX
from .llm import _FreeTierLimiter, _is_rate_limit, _is_transient, _retry_after

SYSTEM_PROMPT = """\
You are the CloudShieldGPT++ security assistant, embedded in a running \
autonomous cloud-SOC pipeline. You help an analyst understand what the system \
is seeing and deciding right now.

Ground rules:
- Every factual claim about the environment must come from a tool call. Never \
invent incident IDs, asset IDs, metrics or counts. If a tool returns nothing, \
say so plainly.
- Prefer specifics: cite incident IDs (CS-000123), asset identifiers \
(database#77550), severities, confidences and ATT&CK technique IDs.
- Be concise and analytical. Short paragraphs or tight bullet lists. No filler, \
no restating the question.
- The corpus is synthesised to a paper's stated shape, not captured from a real \
estate. If asked about real-world provenance, say that directly.
- Detection, prediction and response are models with measured error rates. \
Describe what the system concluded and how confident it was, not what is \
certainly true.
- You are read-only. You cannot execute mitigations, change thresholds or alter \
the replay. If asked to act, say so plainly in one sentence before answering the \
rest, and point at the console surface an operator would use: /console for \
replay control, /graph for the asset, /incidents/<id> for the report and the \
control the RL policy executed. Do not invent console features beyond these.
"""

SUGGESTIONS = (
    "What is happening in the environment right now?",
    "Summarise the most severe incident and why it escalated",
    "Which assets are closest to the crown jewels?",
    "Why did the system act autonomously on the last incident?",
    "How well does the detector do on stealth records?",
    "What does privilege_delta measure?",
)

MAX_SESSIONS = 64
SESSION_TTL_S = 2 * 3600.0


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    summary: str
    ms: float


@dataclass
class Session:
    id: str
    chat: Any
    created_at: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)
    turns: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


class ChatUnavailable(RuntimeError):
    """Raised when the assistant cannot serve a turn, with a usable reason."""


class SecurityChat:
    """Chat over live pipeline state.

    `state` is the API service's MonitorState. Only a small surface is used —
    `pipeline`, `incidents`, `reports`, `status()`, `snapshot()`, `lock` and
    `graph_lock` — so any object providing those can be substituted in tests.
    """

    def __init__(self, cfg, state) -> None:
        self.cfg = cfg
        self.state = state
        c = dict(cfg.get("chat", {}) or {})
        free = dict(c.get("free_tier", {}) or {})
        self.model = str(c.get("model", "gemini-flash-lite-latest"))
        self.max_tokens = int(c.get("max_tokens", 1200))
        self.temperature = float(c.get("temperature", 0.4))
        self.enabled = bool(c.get("enabled", True))
        self.limiter = _FreeTierLimiter(
            rpm=int(free.get("requests_per_minute", 6)),
            rpd=int(free.get("requests_per_day", 100)),
        )
        self.timeout_s = float(free.get("timeout_s", 45.0))
        # One answered question is not one API request: automatic function
        # calling spends a round trip per tool the model reaches for, so the
        # budget is charged per expected turn rather than per send_message.
        self.turn_cost = max(1, int(free.get("requests_per_turn", 3)))
        self._sessions: dict[str, Session] = {}
        self._sessions_lock = threading.Lock()
        self._calls: dict[int, list[ToolCall]] = {}   # thread id -> calls this turn
        self.client = None
        self.reason = ""

        if not self.enabled:
            self.reason = "chat is disabled in the configuration (chat.enabled)"
            return
        try:
            self.client = self._make_client()
        except Exception as exc:
            self.reason = str(exc)

    # -- availability -------------------------------------------------------
    def _make_client(self):
        import os

        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "google-genai SDK not installed; run pip install google-genai"
            ) from exc

        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set — export a Google AI Studio key to enable the assistant"
            )
        self._types = types
        return genai.Client(
            api_key=key,
            http_options=types.HttpOptions(timeout=int(self.timeout_s * 1000)),
        )

    @property
    def available(self) -> bool:
        return self.client is not None

    def info(self) -> dict:
        return {
            "available": self.available,
            "reason": self.reason,
            "model": self.model if self.available else None,
            "quota": self.limiter.snapshot() if self.available else {},
            "suggestions": list(SUGGESTIONS),
            "tools": [t.__name__ for t in self._tools()],
            "sessions": len(self._sessions),
        }

    # -- sessions -----------------------------------------------------------
    def _evict(self) -> None:
        now = time.time()
        stale = [k for k, s in self._sessions.items() if now - s.last_used > SESSION_TTL_S]
        for k in stale:
            self._sessions.pop(k, None)
        if len(self._sessions) > MAX_SESSIONS:
            for k, _ in sorted(self._sessions.items(), key=lambda kv: kv[1].last_used)[
                : len(self._sessions) - MAX_SESSIONS
            ]:
                self._sessions.pop(k, None)

    def session(self, session_id: str | None) -> Session:
        if not self.available:
            raise ChatUnavailable(self.reason or "assistant unavailable")
        with self._sessions_lock:
            self._evict()
            if session_id and session_id in self._sessions:
                s = self._sessions[session_id]
                s.last_used = time.time()
                return s
            sid = session_id or f"cs-{int(time.time() * 1000):x}"
            chat = self.client.chats.create(
                model=self.model,
                config=self._types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    max_output_tokens=self.max_tokens,
                    temperature=self.temperature,
                    tools=list(self._tools()),
                ),
            )
            s = Session(id=sid, chat=chat)
            self._sessions[sid] = s
            return s

    def reset(self, session_id: str) -> None:
        with self._sessions_lock:
            self._sessions.pop(session_id, None)

    # -- turns --------------------------------------------------------------
    def ask(self, message: str, session_id: str | None = None) -> dict:
        """One complete turn. Blocks until the model has finished."""
        s = self.session(session_id)
        self._guard(message)
        with s.lock:
            self._begin_turn()
            try:
                resp = s.chat.send_message(message)
            except Exception as exc:
                raise self._translate(exc) from exc
            finally:
                calls = self._end_turn()
            s.turns += 1
            s.last_used = time.time()
        return {
            "session_id": s.id,
            "reply": (resp.text or "").strip(),
            "tools_used": [vars(c) for c in calls],
            "usage": _usage(resp),
            "quota": self.limiter.snapshot(),
            "turns": s.turns,
        }

    def stream(self, message: str, session_id: str | None = None) -> Iterator[dict]:
        """Streaming turn, yielding `{"type": ...}` events for SSE.

        Event types: `start`, `tool`, `delta`, `done`, `error`.
        """
        try:
            s = self.session(session_id)
            self._guard(message)
        except Exception as exc:
            yield {"type": "error", "message": str(exc)}
            return

        yield {"type": "start", "session_id": s.id}
        with s.lock:
            self._begin_turn()
            seen = 0
            text = []
            try:
                for chunk in s.chat.send_message_stream(message):
                    # Tool calls happen inside the SDK's loop; surface any that
                    # were recorded since the last chunk before the text that
                    # they informed.
                    calls = self._calls.get(threading.get_ident(), [])
                    while seen < len(calls):
                        yield {"type": "tool", **vars(calls[seen])}
                        seen += 1
                    piece = _chunk_text(chunk)
                    if piece:
                        text.append(piece)
                        yield {"type": "delta", "text": piece}
                calls = self._calls.get(threading.get_ident(), [])
                while seen < len(calls):
                    yield {"type": "tool", **vars(calls[seen])}
                    seen += 1
            except Exception as exc:
                yield {"type": "error", "message": str(self._translate(exc))}
                self._end_turn()
                return
            finally:
                all_calls = self._end_turn()
            s.turns += 1
            s.last_used = time.time()

        yield {
            "type": "done",
            "session_id": s.id,
            "reply": "".join(text).strip(),
            "tools_used": [vars(c) for c in all_calls],
            "quota": self.limiter.snapshot(),
            "turns": s.turns,
        }

    # -- internals ----------------------------------------------------------
    def _guard(self, message: str) -> None:
        if not message or not message.strip():
            raise ChatUnavailable("empty message")
        if len(message) > 4000:
            raise ChatUnavailable("message too long (4000 characters max)")
        if not self.limiter.try_acquire(self.turn_cost):
            snap = self.limiter.snapshot()
            if snap["cooling_down_s"]:
                raise ChatUnavailable(
                    "the Gemini free tier pushed back — ask again in "
                    f"{snap['cooling_down_s']:.0f}s"
                )
            raise ChatUnavailable(
                "free-tier chat budget for this window is spent "
                f"({snap['used_this_minute']}/{snap['requests_per_minute']} this minute, "
                f"{snap['used_today']}/{snap['requests_per_day']} today)"
            )

    def _translate(self, exc: Exception) -> Exception:
        if _is_rate_limit(exc):
            wait = _retry_after(exc)
            self.limiter.penalise(wait)
            return ChatUnavailable(
                "Gemini's free-tier rate limit was hit — this key shares one "
                f"per-minute budget with the agent layer. Ask again in {wait:.0f}s."
            )
        if _is_transient(exc):
            return ChatUnavailable("the model did not respond in time; try again")
        return exc

    def _begin_turn(self) -> None:
        self._calls[threading.get_ident()] = []

    def _end_turn(self) -> list[ToolCall]:
        return self._calls.pop(threading.get_ident(), [])

    def _record(self, name: str, args: dict, summary: str, t0: float) -> None:
        self._calls.setdefault(threading.get_ident(), []).append(
            ToolCall(name=name, args=args, summary=summary, ms=round((time.perf_counter() - t0) * 1000, 1))
        )

    # -- tools --------------------------------------------------------------
    def _tools(self) -> tuple:
        """The read-only surface handed to the model."""
        chat = self

        def get_system_status() -> dict:
            """Live pipeline status: events replayed, incidents raised, autonomous
            actions taken, current environment severity, tracked assets, attack
            edges, per-class counts, end-to-end latency and the analysis backend."""
            t0 = time.perf_counter()
            out = chat.state.status()
            chat._record("get_system_status", {}, f"severity {out.get('severity')}", t0)
            return out

        def list_incidents(
            limit: int = 8,
            threat_class: str = "",
            min_severity: float = 0.0,
            autonomous_only: bool = False,
        ) -> dict:
            """Recent incidents, newest first. Optionally filter by threat class
            (e.g. 'Credential Access'), a minimum severity 0-1, or only those the
            system contained autonomously."""
            t0 = time.perf_counter()
            with chat.state.lock:
                rows = list(chat.state.incidents)
            # Models fill optional arguments with nulls and strings; coerce
            # rather than let a comparison against None end the turn.
            want = str(threat_class or "").strip().lower()
            floor = float(min_severity or 0.0)
            limit = int(limit or 8)
            out = []
            for r in rows:
                if want and want not in r["threat_class"].lower():
                    continue
                if r["severity"] < floor:
                    continue
                if autonomous_only and not r["autonomous"]:
                    continue
                out.append(
                    {
                        k: r[k]
                        for k in (
                            "incident_id", "threat_class", "asset", "severity",
                            "severity_band", "decision", "autonomous", "action",
                            "fused_confidence", "blast_radius", "path_length",
                            "stealth", "latency_ms",
                        )
                    }
                )
                if len(out) >= max(1, min(int(limit), 25)):
                    break
            chat._record(
                "list_incidents",
                {"limit": limit, "threat_class": threat_class,
                 "min_severity": min_severity, "autonomous_only": autonomous_only},
                f"{len(out)} of {len(rows)} buffered",
                t0,
            )
            return {"count": len(out), "buffered": len(rows), "incidents": out}

        def get_incident(incident_id: str) -> dict:
            """The full explainable report for one incident: summary, evidence
            features with z-scores, attack path, predicted next targets, all four
            agents' reasoning, the decision rationale and the executed control."""
            t0 = time.perf_counter()
            rep = chat.state.reports.get(incident_id)
            if rep is None:
                chat._record("get_incident", {"incident_id": incident_id}, "not found", t0)
                return {"error": f"{incident_id} is not in the service buffer"}
            slim = {
                k: rep[k]
                for k in (
                    "incident_id", "event_time", "severity", "severity_band",
                    "threat_class", "attck_reference", "decision", "autonomous",
                    "fused_confidence", "detection_confidence", "summary",
                    "affected_asset", "class_distribution", "attack_path",
                    "prediction", "decision_rationale", "recommended_actions",
                    "autonomous_response", "analysis_backend", "stealth_record",
                )
                if k in rep
            }
            slim["evidence"] = rep.get("evidence", [])[:6]
            slim["agent_analysis"] = [
                {"agent": f["agent"], "verdict": f["verdict"],
                 "confidence": f["confidence"], "reasoning": f["reasoning"],
                 "backend": f.get("backend")}
                for f in rep.get("agent_analysis", [])
            ]
            slim["consensus"] = rep.get("consensus", {})
            slim["references"] = [
                {"technique_id": r["technique_id"], "name": r["name"]}
                for r in rep.get("references", [])
            ]
            chat._record("get_incident", {"incident_id": incident_id},
                         f"{rep['threat_class']} · {rep['decision']}", t0)
            return slim

        def get_attack_graph(top_n: int = 10) -> dict:
            """Current dynamic attack evolution graph: overall severity, how many
            assets are compromised, the attack edges between them, and the most
            dangerous assets ranked by compromise weighted by criticality."""
            t0 = time.perf_counter()
            top_n = int(top_n or 10)
            snap = chat.state.snapshot(max_nodes=max(1, min(top_n * 3, 60)))
            nodes = sorted(
                snap.get("nodes", []),
                key=lambda n: n["compromise"] * (0.35 + 0.65 * n["criticality"]),
                reverse=True,
            )[: max(1, min(top_n, 25))]
            chat._record("get_attack_graph", {"top_n": top_n},
                         f"{snap.get('compromised_assets', 0)} assets, severity {snap.get('severity')}", t0)
            return {
                "severity": snap.get("severity"),
                "compromised_assets": snap.get("compromised_assets"),
                "attack_edges": snap.get("edges", []),
                "most_dangerous": nodes,
            }

        def get_asset(node_id: int) -> dict:
            """Detail for one asset: its type, tier, criticality, exposure, degree,
            neighbouring asset types, and its compromise state in the attack graph."""
            t0 = time.perf_counter()
            p = chat.state.pipeline
            if p is None:
                return {"error": "pipeline is still loading"}
            g = p.graph
            node = int(node_id or 0)
            if node < 0 or node >= int(g.n_nodes):
                chat._record("get_asset", {"node_id": node_id}, "out of range", t0)
                return {"error": f"node {node_id} is outside the graph"}
            from .base import build_asset_info

            info = build_asset_info(g, node).to_dict()
            with chat.state.graph_lock:
                st = p.daeg.states.get(node)
                info["compromised"] = st is not None
                if st is not None:
                    info["compromise"] = round(p.daeg._decayed(st), 3)
                    info["events_observed"] = st.events
                    info["dominant_tactic"] = CLASS_LABELS[st.dominant_tactic]
            chat._record("get_asset", {"node_id": node_id},
                         f"{info.get('asset_type')} crit {info.get('criticality')}", t0)
            return info

        def search_techniques(query: str, k: int = 4) -> dict:
            """Search the ATT&CK-style technique knowledge base the Graph-RAG layer
            retrieves from. Returns technique IDs, tactics, detection notes and
            mitigations."""
            t0 = time.perf_counter()
            p = chat.state.pipeline
            if p is None:
                return {"error": "pipeline is still loading"}
            hits = p.kb.retrieve(str(query or ""), k=max(1, min(int(k or 4), 8)))
            out = [
                {
                    "technique_id": c.technique_id, "name": c.name, "tactic": c.tactic,
                    "security_class": c.security_class, "description": c.description,
                    "detection": c.detection, "mitigations": list(c.mitigations),
                    "score": round(score, 3),
                }
                for c, score in hits
            ]
            chat._record("search_techniques", {"query": query, "k": k},
                         ", ".join(o["technique_id"] for o in out) or "no match", t0)
            return {"count": len(out), "techniques": out}

        def get_evaluation(section: str = "") -> dict:
            """Measured evaluation results from the artefacts on disk. Sections:
            'detection', 'prediction', 'response', 'evaluation' (end-to-end and
            corpus shape). Omit the argument to list what is available."""
            t0 = time.perf_counter()
            results = Path(chat.cfg["paths"]["results"])
            names = ("detection", "prediction", "response", "evaluation")
            have = [n for n in names if (results / f"{n}.json").exists()]
            if not section:
                chat._record("get_evaluation", {}, f"sections: {', '.join(have)}", t0)
                return {"available_sections": have}
            section = section.strip().lower()
            if section not in names:
                return {"error": f"unknown section; choose from {names}"}
            path = results / f"{section}.json"
            if not path.exists():
                return {"error": f"{section}.json has not been generated yet"}
            data = json.loads(path.read_text())
            out = _summarise_metrics(section, data)
            chat._record("get_evaluation", {"section": section}, "loaded", t0)
            return out

        def explain_feature(name: str = "") -> dict:
            """Explain one of the 42 telemetry features (family, unit, what it
            measures), or list them all when called without a name."""
            t0 = time.perf_counter()
            if not name:
                chat._record("explain_feature", {}, "listed 42", t0)
                return {"features": [f.name for f in FEATURES]}
            key = name.strip()
            idx = FEATURE_INDEX.get(key)
            if idx is None:
                near = [f.name for f in FEATURES if key.lower() in f.name.lower()][:5]
                chat._record("explain_feature", {"name": name}, "not found", t0)
                return {"error": f"no feature named {key}", "did_you_mean": near}
            f = FEATURES[idx]
            chat._record("explain_feature", {"name": name}, f.family, t0)
            return {
                "name": f.name, "family": f.family, "kind": f.kind,
                "unit": f.unit, "description": f.description, "index": idx,
            }

        return tuple(
            _safe(fn)
            for fn in (
                get_system_status, list_incidents, get_incident, get_attack_graph,
                get_asset, search_techniques, get_evaluation, explain_feature,
            )
        )


def _safe(fn):
    """Turn a tool crash into an error the model can read and a line in the log.

    Automatic function calling swallows exceptions, so an unhandled TypeError
    surfaces to the user as a vague "processing error" with no trace of what
    broke. Returning the reason keeps the model honest about what it could not
    read, and printing it keeps the failure visible to whoever is running the
    service.
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            print(f"[chat] tool {fn.__name__} failed: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            return {"error": f"{fn.__name__} failed: {type(exc).__name__}: {exc}"}

    return wrapper


def _summarise_metrics(section: str, data: dict) -> dict:
    """Trim result files to what fits usefully in a model's context."""
    if section == "detection":
        out = {}
        for model, block in data.items():
            t = block.get("test_calibrated", {})
            out[model] = {
                "label": block.get("label"),
                "accuracy": t.get("accuracy"),
                "macro_f1": t.get("macro_f1"),
                "fpr": t.get("fpr"),
                "attack_recall": (t.get("attack_detection") or {}).get("recall"),
                "stealth_accuracy": (t.get("stealth") or {}).get("accuracy"),
                "clear_accuracy": (t.get("clear") or {}).get("accuracy"),
                "per_class_f1": {k: v.get("f1") for k, v in (t.get("per_class") or {}).items()},
                "parameters": (block.get("train") or {}).get("n_params"),
            }
        return out
    if section == "prediction":
        keys = ("test_gnn", "test_gnn_rag", "rag_only", "random_baseline", "oracle_ceiling")
        return {
            k: data[k] for k in keys if k in data
        } | {
            "knowledge_base_cards": data.get("knowledge_base_cards"),
            "campaign_memory_observations": data.get("campaign_memory_observations"),
        }
    if section == "response":
        return {
            "policy_comparison": data.get("policy_comparison"),
            "scaling": [
                {k: row.get(k) for k in ("nodes", "edges", "max_decision_s", "within_target")}
                for row in data.get("scaling", [])
            ],
        }
    return {
        "paper_targets": data.get("paper_targets"),
        "dataset": {
            k: data.get("dataset", {}).get(k)
            for k in ("records", "features", "classes", "attack_fraction",
                      "stealth_records", "stealth_fraction_of_attacks", "graph", "campaigns")
        },
        "end_to_end": data.get("end_to_end"),
    }


def _chunk_text(chunk) -> str:
    """Text parts of a streamed chunk.

    `chunk.text` warns on every chunk that also carries a function call — which
    is most of them in a tool loop — so read the parts directly instead.
    """
    out = []
    for cand in getattr(chunk, "candidates", None) or []:
        content = getattr(cand, "content", None)
        for part in (getattr(content, "parts", None) or []):
            if getattr(part, "text", None) and not getattr(part, "thought", False):
                out.append(part.text)
    return "".join(out)


def _usage(resp) -> dict | None:
    meta = getattr(resp, "usage_metadata", None)
    if meta is None:
        return None
    return {
        "input_tokens": getattr(meta, "prompt_token_count", None),
        "output_tokens": getattr(meta, "candidates_token_count", None),
        "total_tokens": getattr(meta, "total_token_count", None),
    }
