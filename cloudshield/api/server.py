"""FastAPI service: live monitoring, attack-graph feed and incident reports.

A background worker replays the held-out test split through the full pipeline
in chronological order, so the dashboard shows the system running on data it
was never trained on rather than a scripted animation.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..agents.chat import ChatUnavailable, SecurityChat
from ..config import load_config
from ..data.schema import CLASS_LABELS
from ..pipeline import CloudShieldPipeline
from ..reporting.report import build_report, to_markdown

STATIC = Path(__file__).parent / "static"


class ChatRequest(BaseModel):
    """Body of an assistant turn. Declared at module scope because
    `from __future__ import annotations` makes route signatures strings, which
    FastAPI resolves against module globals."""

    message: str
    session_id: str | None = None


class MonitorState:
    """Shared state between the replay worker and the HTTP/WS handlers."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.lock = threading.Lock()
        # The replay worker mutates DAEG state while HTTP/WS handlers read it.
        # Every read of pipeline.daeg must hold this, or snapshot() iterates a
        # dict the worker is resizing and the socket dies mid-stream.
        self.graph_lock = threading.RLock()
        self.pipeline: CloudShieldPipeline | None = None
        self.incidents: deque = deque(maxlen=250)
        self.reports: dict[str, dict] = {}
        self.events_processed = 0
        self.benign_events = 0
        self.autonomous_actions = 0
        self.class_counts = np.zeros(len(CLASS_LABELS), dtype=np.int64)
        self.latency_samples: deque = deque(maxlen=500)
        self.running = False
        self.ready = False
        self.speed = 1.0
        self.stream_queue: deque = deque(maxlen=100)
        self.started_at = time.time()
        self._order: np.ndarray | None = None
        self._cursor = 0

    def load(self) -> None:
        self.pipeline = CloudShieldPipeline(self.cfg)
        c = self.pipeline.corpus
        test = c.idx("test")
        self._order = test[np.argsort(c.timestamp[test], kind="stable")]
        self._cursor = 0
        self.ready = True

    def snapshot(self, max_nodes: int = 55) -> dict:
        if not self.ready or self.pipeline is None:
            return {"nodes": [], "edges": [], "severity": 0.0, "compromised_assets": 0}
        with self.graph_lock:
            return self.pipeline.daeg.snapshot(max_nodes=max_nodes)

    def status(self) -> dict:
        lat = list(self.latency_samples)
        daeg = self.pipeline.daeg if self.pipeline else None
        with self.graph_lock:
            severity = round(daeg.severity(), 3) if daeg else 0.0
            tracked = len(daeg.states) if daeg else 0
            edges = len(daeg.edges) if daeg else 0
        return {
            "ready": self.ready,
            "running": self.running,
            "speed": self.speed,
            "uptime_s": round(time.time() - self.started_at, 1),
            "events_processed": self.events_processed,
            "benign_events": self.benign_events,
            "incidents": len(self.incidents),
            "autonomous_actions": self.autonomous_actions,
            "stream_position": self._cursor,
            "stream_total": int(self._order.size) if self._order is not None else 0,
            "severity": severity,
            "tracked_assets": tracked,
            "attack_edges": edges,
            "class_counts": {CLASS_LABELS[i]: int(v) for i, v in enumerate(self.class_counts) if v},
            "latency_ms": {
                "mean": round(float(np.mean(lat)), 2) if lat else 0.0,
                "p95": round(float(np.percentile(lat, 95)), 2) if lat else 0.0,
                "max": round(float(np.max(lat)), 2) if lat else 0.0,
            },
            "backend": self.pipeline.orchestrator.backend.name if self.pipeline else None,
            # Free-tier accounting when a metered LLM backend is in use; {} otherwise.
            "agent_quota": self.pipeline.orchestrator.backend.quota() if self.pipeline else {},
        }

    def step(self) -> dict | None:
        """Process the next event; returns a payload when it produced an incident."""
        assert self.pipeline is not None and self._order is not None
        if self._cursor >= self._order.size:
            self._cursor = 0  # loop the replay
        idx = int(self._order[self._cursor])
        self._cursor += 1
        self.events_processed += 1

        with self.graph_lock:
            incident = self.pipeline.process_event(idx)
        if incident is None:
            self.benign_events += 1
            return None

        report = build_report(incident)
        ctx = incident.context
        with self.lock:
            self.class_counts[ctx.predicted_class] += 1
            self.latency_samples.append(incident.timings.total_ms)
            self.reports[ctx.incident_id] = report
            if incident.response:
                self.autonomous_actions += 1
            summary = {
                "incident_id": ctx.incident_id,
                "time": ctx.timestamp,
                "threat_class": ctx.class_label,
                "asset": f"{ctx.asset.asset_type}#{ctx.asset.node_id}",
                "asset_type": ctx.asset.asset_type,
                "node_id": ctx.asset.node_id,
                "criticality": round(ctx.asset.criticality, 3),
                "severity": round(ctx.severity, 3),
                "severity_band": report["severity_band"],
                "confidence": round(ctx.detection_confidence, 3),
                "fused_confidence": report["fused_confidence"],
                "decision": report["decision"],
                "autonomous": report["autonomous"],
                "action": (incident.response or {}).get("action"),
                "path_length": len(ctx.attack_path),
                "blast_radius": ctx.blast_radius,
                "next_target": (ctx.predicted_moves[0].to_dict() if ctx.predicted_moves else None),
                "top_evidence": [e.name for e in ctx.top_evidence(3)],
                "latency_ms": round(incident.timings.total_ms, 2),
                "stealth": ctx.stealth,
            }
            self.incidents.appendleft(summary)
        return summary


def create_app(config_path: str | None = None) -> FastAPI:
    cfg = load_config(config_path)
    state = MonitorState(cfg)
    app = FastAPI(title="CloudShieldGPT++", version="1.0")

    # The Next.js console (web/) runs on its own origin in development and
    # talks to this service directly, including the /ws/stream socket.
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.on_event("startup")
    def _startup() -> None:
        def loader() -> None:
            print("[api] loading corpus and models...")
            state.load()
            print("[api] ready")
            state.running = True
            _worker(state)

        threading.Thread(target=loader, daemon=True).start()

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse((STATIC / "index.html").read_text())

    @app.get("/api/status")
    def status() -> JSONResponse:
        return JSONResponse(state.status())

    @app.get("/api/incidents")
    def incidents(limit: int = 40) -> JSONResponse:
        with state.lock:
            return JSONResponse(list(state.incidents)[:limit])

    @app.get("/api/incident/{incident_id}")
    def incident(incident_id: str) -> JSONResponse:
        report = state.reports.get(incident_id)
        if report is None:
            return JSONResponse({"error": "unknown incident"}, status_code=404)
        return JSONResponse(report)

    @app.get("/api/report/{incident_id}.md", response_class=PlainTextResponse)
    def report_md(incident_id: str) -> PlainTextResponse:
        report = state.reports.get(incident_id)
        if report is None:
            return PlainTextResponse("unknown incident", status_code=404)
        return PlainTextResponse(to_markdown(report))

    @app.get("/api/graph")
    def graph(max_nodes: int = 60) -> JSONResponse:
        return JSONResponse(state.snapshot(max_nodes))

    @app.get("/api/metrics")
    def metrics() -> JSONResponse:
        out = {}
        results = Path(cfg["paths"]["results"])
        for name in ("detection", "prediction", "response", "evaluation"):
            p = results / f"{name}.json"
            if p.exists():
                out[name] = json.loads(p.read_text())
        return JSONResponse(out)

    @app.post("/api/control/{command}")
    def control(command: str, value: float = 1.0) -> JSONResponse:
        if command == "start":
            state.running = True
        elif command == "pause":
            state.running = False
        elif command == "speed":
            state.speed = max(0.1, min(50.0, value))
        elif command == "reset":
            if state.pipeline:
                state.pipeline.reset()
            with state.lock:
                state.incidents.clear()
                state.reports.clear()
                state.class_counts[:] = 0
                state.events_processed = 0
                state.benign_events = 0
                state.autonomous_actions = 0
        return JSONResponse(state.status())

    # -- grounded assistant -------------------------------------------------
    # The chat service is constructed eagerly (it only needs the config and a
    # handle on state) so /api/chat/info can report *why* it is unavailable
    # while the corpus is still loading in the background.
    chat = SecurityChat(cfg, state)

    @app.get("/api/chat/info")
    def chat_info() -> JSONResponse:
        return JSONResponse(chat.info())

    @app.post("/api/chat")
    def chat_ask(req: ChatRequest) -> JSONResponse:
        if not state.ready:
            return JSONResponse(
                {"error": "the pipeline is still loading; ask again in a moment"},
                status_code=503,
            )
        try:
            return JSONResponse(chat.ask(req.message, req.session_id))
        except ChatUnavailable as exc:
            return JSONResponse({"error": str(exc)}, status_code=503)
        except Exception as exc:  # keep the transport honest about failures
            return JSONResponse(
                {"error": f"{type(exc).__name__}: {exc}"}, status_code=500
            )

    @app.post("/api/chat/stream")
    def chat_stream(req: ChatRequest) -> StreamingResponse:
        def events():
            if not state.ready:
                yield _sse({"type": "error",
                            "message": "the pipeline is still loading; ask again in a moment"})
                return
            try:
                for event in chat.stream(req.message, req.session_id):
                    yield _sse(event)
            except Exception as exc:
                yield _sse({"type": "error", "message": f"{type(exc).__name__}: {exc}"})

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/chat/reset")
    def chat_reset(session_id: str = "") -> JSONResponse:
        if session_id:
            chat.reset(session_id)
        return JSONResponse({"ok": True})

    @app.websocket("/ws/stream")
    async def stream(ws: WebSocket) -> None:
        await ws.accept()
        sent = 0
        try:
            while True:
                await asyncio.sleep(0.6)
                with state.lock:
                    pending = list(state.stream_queue)
                    state.stream_queue.clear()
                payload = {"status": state.status(), "incidents": pending}
                if sent % 5 == 0 or pending:
                    payload["graph"] = state.snapshot(55)
                sent += 1
                await ws.send_json(payload)
        except WebSocketDisconnect:
            return
        except Exception as exc:
            print(f"[api] stream closed: {type(exc).__name__}: {exc}")
            return

    if STATIC.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")
    return app


def _sse(event: dict) -> str:
    """One server-sent event frame."""
    return f"data: {json.dumps(event)}\n\n"


def _worker(state: MonitorState) -> None:
    """Replay loop, run on a daemon thread."""
    def loop() -> None:
        while True:
            if not state.running:
                time.sleep(0.2)
                continue
            try:
                summary = state.step()
                if summary:
                    with state.lock:
                        state.stream_queue.append(summary)
            except Exception as exc:  # keep the service alive
                print(f"[api] worker error: {exc}")
                time.sleep(0.5)
            time.sleep(max(0.005, 0.06 / max(state.speed, 0.1)))

    threading.Thread(target=loop, daemon=True).start()


app = None


def main() -> None:
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(description="CloudShieldGPT++ dashboard")
    ap.add_argument("--config", default=None)
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    application = create_app(args.config)
    uvicorn.run(
        application,
        host=args.host or cfg["api"]["host"],
        port=args.port or int(cfg["api"]["port"]),
        log_level="warning",
    )


if __name__ == "__main__":
    main()
