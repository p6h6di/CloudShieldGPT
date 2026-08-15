# CloudShieldGPT++ console

Next.js (App Router, TypeScript, Tailwind v4) front end for the CloudShieldGPT++
pipeline service: a landing page at `/` and a live console under `/console`.
Every figure comes from the FastAPI service replaying held-out test events
through the real detection → graph → prediction → agents → response pipeline.

The landing page is the one exception, and only when the service is unreachable:
it then falls back to the numbers recorded in `RESULTS.md` (the constant
`RECORDED` in `src/app/page.tsx`) so the page is never half-empty. Live values
replace them the moment the service answers — keep that constant in step with
`RESULTS.md` after a re-run.

## Running

```bash
npm install
npm run dev            # http://localhost:3000
```

The service must be running for the console to have anything to show:

```bash
cd .. && .venv/bin/python -m cloudshield.api.server
```

`bash ../scripts/run_ui.sh` starts both together.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `NEXT_PUBLIC_API_BASE` | `http://127.0.0.1:8088` | REST + WebSocket origin of the pipeline service |

It is inlined at build time, so set it before `npm run build` for production.

## Layout

```
src/
  app/
    layout.tsx            root: fonts, theme, one live socket for the whole tab
    page.tsx              landing page (no console chrome)
    (console)/            route group — everything below renders inside <Shell>
      layout.tsx
      console/            operations console — KPIs, DAEG, threat mix, incident stream
      graph/              full-size attack graph + asset inspector
      incidents/          filterable incident buffer
      incidents/[id]/     the explainable report for one incident
      assistant/          the grounded chat surface
      benchmarks/         measured evaluation against the paper's targets
      architecture/       the pipeline, stage by stage
  components/
    AttackGraph.tsx       canvas DAEG viewer: tier rings, force relaxation, live edges
    AgentPanel.tsx        the four agents and the confidence fusion strip
    Chat.tsx              assistant thread, tool chips, suggestions, budget
    Markdown.tsx          small renderer for replies; links cited incident IDs
    DecisionLadder.tsx    monitor → review → escalation → autonomous
    charts.tsx            sparkline, gauge, grouped bars, heatmap, line chart
    IncidentFeed.tsx      shared incident row list
    ui.tsx                panel / stat tile / bar row primitives
  lib/
    api.ts                typed client for the service
    useLive.ts            one WebSocket per tab, with a polling fallback
    types.ts              response shapes
    format.ts             class colours, severity bands, asset glyphs, formatters
```

The assistant streams over `POST /api/chat/stream` (server-sent events) and
renders `tool` frames as chips above the answer, so a reply always shows what it
was built from. Without `GEMINI_API_KEY` on the service, `/assistant` says so
plainly rather than pretending to be a model.

Charts are hand-rolled SVG and the graph is 2D canvas — the console has no
charting or graph-layout dependency beyond Next, React and Tailwind.
