"use client";

import { useEffect, useState } from "react";
import { Badge, Panel, PageTitle } from "@/components/ui";
import { getMetrics } from "@/lib/api";
import type { Metrics } from "@/lib/types";
import { commas, compact } from "@/lib/format";

const AGENTS = [
  {
    phase: 1,
    name: "Threat detection",
    color: "#22d3ee",
    question: "Is this real, and what is it?",
    reads: "class distribution, margin, entropy, signature coherence",
  },
  {
    phase: 1,
    name: "Forensic analysis",
    color: "#a78bfa",
    question: "What happened, in order?",
    reads: "DAEG path, tactic ordering, asset trail, blast radius",
  },
  {
    phase: 2,
    name: "Policy generation",
    color: "#34d399",
    question: "Which guardrail was missing?",
    reads: "technique cards, asset posture, topology, phase-1 findings",
  },
  {
    phase: 2,
    name: "Mitigation planning",
    color: "#fbbf24",
    question: "What do we do, at what cost?",
    reads: "severity, criticality, blast radius, action costs, phase-1 findings",
  },
];

export default function ArchitecturePage() {
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  useEffect(() => {
    getMetrics().then(setMetrics).catch(() => {});
  }, []);
  const ev = metrics?.evaluation;

  return (
    <>
      <PageTitle
        title="System Architecture"
        subtitle="Cloud telemetry is classified, folded into a dynamic attack graph, and analysed by a next-target GNN, a Graph-RAG retriever, four collaborating agents and a reinforcement-learning response policy that can act without a human when confidence and severity both clear their bars."
      />

      <div className="grid gap-4 xl:grid-cols-[1.25fr_1fr]">
        <div className="flex flex-col gap-3">
          <Stage
            n={1}
            title="Detection — CloudShieldDetector"
            color="#22d3ee"
            caption="three branches over one event, fused into an 8-way class with an FPR-calibrated threshold"
            meta={
              metrics?.detection?.cloudshield
                ? `${commas(metrics.detection.cloudshield.train.n_params)} parameters`
                : undefined
            }
          >
            <div className="grid gap-2 sm:grid-cols-3">
              <Branch
                title="record"
                color="#22d3ee"
                text="the 42-dimensional telemetry row on its own"
              />
              <Branch
                title="temporal"
                color="#60a5fa"
                text="transformer over the asset's last K = 8 events"
              />
              <Branch
                title="graph"
                color="#a78bfa"
                text="SGC-propagated 1- and 2-hop neighbourhood context"
              />
            </div>
          </Stage>

          <Arrow />

          <Stage
            n={2}
            title="DAEG — dynamic attack evolution graph"
            color="#60a5fa"
            caption="per-asset compromise state with time decay; attack edges between adjacent assets whose events fall in the same window"
            meta={
              ev
                ? `${compact(ev.dataset.graph.nodes)} nodes · ${compact(ev.dataset.graph.edges)} edges`
                : undefined
            }
          >
            <p className="text-[13px] text-dim">
              Yields attack paths, a severity score and blast radius — the structure every stage
              downstream reasons over.
            </p>
          </Stage>

          <Arrow fan />

          <div className="grid gap-3 md:grid-cols-3">
            <Stage
              n={3}
              title="Next-target GNN"
              color="#a78bfa"
              compact
              caption="ranks reachable assets by P(next hop)"
              meta={
                metrics?.prediction
                  ? `MRR ${metrics.prediction.test_gnn.mrr.toFixed(3)}`
                  : undefined
              }
            />
            <Stage
              n={4}
              title="Graph-RAG"
              color="#34d399"
              compact
              caption="technique knowledge base + campaign memory"
              meta={
                metrics?.prediction
                  ? `${metrics.prediction.knowledge_base_cards} cards · ${compact(
                      metrics.prediction.campaign_memory_observations,
                    )} observations`
                  : undefined
              }
            />
            <Stage
              n={5}
              title="Explainability"
              color="#fbbf24"
              compact
              caption="gradient × input attribution over the 42 features"
            />
          </div>

          <Arrow merge />

          <Stage
            n={6}
            title="Multi-agent analysis"
            color="#fbbf24"
            caption="two phases — assessment establishes what happened, response decides what to do and is handed the assessment's findings"
            meta="weighted fusion + agreement and corroboration adjustments"
          >
            <div className="grid gap-2 sm:grid-cols-2">
              {AGENTS.map((a) => (
                <div
                  key={a.name}
                  className="rounded-lg border px-3 py-2.5"
                  style={{ borderColor: `color-mix(in srgb, ${a.color} 30%, var(--line))` }}
                >
                  <div className="flex items-center gap-2">
                    <span className="text-[13px] font-semibold" style={{ color: a.color }}>
                      {a.name}
                    </span>
                    <Badge color="var(--text-mute)">phase {a.phase}</Badge>
                  </div>
                  <p className="mt-1 text-[12.5px] text-dim">{a.question}</p>
                  <p className="label mt-1">{a.reads}</p>
                </div>
              ))}
            </div>
          </Stage>

          <Arrow />

          <Stage
            n={7}
            title="Decision ladder"
            color="#fb923c"
            caption="monitor → analyst review → analyst escalation → autonomous response"
            meta="autonomous needs confidence AND severity; top-criticality assets raise the bar"
          />

          <Arrow />

          <Stage
            n={8}
            title="RL response — duelling double-DQN"
            color="#fb7185"
            caption="10 mitigation controls; reward trades damage prevented against operational disruption"
            meta={
              metrics?.response
                ? `${commas(metrics.response.training.episodes)} training episodes`
                : undefined
            }
          />
        </div>

        <div className="flex flex-col gap-4">
          <Panel title="Why three detection branches">
            <p className="text-[13.5px] leading-relaxed text-dim">
              The record branch carries the ordinary cases. The temporal and graph branches exist
              to recover the <span className="text-violet">stealth</span> records — attack events
              emitted with an attenuated per-record signature, which a reference gradient-boosting
              classifier resolves only ~65% of the time from the row alone. They are recoverable
              from the asset&apos;s history and its position in the graph, and that is the entire
              reason the architecture is hybrid rather than a tabular classifier.
            </p>
          </Panel>

          <Panel title="The corroboration check">
            <p className="text-[13.5px] leading-relaxed text-dim">
              The four agents are not four views of the same softmax. The planner scales its
              urgency by peer corroboration, and the orchestrator applies a further discount when
              the detector is certain but forensics found no supporting structure. That is the
              check that stops one loud row from isolating production — and it is enforced by a
              test,{" "}
              <code className="num text-[12px] text-accent">
                test_uncorroborated_detection_does_not_trigger_autonomous_action
              </code>
              .
            </p>
          </Panel>

          <Panel title="Evaluation protocol">
            <ul className="space-y-2.5">
              {[
                [
                  "Campaign-grouped splits",
                  "whole attack campaigns land in a single split, so no campaign's context leaks between train and test",
                ],
                [
                  "Operating point",
                  "the benign-escalation threshold is fitted on validation only, then applied unchanged to test",
                ],
                [
                  "Equal footing",
                  "baselines share the split, scaler, loss, class weighting and calibration procedure",
                ],
                [
                  "Prediction ceiling",
                  "ranking is reported against an oracle applying the generator's own move distribution",
                ],
                [
                  "Provenance",
                  "every report records whether the agent reasoning came from the LLM backend, the offline reasoner, or both",
                ],
              ].map(([k, v]) => (
                <li key={k}>
                  <div className="text-[13px] font-medium text-accent">{k}</div>
                  <div className="text-[12.5px] leading-relaxed text-dim">{v}</div>
                </li>
              ))}
            </ul>
          </Panel>

          <Panel title="Reproduce" hint="every stage is independent and re-runnable">
            <ol className="space-y-1.5">
              {[
                ["01_build_corpus.py --force", "dataset + graph + campaigns"],
                ["02_train_detection.py", "detector, baselines, ablations"],
                ["03_train_prediction.py", "GNN predictor + Graph-RAG memory"],
                ["04_train_response.py", "RL policy + latency benchmark"],
                ["05_evaluate.py", "aggregate → RESULTS.md + figures"],
              ].map(([cmd, what]) => (
                <li
                  key={cmd}
                  className="rounded-lg border border-line bg-[#0a1120] px-2.5 py-2"
                >
                  <code className="num block text-[12px] text-accent">
                    .venv/bin/python scripts/{cmd}
                  </code>
                  <span className="label">{what}</span>
                </li>
              ))}
            </ol>
            <p className="mt-3 text-[12.5px] text-dim">
              Everything runs end to end on CPU with no external service dependencies. The agent
              layer uses Gemini when <code className="num">GEMINI_API_KEY</code> is set and a
              deterministic offline reasoner otherwise.
            </p>
          </Panel>
        </div>
      </div>
    </>
  );
}

function Stage({
  n,
  title,
  color,
  caption,
  meta,
  compact: isCompact,
  children,
}: {
  n: number;
  title: string;
  color: string;
  caption: string;
  meta?: string;
  compact?: boolean;
  children?: React.ReactNode;
}) {
  return (
    <section
      className="panel relative overflow-hidden p-4"
      style={{ borderColor: `color-mix(in srgb, ${color} 26%, var(--line))` }}
    >
      <span
        className="absolute inset-y-3 left-0 w-[3px] rounded-full"
        style={{ background: color, boxShadow: `0 0 12px -1px ${color}` }}
      />
      <header className="flex items-start gap-3 pl-2.5">
        <span
          className="num grid h-6 w-6 shrink-0 place-items-center rounded-md text-[12px] font-semibold"
          style={{ background: `color-mix(in srgb, ${color} 16%, transparent)`, color }}
        >
          {n}
        </span>
        <div className="min-w-0 flex-1">
          <h3 className={`font-semibold ${isCompact ? "text-[13.5px]" : "text-[15px]"}`}>
            {title}
          </h3>
          <p className="mt-0.5 text-[12.5px] leading-relaxed text-dim">{caption}</p>
          {meta && <p className="label mt-1">{meta}</p>}
        </div>
      </header>
      {children && <div className="mt-3 pl-2.5">{children}</div>}
    </section>
  );
}

function Branch({ title, color, text }: { title: string; color: string; text: string }) {
  return (
    <div className="rounded-lg border border-line bg-[#0a1120] px-3 py-2.5">
      <div className="label" style={{ color }}>
        {title} branch
      </div>
      <p className="mt-1 text-[12.5px] leading-relaxed text-dim">{text}</p>
    </div>
  );
}

function Arrow({ fan, merge }: { fan?: boolean; merge?: boolean }) {
  return (
    <div className="flex justify-center" aria-hidden>
      <svg width={fan || merge ? 220 : 24} height="26" viewBox={`0 0 ${fan || merge ? 220 : 24} 26`}>
        {fan ? (
          <>
            <path d="M110 0v8M110 8H26M110 8h84M26 8v12M110 8v12M194 8v12" stroke="#22384f" fill="none" strokeWidth="1.2" />
            {[26, 110, 194].map((x) => (
              <path key={x} d={`M${x} 26l-4-6h8z`} fill="#22384f" />
            ))}
          </>
        ) : merge ? (
          <>
            <path d="M26 0v10M110 0v10M194 0v10M26 10h168M110 10v8" stroke="#22384f" fill="none" strokeWidth="1.2" />
            <path d="M110 26l-4-6h8z" fill="#22384f" />
          </>
        ) : (
          <>
            <path d="M12 0v18" stroke="#22384f" strokeWidth="1.2" />
            <path d="M12 26l-4-6h8z" fill="#22384f" />
          </>
        )}
      </svg>
    </div>
  );
}
