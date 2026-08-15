"use client";

import { useEffect, useMemo, useState } from "react";
import { GroupedBars, Heatmap, LineChart, StackedBar } from "@/components/charts";
import { Badge, BarRow, Empty, KeyValue, Panel, PageTitle, StatTile } from "@/components/ui";
import { getMetrics } from "@/lib/api";
import type { Metrics, PolicyMetrics, RankMetrics } from "@/lib/types";
import {
  CLASS_ORDER,
  classColor,
  commas,
  compact,
  normalizeClass,
  pct,
  titleCase,
} from "@/lib/format";

export default function BenchmarksPage() {
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [error, setError] = useState(false);

  useEffect(() => {
    getMetrics().then(setMetrics).catch(() => setError(true));
  }, []);

  const det = metrics?.detection;
  const cs = det?.cloudshield;
  const bl = det?.bilstm;
  const pred = metrics?.prediction;
  const resp = metrics?.response;
  const evalr = metrics?.evaluation;

  const perClass = useMemo(() => {
    if (!cs) return [];
    return Object.entries(cs.test_calibrated.per_class).map(([k, v]) => ({
      label: normalizeClass(k),
      ...v,
      bilstm: bl?.test_calibrated.per_class[k]?.f1,
    }));
  }, [cs, bl]);

  if (error)
    return (
      <Panel title="Benchmarks">
        <Empty>
          Could not reach the service. Start it with{" "}
          <code className="num mx-1">.venv/bin/python -m cloudshield.api.server</code>.
        </Empty>
      </Panel>
    );

  if (!metrics)
    return (
      <div className="grid gap-4 lg:grid-cols-4">
        {Array.from({ length: 8 }).map((_, i) => (
          <div key={i} className="sweep panel relative h-28 overflow-hidden" />
        ))}
      </div>
    );

  const test = cs?.test_calibrated;

  return (
    <>
      <PageTitle
        title="Evaluation"
        subtitle="Measured on the held-out 15% test split. Every model in the comparison shares the same corpus, split, scaler, loss and calibration procedure, so the relative numbers are the load-bearing evidence."
        right={
          evalr && (
            <div className="flex flex-wrap gap-1.5">
              <Badge color="var(--accent)">{compact(evalr.dataset.records)} records</Badge>
              <Badge color="var(--violet)">{evalr.dataset.features} features</Badge>
              <Badge color="var(--accent2)">
                {compact(evalr.dataset.graph.nodes)} nodes / {compact(evalr.dataset.graph.edges)} edges
              </Badge>
            </div>
          )
        }
      />

      {/* --- headline vs paper targets ---------------------------------- */}
      {test && (
        <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
          <TargetTile
            label="accuracy"
            value={test.accuracy}
            target={evalr?.paper_targets.accuracy}
            higherIsBetter
          />
          <TargetTile
            label="macro F1"
            value={test.macro_f1}
            target={evalr?.paper_targets.macro_f1}
            higherIsBetter
          />
          <TargetTile
            label="false-positive rate"
            value={test.fpr}
            target={evalr?.paper_targets.fpr}
            higherIsBetter={false}
          />
          <StatTile
            label="incident latency p95"
            value={evalr ? evalr.end_to_end.incident_latency_s.p95.toFixed(3) : "—"}
            unit="s"
            accent="var(--accent2)"
            sub={
              evalr
                ? `target ≤ ${evalr.paper_targets.response_latency_s}s · ${evalr.end_to_end.throughput_events_per_s}/s throughput`
                : undefined
            }
          />
        </div>
      )}

      {/* --- detection comparison --------------------------------------- */}
      <div className="mt-4 grid gap-4 xl:grid-cols-[1fr_1fr]">
        {cs && bl && (
          <Panel
            title="Detection — system vs baseline"
            hint="calibrated operating point, fitted on validation and applied unchanged to test"
          >
            <GroupedBars
              categories={["Accuracy", "Macro F1", "Attack recall", "False-positive rate"]}
              series={[
                {
                  name: "CloudShieldGPT++",
                  color: "#22d3ee",
                  values: [
                    cs.test_calibrated.accuracy,
                    cs.test_calibrated.macro_f1,
                    cs.test_calibrated.attack_detection.recall,
                    cs.test_calibrated.fpr,
                  ],
                },
                {
                  name: bl.label.split(" (")[0],
                  color: "#a78bfa",
                  values: [
                    bl.test_calibrated.accuracy,
                    bl.test_calibrated.macro_f1,
                    bl.test_calibrated.attack_detection.recall,
                    bl.test_calibrated.fpr,
                  ],
                },
              ]}
              formatter={(v) => (v < 0.05 ? v.toFixed(4) : pct(v, 2))}
              max={1}
            />
            <div className="mt-4 grid grid-cols-2 gap-3">
              <div className="rounded-lg border border-line bg-[#0a1120] p-3">
                <div className="label">model size</div>
                <div className="num mt-1 text-[14px]">
                  {commas(cs.train.n_params)} params ·{" "}
                  <span className="text-mute">{commas(bl.train.n_params)} baseline</span>
                </div>
              </div>
              <div className="rounded-lg border border-line bg-[#0a1120] p-3">
                <div className="label">train budget</div>
                <div className="num mt-1 text-[14px]">
                  {(cs.train.train_seconds / 60).toFixed(0)} min ·{" "}
                  <span className="text-mute">{commas(cs.train.n_train)} rows</span>
                </div>
              </div>
            </div>
          </Panel>
        )}

        {cs && bl && (
          <Panel
            title="The stealth split"
            hint="11% of attack records carry an attenuated per-record signature — recoverable only from temporal history and graph position"
          >
            <div className="grid grid-cols-2 gap-4">
              <StealthCard
                title="CloudShieldGPT++"
                color="#22d3ee"
                clear={cs.test_calibrated.clear}
                stealth={cs.test_calibrated.stealth}
              />
              <StealthCard
                title={bl.label.split(" (")[0]}
                color="#a78bfa"
                clear={bl.test_calibrated.clear}
                stealth={bl.test_calibrated.stealth}
              />
            </div>
            <p className="mt-4 text-[13px] leading-relaxed text-dim">
              The gap between the clear and stealth columns is the whole argument for a hybrid
              architecture: the record branch carries the ordinary cases, and the temporal and
              graph branches exist to recover the rows no single record can resolve.
            </p>
            <div className="mt-3 space-y-2">
              <BarRow
                label="stealth accuracy — CloudShieldGPT++"
                value={cs.test_calibrated.stealth.accuracy}
                display={pct(cs.test_calibrated.stealth.accuracy, 2)}
                color="#22d3ee"
              />
              <BarRow
                label={`stealth accuracy — ${bl.label.split(" (")[0]}`}
                value={bl.test_calibrated.stealth.accuracy}
                display={pct(bl.test_calibrated.stealth.accuracy, 2)}
                color="#a78bfa"
              />
            </div>
          </Panel>
        )}
      </div>

      {/* --- per-class + confusion -------------------------------------- */}
      <div className="mt-4 grid gap-4 xl:grid-cols-[1fr_1.1fr]">
        {perClass.length > 0 && (
          <Panel title="Per-class performance" hint="calibrated test split, F1 with support">
            <div className="space-y-3">
              {perClass.map((c) => (
                <BarRow
                  key={c.label}
                  label={c.label}
                  value={c.f1}
                  display={c.f1.toFixed(4)}
                  color={classColor(c.label)}
                  sub={
                    <>
                      P {c.precision.toFixed(3)} · R {c.recall.toFixed(3)} · n{" "}
                      {commas(c.support)}
                      {c.bilstm !== undefined && (
                        <span className="text-mute">
                          {" "}
                          · baseline F1 {c.bilstm.toFixed(4)}
                        </span>
                      )}
                    </>
                  }
                />
              ))}
            </div>
          </Panel>
        )}

        {test && (
          <Panel
            title="Confusion matrix"
            hint="row-normalised · diagonal is correct, off-diagonal shaded red"
          >
            <Heatmap matrix={test.confusion_matrix} labels={[...CLASS_ORDER]} />
            <div className="mt-4 grid grid-cols-4 gap-2">
              <MiniStat label="TP" value={commas(test.attack_detection.tp)} color="var(--accent2)" />
              <MiniStat label="FP" value={commas(test.attack_detection.fp)} color="var(--rose)" />
              <MiniStat label="FN" value={commas(test.attack_detection.fn)} color="var(--amber)" />
              <MiniStat label="TN" value={commas(test.attack_detection.tn)} color="var(--text-dim)" />
            </div>
          </Panel>
        )}
      </div>

      {/* --- prediction --------------------------------------------------- */}
      {pred && (
        <div className="mt-4 grid gap-4 xl:grid-cols-[1.15fr_1fr]">
          <Panel
            title="Next-target prediction"
            hint="ranked against an oracle that applies the generator's own move distribution — the Bayes-optimal ceiling"
          >
            <GroupedBars
              categories={["hit@1", "hit@3", "hit@5", "MRR"]}
              series={[
                rankSeries("Oracle ceiling", "#5f6f8c", pred.oracle_ceiling),
                rankSeries("GNN", "#22d3ee", pred.test_gnn),
                rankSeries("GNN + Graph-RAG", "#34d399", pred.test_gnn_rag),
                rankSeries("Graph-RAG only", "#a78bfa", pred.rag_only),
                rankSeries("Random reachable", "#3f5a86", pred.random_baseline),
              ]}
              formatter={(v) => v.toFixed(3)}
            />
            <p className="mt-3 text-[13px] leading-relaxed text-dim">
              The GNN reaches{" "}
              <span className="num text-accent">
                {pct(pred.test_gnn.mrr / pred.oracle_ceiling.mrr, 1)}
              </span>{" "}
              of the achievable MRR — the residual gap to a perfect score is attacker entropy, not
              model error, because the next hop is genuinely sampled from that distribution.
            </p>
          </Panel>

          <Panel title="Prediction training" hint="validation MRR and hit@1 per epoch">
            {pred.history?.length ? (
              <LineChart
                series={[
                  {
                    name: "val MRR",
                    color: "#22d3ee",
                    values: pred.history.map((h) => h.mrr),
                  },
                  {
                    name: "val hit@1",
                    color: "#fbbf24",
                    values: pred.history.map((h) => h["hit@1"]),
                  },
                ]}
                xLabels={pred.history.map((h) => h.epoch)}
                yFormat={(v) => v.toFixed(2)}
              />
            ) : (
              <Empty>no training history recorded</Empty>
            )}
            <div className="mt-3 space-y-1">
              <KeyValue k="parameters" v={commas(pred.n_params)} />
              <KeyValue k="technique cards" v={commas(pred.knowledge_base_cards)} />
              <KeyValue
                k="campaign memory"
                v={`${commas(pred.campaign_memory_observations)} observations`}
              />
              <KeyValue k="test moves" v={commas(pred.moves.test)} />
            </div>
          </Panel>
        </div>
      )}

      {/* --- response ----------------------------------------------------- */}
      {resp && (
        <div className="mt-4 grid gap-4 xl:grid-cols-[1fr_1.15fr]">
          <Panel
            title="Response policy"
            hint="reward trades damage prevented against operational disruption"
          >
            <div className="overflow-x-auto">
              <table className="num w-full text-[12.5px]">
                <thead>
                  <tr className="label border-b border-line">
                    <th className="py-2 pr-3 text-left">policy</th>
                    <th className="px-2 py-2 text-right">reward</th>
                    <th className="px-2 py-2 text-right">damage</th>
                    <th className="px-2 py-2 text-right">disruption</th>
                    <th className="px-2 py-2 text-right">contained</th>
                    <th className="py-2 pl-2 text-right">steps</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(resp.policy_comparison)
                    .filter(([, v]) => typeof v === "object")
                    .map(([name, v]) => {
                      const m = v as PolicyMetrics;
                      const best = name === "rl_policy";
                      return (
                        <tr
                          key={name}
                          className="border-b border-line/50 last:border-0"
                          style={best ? { background: "#22d3ee0f" } : undefined}
                        >
                          <td className="py-2 pr-3">
                            <span className={best ? "font-semibold text-accent" : "text-dim"}>
                              {POLICY_LABELS[name] ?? titleCase(name)}
                            </span>
                          </td>
                          <td
                            className="px-2 py-2 text-right font-semibold"
                            style={{ color: m.mean_reward > 0 ? "var(--accent2)" : "var(--rose)" }}
                          >
                            {m.mean_reward.toFixed(3)}
                          </td>
                          <td className="px-2 py-2 text-right">{m.mean_damage.toFixed(2)}</td>
                          <td className="px-2 py-2 text-right">{m.mean_disruption.toFixed(2)}</td>
                          <td className="px-2 py-2 text-right">{pct(m.containment_rate, 0)}</td>
                          <td className="py-2 pl-2 text-right text-mute">
                            {m.mean_steps.toFixed(1)}
                          </td>
                        </tr>
                      );
                    })}
                </tbody>
              </table>
            </div>
            <p className="mt-3 text-[13px] leading-relaxed text-dim">
              Always-isolate contains just as often but at triple the disruption; monitor-only
              contains less than half the episodes. The learned policy is the only one that gets
              both sides of the trade.
            </p>
          </Panel>

          <Panel
            title="Response latency scaling"
            hint={`decision time from 100 to 10,000 nodes · target ≤ ${evalr?.paper_targets.max_latency_10k_nodes_s ?? 4.7}s at the top end`}
          >
            <LineChart
              series={[
                {
                  name: "mean decision (ms)",
                  color: "#22d3ee",
                  values: resp.scaling.map((s) => s.decision_ms.mean ?? 0),
                },
                {
                  name: "p95 decision (ms)",
                  color: "#fbbf24",
                  values: resp.scaling.map((s) => s.decision_ms.p95 ?? 0),
                },
              ]}
              xLabels={resp.scaling.map((s) => compact(s.nodes))}
              yFormat={(v) => v.toFixed(1)}
            />
            <div className="mt-3 grid gap-2 sm:grid-cols-2">
              {resp.scaling.map((s) => (
                <div
                  key={s.nodes}
                  className="flex items-center gap-2.5 rounded-lg border border-line bg-[#0a1120] px-3 py-2"
                >
                  <span className="num text-[13px] font-semibold">{commas(s.nodes)}</span>
                  <span className="label flex-1">nodes · {compact(s.edges)} edges</span>
                  <span className="num text-[12.5px] text-dim">
                    {(s.max_decision_s * 1000).toFixed(1)} ms max
                  </span>
                  <Badge color={s.within_target ? "var(--accent2)" : "var(--rose)"}>
                    {s.within_target ? "within target" : "over"}
                  </Badge>
                </div>
              ))}
            </div>
          </Panel>
        </div>
      )}

      {/* --- end to end + corpus ------------------------------------------ */}
      {evalr && (
        <div className="mt-4 grid gap-4 xl:grid-cols-[1.1fr_1fr]">
          <Panel
            title="End-to-end replay"
            hint={`${commas(evalr.end_to_end.events_replayed)} held-out events pushed through every stage`}
          >
            <div className="mb-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
              <MiniStat
                label="incidents"
                value={commas(evalr.end_to_end.incidents_raised)}
                color="var(--amber)"
              />
              <MiniStat
                label="autonomous"
                value={commas(evalr.end_to_end.autonomous_responses)}
                color="var(--rose)"
              />
              <MiniStat
                label="class accuracy"
                value={pct(evalr.end_to_end.incident_class_accuracy, 2)}
                color="var(--accent)"
              />
              <MiniStat
                label="throughput"
                value={`${evalr.end_to_end.throughput_events_per_s}/s`}
                color="var(--accent2)"
              />
            </div>

            <div className="label mb-2">stage latency (mean / p95 ms)</div>
            <div className="space-y-2">
              {Object.entries(evalr.end_to_end.stage_latency_ms)
                .filter(([k]) => k !== "total_ms")
                .map(([stage, v]) => (
                  <BarRow
                    key={stage}
                    label={stage.replace("_ms", "")}
                    value={v.mean}
                    max={evalr.end_to_end.stage_latency_ms.total_ms.mean}
                    display={`${v.mean.toFixed(2)} / ${v.p95.toFixed(1)}`}
                    color={STAGE_COLORS[stage] ?? "var(--accent)"}
                  />
                ))}
            </div>

            <div className="mt-4">
              <div className="label mb-2">decisions reached</div>
              <div className="flex flex-wrap gap-2">
                {Object.entries(evalr.end_to_end.decisions).map(([d, n]) => (
                  <span
                    key={d}
                    className="num rounded-lg border border-line px-2.5 py-1.5 text-[12.5px]"
                  >
                    <span className="text-dim">{d.toLowerCase().replace(/_/g, " ")}</span>{" "}
                    <span className="font-semibold">{commas(n)}</span>
                  </span>
                ))}
              </div>
            </div>
          </Panel>

          <Panel title="Corpus" hint="synthesised to the paper's stated shape, difficulty frozen before any model was trained">
            <div className="space-y-1">
              <KeyValue k="records" v={commas(evalr.dataset.records)} />
              <KeyValue k="features / classes" v={`${evalr.dataset.features} / ${evalr.dataset.classes}`} />
              <KeyValue
                k="graph"
                v={`${commas(evalr.dataset.graph.nodes)} nodes · ${commas(evalr.dataset.graph.edges)} edges`}
              />
              <KeyValue k="mean degree" v={evalr.dataset.graph.mean_degree.toFixed(2)} />
              <KeyValue
                k="campaigns"
                v={`${commas(evalr.dataset.campaigns.count)} · ${evalr.dataset.campaigns.mean_steps.toFixed(2)} steps avg`}
              />
              <KeyValue k="attack fraction" v={pct(evalr.dataset.attack_fraction, 2)} />
              <KeyValue
                k="stealth records"
                v={`${commas(evalr.dataset.stealth_records)} (${pct(evalr.dataset.stealth_fraction_of_attacks, 1)} of attacks)`}
              />
              <KeyValue k="seed" v={String(evalr.dataset.seed)} />
            </div>

            <div className="mt-4">
              <div className="label mb-2">class distribution</div>
              <StackedBar
                parts={Object.entries(evalr.dataset.class_distribution).map(([k, v]) => ({
                  label: normalizeClass(k),
                  value: v,
                  color: classColor(k),
                }))}
                height={12}
              />
              <div className="mt-2.5 grid grid-cols-2 gap-x-4 gap-y-1">
                {Object.entries(evalr.dataset.class_distribution).map(([k, v]) => (
                  <span key={k} className="flex items-center gap-1.5 text-[11.5px]">
                    <span
                      className="h-2 w-2 shrink-0 rounded-sm"
                      style={{ background: classColor(k) }}
                    />
                    <span className="flex-1 truncate text-dim">{normalizeClass(k)}</span>
                    <span className="num text-mute">{compact(v)}</span>
                  </span>
                ))}
              </div>
            </div>

            <div className="mt-4">
              <div className="label mb-2">campaign-grouped splits</div>
              <div className="grid grid-cols-3 gap-2">
                {Object.entries(evalr.dataset.splits).map(([name, v]) => (
                  <MiniStat
                    key={name}
                    label={`${name} · ${pct(v.fraction, 0)}`}
                    value={compact(v.records)}
                  />
                ))}
              </div>
            </div>
          </Panel>
        </div>
      )}
    </>
  );
}

const STAGE_COLORS: Record<string, string> = {
  detection_ms: "#22d3ee",
  graph_ms: "#60a5fa",
  prediction_ms: "#a78bfa",
  retrieval_ms: "#34d399",
  agents_ms: "#fbbf24",
  response_ms: "#fb7185",
};

/** Policy keys read badly through a generic title-caser ("Rl Policy"). */
const POLICY_LABELS: Record<string, string> = {
  rl_policy: "RL policy (learned)",
  random_policy: "Random policy",
  always_isolate: "Always isolate",
  monitor_only: "Monitor only",
};

const rankSeries = (name: string, color: string, m: RankMetrics) => ({
  name,
  color,
  values: [m["hit@1"], m["hit@3"], m["hit@5"], m.mrr],
});

function TargetTile({
  label,
  value,
  target,
  higherIsBetter,
}: {
  label: string;
  value: number;
  target?: number;
  higherIsBetter: boolean;
}) {
  const meets =
    target === undefined ? true : higherIsBetter ? value >= target : value <= target;
  const color = meets ? "var(--accent2)" : "var(--amber)";
  return (
    <StatTile
      label={label}
      value={value < 0.05 ? value.toFixed(4) : pct(value, 2)}
      accent={color}
      sub={
        target !== undefined ? (
          <span className="flex items-center gap-1.5">
            <Badge color={color}>{meets ? "meets target" : "below target"}</Badge>
            <span className="num text-mute">
              paper {target < 0.05 ? target.toFixed(4) : pct(target, 1)}
            </span>
          </span>
        ) : undefined
      }
    />
  );
}

function StealthCard({
  title,
  color,
  clear,
  stealth,
}: {
  title: string;
  color: string;
  clear: { accuracy: number; n: number };
  stealth: { accuracy: number; n: number };
}) {
  return (
    <div className="rounded-xl border border-line bg-[#0a1120] p-3">
      <div className="text-[13px] font-semibold" style={{ color }}>
        {title}
      </div>
      <div className="mt-2.5 space-y-2.5">
        <div>
          <div className="label">clear records</div>
          <div className="num text-[20.5px] font-semibold">{pct(clear.accuracy, 2)}</div>
          <div className="num text-[11.5px] text-mute">n = {commas(clear.n)}</div>
        </div>
        <div>
          <div className="label">stealth records</div>
          <div className="num text-[20.5px] font-semibold" style={{ color: "var(--violet)" }}>
            {pct(stealth.accuracy, 2)}
          </div>
          <div className="num text-[11.5px] text-mute">n = {commas(stealth.n)}</div>
        </div>
      </div>
    </div>
  );
}

function MiniStat({
  label,
  value,
  color = "var(--text)",
}: {
  label: string;
  value: string;
  color?: string;
}) {
  return (
    <div className="rounded-lg border border-line bg-[#0a1120] px-2.5 py-2">
      <div className="label">{label}</div>
      <div className="num mt-0.5 text-[15px] font-semibold" style={{ color }}>
        {value}
      </div>
    </div>
  );
}
