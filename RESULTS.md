# CloudShieldGPT++ — Results

*Generated 2026-08-15 15:17 · seed 20260814 · agent backend `offline`*

## 1. Experimental setup

| Property | Configured | Realised |
| --- | --- | --- |
| Records | 2,450,000 | 2,450,000 |
| Features | 42 | 42 |
| Classes | 8 | 8 |
| Graph nodes | 185,000 | 185,000 |
| Graph edges | 1,250,000 | 1,250,000 |
| Split | 70 / 15 / 15 | 70.0 / 15.0 / 15.0 |
| Attack campaigns | 26,000 | 26,000 (125,032 steps) |
| Attack record share | — | 38.3% |
| Stealth (attenuated) attack records | — | 102,797 (10.9% of attacks) |

## 2. Headline metrics vs paper targets

| Metric | Paper target | Achieved | Status |
| --- | ---: | ---: | :---: |
| Accuracy | 98.4% | 99.20% | ✅ |
| Macro F1 | 98.3% | 98.84% | ✅ |
| Weighted F1 | 98.3% | 99.20% | ✅ |
| False-positive rate | 0.4% | 0.38% | ✅ |
| End-to-end incident latency (mean) | ≤ 1.2 s | 0.047 s | ✅ |
| Max response latency @ 10,000 nodes | ≤ 4.7 s | 1.20 ms | ✅ |

## 3. Detection comparison

All models share the split, scaler, loss, class weighting and the FPR-calibrated operating point fitted on validation data only.

| Model | Accuracy | Macro F1 | Weighted F1 | FPR | Clear records | Stealth records | Params |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bi-LSTM (temporal only) | 99.07% | 98.67% | 99.07% | 0.406% | 99.50% | 89.30% | 172,808 |
| CloudShieldGPT++ (full) | 99.20% | 98.84% | 99.20% | 0.381% | 99.52% | 91.76% | 402,856 |

## 5. Attack-path prediction

Ranking the attacker's next asset among reachable candidates on held-out campaigns. The oracle row applies the generator's own move-selection distribution and is therefore the Bayes-optimal ceiling.

| Method | Hit@1 | Hit@3 | Hit@5 | MRR |
| --- | ---: | ---: | ---: | ---: |
| Random | 16.3% | 38.1% | 51.6% | 0.327 |
| Graph-RAG retrieval only | 22.8% | 47.4% | 60.7% | 0.400 |
| GNN | 24.2% | 49.4% | 63.1% | 0.416 |
| GNN + Graph-RAG fusion | 24.0% | 49.3% | 62.9% | 0.415 |
| **Oracle ceiling** | 24.4% | 50.0% | 63.5% | 0.419 |

## 6. Autonomous response policy

Sub-estate of 500 assets, 60 episodes per policy.

| Policy | Mean reward | Containment | Mean damage | Mean disruption | Steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| **RL (double-DQN)** | +1.28 | 100% | 0.21 | 0.50 | 1.55 |
| Always isolate | -0.17 | 100% | 0.32 | 1.62 | 1.78 |
| Random | -0.30 | 100% | 0.90 | 1.13 | 3.27 |
| Monitor only | -14.24 | 45% | 11.59 | 0.00 | 29.97 |

## 7. Response latency scaling

Target: maximum 4.7 s at 10,000 nodes.

| Estate nodes | Edges | Mean (ms) | p95 (ms) | Max (ms) | Max episode (s) | Containment | Within target |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 100 | 477 | 0.42 | 0.54 | 0.59 | 0.004 | 100% | ✅ |
| 500 | 3,168 | 0.45 | 0.63 | 0.66 | 0.005 | 100% | ✅ |
| 2,500 | 32,071 | 0.43 | 0.65 | 0.77 | 0.003 | 100% | ✅ |
| 10,000 | 119,711 | 0.47 | 0.77 | 1.20 | 0.003 | 100% | ✅ |

## 8. End-to-end pipeline

Replayed 4,000 held-out events in chronological order; 1,545 raised an incident (38.6%), 1,482 triggered autonomous response.

| Stage | Mean (ms) | p95 (ms) | Max (ms) |
| --- | ---: | ---: | ---: |
| Detection | 7.38 | 30.01 | 270.48 |
| DAEG update | 1.52 | 8.56 | 23.37 |
| Next-target prediction | 2.74 | 5.30 | 114.99 |
| Graph-RAG retrieval | 32.83 | 189.26 | 302.29 |
| Multi-agent analysis | 0.36 | 0.46 | 3.37 |
| Autonomous response | 1.72 | 7.35 | 20.03 |
| **Total** | 46.55 | 217.04 | 486.96 |

**Decision distribution:** autonomous response 1482, analyst escalation 50, analyst review 13

**Throughput:** 45 events/s single-threaded replay.

## 9. Figures

- `artifacts/figures/detection_comparison.png`
- `artifacts/figures/latency_scaling.png`
- `artifacts/figures/prediction.png`
- `artifacts/figures/confusion_matrix.png`
