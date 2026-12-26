# Adaptive AI for RF optimization: when does a forecast help a reinforcement learning agent?

Code for the paper *When Does a Forecast Help a Reinforcement Learning Agent? Matched Controls and Evidence from Real and Synthetic 5G Throughput Traces* (Osiezagha, Adeel and Li, Teesside University). The study is part of the thesis *Adaptive AI Systems for Forecasting and Improving Communication Outcomes*.

The paper proposes a matched-control protocol for testing whether a forecast helps a reinforcement learning (RL) agent: a reactive agent with the same input size (Reactive-8), a shuffled-forecast control (FusedShuffled), aligned rewards, trace-level intervals and a verdict rule fixed before evaluation. It applies the protocol to downlink (DL) throughput on 83 public 5G drive-test traces and 100 synthetic traces.

**All throughput gains are simulated.** The action effects are expert-specified and not calibrated against live-network data, so the results do not predict gains in a deployed network.

## Notebooks

All four notebooks are saved with their outputs, from the runs reported in the paper.

| File | Content |
|---|---|
| `01_single_trace_forecasting_and_matched_control.ipynb` | Forecasting benchmark on all 83 traces (Track A global with covariates, Track B global without covariates, Track C per-trace univariate; extension of Santos and Almeida, 2025), the inverse-RMSE ensemble, and the single-trace tabular Q-learning case study (Fused versus Reactive, 20 paired 200-step segments, seed 42), run as the matched comparison. |
| `01a_single_trace_unmatched_comparison.ipynb` | The unmatched single-trace comparison (Ensemble-Fused versus the baseline agent, 20 segments, seed 42) with the paired tests quoted in the paper (SO +0.79 pp, 95% interval 0.53 to 1.05, 17/20 segments, Wilcoxon p = 0.000027; MO identical). |
| `02_multitrace_cv_confirmation_synthetic_persistent.ipynb` | The multi-trace study, sections 1 to 8: trace screening, forecaster selection and training, four-fold trace-level cross-validation of DQN agents (SO and MO; Reactive, Fused, Reactive-8, FusedShuffled), held-out confirmation traces, forecast-skill and dose-response analyses, synthetic changing environments, Experiment B (forecaster refit on each synthetic trace, post hoc) and Experiment C (persistent testbed, including its confirmation traces and the reference controllers, with the dynamic-programming planner results). |
| `03_multitrace_persistent_adaptivity.ipynb` | The same sections 1 to 8 as notebook 02, followed by section 8.7, the adaptivity analysis in the persistent testbed (inference only). With the same `RUN_TAG` it loads the checkpoints saved by notebook 02 instead of retraining. |
| `synth_gen.py`, `generator_config.json` | Generator for the 100 synthetic traces (Good 34, Bad 33, Ugly 33; master seed 20261103). |
| `requirements.txt` | Exact package versions (Python 3.14.6). |

## Data

Neither dataset is stored here.

- **UCC 5G production dataset** (Raca et al., 2020): download it and put the per-trace CSV files in `5G-production-dataset/` next to the notebooks, or change `DATA_FOLDER` in the setup cell.
- **Synthetic traces:** `python synth_gen.py Synthetic_5G_100traces` writes the 100 traces and a `manifest.csv`. Keep this folder outside `5G-production-dataset/`; notebook 02 expects `Synthetic_5G_100traces/` next to them.

## How to run

1. `pip install -r requirements.txt` in a Python 3.14 environment. The notebooks were run in the same environment.
2. Run notebook 01 for the benchmark and single-trace study. Track C (AutoARIMA with expanding-window refits) is slow; it checkpoints to a local `.pkl` file and can be resumed.
3. Run notebook 02 top to bottom (notebook 03 afterwards, with the same `RUN_TAG`, for section 8.7). Artifacts go to `<RUN_TAG>_artifacts/` (default `part3_cv4_run1_artifacts`). After a kernel restart keep the same `RUN_TAG` to resume, or change it to start from scratch. Each regime trains 4 folds x 10 seeds (seeds 42 to 51) per objective, which gives 320 DQN agents in the cross-validation, and again for the persistent testbed.
4. The confirmation and synthetic evaluation cells write an "evaluated" flag file and report "evaluation #2 or later" when re-run. They only load saved weights; nothing is retrained or tuned. In the paper, the confirmation cell was executed twice for evaluation only and the reported numbers are from the second execution.
5. If LightGBM and PyTorch crash together at import, import `torch` before `lightgbm`.

Random seed 42 is set for NumPy, Python and PyTorch, with `random_state` 42 for LightGBM and Random Forest. Threads: notebooks 01 and 03 limit PyTorch to 1 thread and notebook 02 uses 2; LightGBM uses 1 thread and Random Forest 2 jobs in the multi-trace notebooks. All runs were CPU only.

## Design

- **Splits.** Each trace is split 80% development and 20% chronological holdout. Normalisation is per-trace min-max fitted on the development portion only.
- **Traces.** 20 eligible traces (zero DL at most 5%) form the RL cross-validation set. 21 confirmation traces (zero DL above 5% up to 40%, at least 60 aligned holdout steps) are used with frozen agents. 42 traces with more than 40% zero DL appear only in the forecasting benchmark.
- **Forecaster for RL.** Top 4 of LightGBM, Random Forest, linear regression, Block RNN and Transformer by pooled inner-CV RMSE, inverse-RMSE weights, trained once on the pooled development windows of the 20 eligible traces. The benchmark in notebook 01 is a separate fit.
- **Agents.** Reactive (7 inputs), Fused (8 inputs with forecast), Reactive-8 (8 inputs, last DL in the forecast slot) and FusedShuffled (forecast permuted in time within each trace's held-out window). Multi-trace agents are DQNs trained by four-fold trace-level cross-validation (15 training, 5 test traces per fold); the single-trace study uses tabular Q-learning.
- **Decision lead.** 3 steps, assumed and not tuned.
- **Rewards.** SO is the normalised DL gain of the action. MO is 0.50 DL gain plus KPI shifts (RSRP 0.15, RSRQ 0.15, RSSI 0.10, CQI 0.08, SNR 0.02), each divided by the trace's development range. No forecast-dependent or volume terms.
- **Non-persistent testbed.** An action changes DL three steps later only; this is effectively a contextual bandit.
- **Persistent testbed.** The agent chooses a setting every step; each choice takes effect three steps later, and the setting in force applies its effect to that step. A change of setting costs 10% of landing-step DL, and gamma is 0.9. The reward is credited at the decision step from the landing-step DL, so delayed reward feedback is not modelled. Persistence means continuity under repeated decisions.
- **Reference controllers.** Best constant action, greedy controllers (last DL and forecast), and an oracle. In the persistent testbed a dynamic-programming planner on the last observed DL is an offline reference that uses the whole trace in advance.
- **Verdict rule.** Cross-validation: SUPPORTED if the traces-by-seeds 95% interval for Fused minus Reactive-8 is above zero under SO and MO. Confirmation: met if the trace-level intervals for Fused minus Reactive and Fused minus FusedShuffled are above zero under both objectives. Intervals are percentile intervals from 5,000 bootstrap replicates.

## Main results (simulation; see the paper)

| Test | Result |
|---|---|
| 20 real traces, four-fold CV, Fused minus Reactive-8 | SO +1.57 Mbps, MO +1.56 Mbps; both intervals above zero (SUPPORTED) |
| 21 confirmation traces, non-persistent | Criterion met under SO and MO; Fused minus Reactive-8 +0.74 (SO) and +0.56 (MO) Mbps |
| 100 synthetic traces, frozen forecaster | Not supported (-0.13 Mbps, interval includes zero) |
| 100 synthetic traces, refit forecaster (post hoc) | +2.21 Mbps, concentrated in the Good tier; exploratory |
| Persistent testbed, confirmation traces | Criterion not met under SO or MO |
| Reference controllers | Greedy controllers that use the known action effects beat every learned agent in the non-persistent testbed; the offline planner beats Fused in the persistent testbed on the real cross-validation and confirmation traces (not run on the synthetic traces) |
| Adaptivity | Agents adapt their action mix to the environment; the forecast does not make them adapt more |

## Reference

Raca, D., Leahy, D., Sreenan, C. J., & Quinlan, J. J. (2020). Beyond throughput, the next generation: A 5G dataset with channel and context metrics. In *Proceedings of the 11th ACM Multimedia Systems Conference (MMSys '20)* (pp. 303-308). ACM. https://doi.org/10.1145/3339825.3394938
