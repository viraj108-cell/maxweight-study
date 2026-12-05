# Adaptive Scheduling Under Nonstationary Server Performance

Independent, AI-assisted research prototype investigating MaxWeight with discounted UCB in heterogeneous queueing systems. This is a preliminary qualitative reproduction and exploratory extension, not an exact replication or a publication-ready claim of novelty.

## Key findings (V5)

- Mean-only discounting preserves adaptation to global shifts: mean backlog 29.01 vs 59,548.28 (ordinary UCB) after an abrupt switch, and 19.34 vs 5,185.01 under gradual drift at 95% load. Fully discounted UCB remains better during the transition (14.63 and 13.39 respectively).
- Mean-only is competitive in the stationary and local-swap controls; bonus-only discounting does not recover comparable global adaptation. Thus decoupling the two memory mechanisms is a plausible trade-off, not a uniformly superior policy.
- During the final sixth of each global run, mean-only has slightly lower backlog than full discounting, but worse second-half p99 latency. This motivates testing an adaptive bonus schedule, not removing exploration altogether.

**Start here:** [V5 global-change ablation](#v5-global-change-ablation). V5 adds 240 executed runs, including 120 repeated baselines validated against V2/V3, for 4,620 executed V2–V5 runs (4,320 unique configuration/seed combinations under the prior counting convention).

## Key findings (V4)

- In a fully stationary system, discounting at gamma=.999 already increases backlog; at the identical arrival rate to the 95% local-swap test the penalty is 3.35 jobs, versus 16.59 with the swap. At 95% of the stationary system's own static capacity the penalty is 39.23 jobs.
- In the local-swap 95% test, discounting both mean and UCB bonus gives 48.27 jobs, versus 31.68 with neither. Discounting the mean alone gives 32.13, and discounting the bonus alone gives 37.05. The two components interact; a mechanism based only on raw estimation error is inadequate.
- In the local swap, both-discounted UCB has larger optimism bonuses and a greater true-score shortfall on unchanged servers than ordinary UCB. These are diagnostic results, not a proof of mediation or a stability theorem for hybrid policies.

**Start here:** [V4 stationary controls and exploration ablation](#v4-stationary-controls-and-exploration-ablation). All V2/V3 files are preserved. V4 adds 1,320 runs (44 configurations x 30 seeds), including 180 repeat baseline runs that match V3, for 4,380 executed runs across versions V2–V4 (4,200 unique configuration/seed combinations when those 180 repeated baselines are counted once). The initial pilot is not included.

## Key findings (V3)

- In the global switch and gradual-drift tests, gamma=.999 dramatically reduces backlog compared with gamma=1, including at 95% of the worst-regime static capacity for gradual drift.
- In isolated slowdown, recurring contention, **and a single-server preference reversal**, gamma=1 outperforms gamma=.999 at 70%, 85%, and 95% load. A preference reversal alone is therefore not sufficient for globally applied discounting to improve system backlog in this model.
- During the local swap at 95% load, gamma=.999 improves the changed server's raw mean estimation error (7.35 vs 17.04 slots), but worsens it on the nine unchanged servers (6.74 vs 5.69). This motivates selective rather than global discounting; it does not demonstrate causation or validate an adaptive policy.

**Earlier:** [V3 follow-up results](#v3-follow-up-preference-reversal-and-load-stress-test). V2 results are preserved in `results/`; 1,050 new runs and updated paired comparisons are in `followup/`.

## Research question

How does the benefit of discounting depend on the scope, persistence and direction of service-rate changes and on load? Can estimator and confidence-bonus memory be decoupled or adapted by server to balance rapid adaptation and low backlog?

## Source and scope

- Yang, Z., Srikant, R., and Ying, L. (2023). [Learning While Scheduling in Multi-Server Systems with Unknown Statistics: MaxWeight with Discounted UCB](https://proceedings.mlr.press/v206/yang23d.html), AISTATS, PMLR 206, 4275–4312.
- [Expanded version, arXiv:2209.01126v3, June 2, 2023](https://arxiv.org/abs/2209.01126v3), Algorithm 1, Equation 2, Section 6 and Appendix G. **This is the implementation target**, not the proceedings algorithm, which has a different confidence bonus and simulation settings.
- [Authors' proceedings-version code](https://github.com/Multi-wavelength/Learning-While-Scheduling-MaxWeight-With-Discounted-UCB). Consulted for context; no source files copied. The independent implementation here is not checked against the authors' revised-version code.

## Run locally (macOS/Linux)

Python 3.11–3.13 recommended. From this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python experiments.py --runs 2 --horizon 4000 --extension-horizon 2000 --out smoke
OPENBLAS_NUM_THREADS=1 python experiments.py --runs 30 --workers 4 --out rerun
```

The V2 reference run (with the V3 driver additionally recording phase metrics) includes 67 configurations × 30 seeds (2,010 runs). Use `--seed 20261301 --out heldout` for a different seed set; the seed is an integer, not a calendar date. Numba compilation adds overhead. The bundled results use seeds 20261214–20261243, not the pilot seeds. Versions and settings are recorded in `results/config.json`.

## Model

Ten FIFO classes, ten nonpreemptive servers. Independent Bernoulli arrivals; service durations drawn at dispatch and held fixed until completion. Queue lengths include in-service jobs. Available servers choose the class with highest `Q / max(estimated_mean_service_time - bonus, 1)`, where the bonus is `c1 * 100 * sqrt(log(sum(gamma**k))/discounted_count)` and `c1=0.01`. For an unseen pair, we assign denominator 1 as an explicit optimistic initialization convention. Ties select the first class, except random initial selections at slot zero. As in the paper, a server can idle if its chosen class has no waiting jobs, even if other classes do. Each completion of duration s adds gamma**(s-1) to discounted count and gamma**(s-1)*s to discounted service-time sum, after per-slot discounting.

Appendix G defines a discrete Weibull survival P(X>=k)=p**sqrt(k), with a normalization for truncation at 100, yet describes service times on 1..100. We resolve this indexing ambiguity by sampling X conditioned on X<100, then using S=X+1. Explicitly, P(S=s)=(p**sqrt(s-1)-p**sqrt(s))/(1-p**10), s=1..100. The probability grid is 0.001; exact for the reference regimes, rounded for gradual drift. This convention may differ from the authors' unpublished revised simulation implementation. The original reference probabilities are tiled from [[0.5,0.7],[0.8,0.4]] and switch to [[0.8,0.4],[0.5,0.7]].

## Experiment design

| Scenario | Horizon | Original Bernoulli p per class | Change |
|---|---:|---:|---|
| Stationary | 300,000 | .15 | None |
| Switch | 300,000 | .15 | Swap service distributions at 150,000 |
| Gradual | 60,000 | .12 | Linear interpolation over middle third |
| Isolated | 60,000 | .12 | Server 0 has p=.9 during middle third |
| Contention | 60,000 | .12 | Servers 0,2,4 have p=.9 in last quarter of each of four cycles |

The reference scenarios compare gamma=.999 and 1. All extensions compare .99, .995, .999, .9995, .9999, 1, plus known-rate MaxWeight (Oracle). The latter is not an optimal-policy lower bound.

### Load calibration

For each localized scenario, solve a fractional allocation linear program in the most degraded regime. For each class i, require sum_j x_ij / E[S_ij] >= lambda; for each server j, require sum_i x_ij <= 1 and x_ij >= 0. Maximize the common per-class lambda. Then set the arrival probability to rho times this capacity. Degrading a server only increases mean service time here, so its degraded state is the worst regime. This is a static capacity reference, not a measurement of actual busy-server utilization or a proof of stability for the learning policy. It is conservative for time-varying scenarios that can exploit recovery periods.

| Scenario | Capacity per class | Original load | p at 70% | p at 85% | p at 95% |
|---|---:|---:|---:|---:|---:|
| Isolated | .210309 | 57.06% | .147216 | .178763 | .199794 |
| Contention | .154541 | 77.65% | .108178 | .131359 | .146814 |

### Metrics and statistical design

Backlog includes jobs in service and uses every slot in the second half of the fixed arrival horizon, excluding drain. At the horizon, arrivals cease; the final service regime is frozen, existing jobs retain their sampled durations, and the same policy continues until the queue is empty. The contention scenario therefore stays degraded during drain. All 2,010 runs satisfy total arrivals = total completions and cohort arrivals = cohort completions. Latency is arrival-to-completion time in slots; p99 is the per-run empirical 99th percentile (`numpy.quantile(method="higher")`) for every arrival in the second half, then averaged across seeds. It is a full-cohort finite-horizon metric under this drain convention, not a stationary infinite-stream percentile. No censoring correction is needed.

Policies share pre-horizon arrivals, per-server/slot uniforms, and initial choices within seed. During drain, they use a deterministic seed-specific stream consumed at dispatch, which need not align across policies. The V2 paired contrast is gamma=1 minus gamma=.999 within seed. V3 also compares gamma=1 minus gamma=.9999. Report the mean and two-sided 95% Student-t interval with 29 degrees of freedom. These are individual, exploratory intervals, not simultaneous or multiplicity-adjusted intervals. The sweep plots use pointwise t intervals; the reference traces use pointwise normal-approximation bands. Zero values cannot appear on log plots; zero trace values are masked and lower bands clipped to a positive plotting floor. No plotted clipping changes the underlying CSVs.

Estimator diagnostics sample at the beginning of every 100th slot, before dispatch, comparing the raw discounted mean service time (total/count) against the true mean for a job dispatched in the current regime. Pairs with count below 1e-20 have undefined estimates and are excluded from MAE; coverage and mean discounted count (including zero counts) are reported alongside MAE. Discounted counts are weight mass, not independent sample size. Pair-level errors are averaged across seeds only where defined; coverage counts are saved separately. Oracle has no learned estimator and its MAE is undefined. Changing job assignment changes the observations, so the diagnostics are descriptive rather than a controlled estimate of bias or variance.

## Reference results

| Scenario | gamma=.999 mean backlog | gamma=1 mean backlog | gamma=.999 p99 latency | gamma=1 p99 latency |
|---|---:|---:|---:|---:|
| stationary | 10.22 | 9.36 | 52.87 | 48.00 |
| switch | 14.63 | 59,548.28 | 131.90 | 126,365.10 |

The qualitative direction agrees with Figure 4 of the expanded paper. Numeric agreement has not been established. The switch plot is logarithmic.

![Switch experiment](results/switch.png)

## Theory and observed baseline results

The expanded paper, Section 4.1, defines g(gamma) = 4 log(1/(1-gamma))/(1-gamma), for gamma < 1. The memory half-life is log(0.5)/log(gamma). The theoretical block length is distinct from the half-life and neither is the number of completed observations. The released proceedings code instead sets gamma = 1 - 8 log(T)/T; its README specifies T=8192 for nonstationary runs, giving gamma=0.99120028 (half-life 78.42 slots). The expanded paper uses gamma=.999 and c1=.01. The released code also uses a different UCB index; we do not treat these settings as equivalent. See [released max_weight.py](https://github.com/Multi-wavelength/Learning-While-Scheduling-MaxWeight-With-Discounted-UCB/blob/main/max_weight.py) and [repository README](https://github.com/Multi-wavelength/Learning-While-Scheduling-MaxWeight-With-Discounted-UCB).

| gamma | g(gamma), slots | Half-life, slots | Gradual mean Q | Isolated mean Q | Contention mean Q |
|---:|---:|---:|---:|---:|---:|
| 0.99 | 1,842 | 68.97 | 14.25 | 13.40 | 18.66 |
| 0.995 | 4,239 | 138.28 | 11.61 | 10.14 | 13.60 |
| 0.999 | 27,631 | 692.80 | 9.46 | 7.77 | 9.71 |
| 0.9995 | 60,807 | 1,385.95 | 9.75 | 7.53 | 9.25 |
| 0.9999 | 368,414 | 6,931.13 | 47.91 | 7.38 | 9.01 |
| 1 | ∞ (limit) | ∞ | 3,443.10 | 7.26 | 8.96 |

![Baseline backlog](results/sweep_mean_queue.png)

![Full-cohort p99 latency](results/sweep_p99_latency.png)

## Load sweep: mean backlog

| Scenario | Load | .99 | .995 | .999 | .9995 | .9999 | 1 | Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| isolated | 70% | 23.16 | 15.16 | 10.83 | 10.48 | 10.12 | 10.03 | 11.11 |
| isolated | 85% | 310.32 | 40.38 | 18.33 | 17.14 | 16.35 | 16.09 | 17.28 |
| isolated | 95% | 6,024.52 | 1,012.35 | 50.40 | 36.37 | 30.44 | 30.46 | 32.27 |
| contention | 70% | 13.73 | 10.67 | 8.11 | 7.89 | 7.65 | 7.65 | 8.73 |
| contention | 85% | 29.83 | 18.72 | 11.86 | 11.23 | 10.89 | 10.83 | 11.98 |
| contention | 95% | 82.26 | 48.29 | 20.73 | 18.00 | 16.56 | 16.94 | 18.36 |

![Load sweep backlog](results/load_sweep_mean_queue.png)

![Load sweep latency](results/load_sweep_p99_latency.png)

## Paired confidence intervals

Negative gamma=1 minus gamma=.999 differences favor unlimited memory. Positive differences favor .999. Backlog is jobs; p99 is slots.

| Scenario | Load | Backlog difference (95% CI) | p99 difference (95% CI) |
|---|---|---:|---:|
| stationary | base | -0.86 [-0.91, -0.82] | -4.87 [-5.12, -4.61] |
| switch | base | 59,533.64 [59,361.98, 59,705.31] | 126,233.20 [125,634.01, 126,832.39] |
| gradual | base | 3,433.64 [3,286.79, 3,580.49] | 8,257.70 [7,664.46, 8,850.94] |
| isolated | base | -0.50 [-0.58, -0.43] | -4.23 [-4.87, -3.60] |
| isolated | 0.70 | -0.81 [-0.94, -0.67] | -3.80 [-4.45, -3.15] |
| isolated | 0.85 | -2.23 [-2.64, -1.82] | -6.03 [-7.26, -4.80] |
| isolated | 0.95 | -19.95 [-32.97, -6.92] | -60.23 [-96.16, -24.30] |
| contention | base | -0.75 [-0.88, -0.62] | -4.40 [-5.41, -3.39] |
| contention | 0.70 | -0.46 [-0.55, -0.36] | -2.40 [-3.18, -1.62] |
| contention | 0.85 | -1.03 [-1.22, -0.84] | -3.73 [-5.24, -2.23] |
| contention | 0.95 | -3.79 [-5.05, -2.53] | -23.37 [-34.70, -12.03] |

The retaining-memory advantage for gamma=1 versus .999 persists through the 95% static load reference in both localized scenarios. Gamma=.9999 has the lowest observed backlog at 95% in both; the new paired comparisons in V3 find neither difference from gamma=1 statistically resolved at the pointwise 95% level. Under global gradual drift and the sudden regime switch, .999 substantially outperforms 1. The steep growth at .99 under isolated degradation suggests a limited-sample/exploration cost near capacity; causation is not established by these diagnostics. A large finite-horizon backlog is not a proof of instability.

## Estimator diagnostics

![Gradual-drift estimator diagnostics](results/estimator_gradual_base.png)

For gradual drift at .99/.999/1, mean known-pair errors in the second half are 9.24/5.84/11.91 slots, with mean discounted counts per pair of 1.14/11.95/504.91 respectively. This is consistent with a noise-versus-staleness trade-off, not a formal bias–variance decomposition. See the per-scenario/load figures, including `estimator_isolated_0.95.png`. Tracking raw mean estimates is distinct from measuring the UCB-adjusted scheduling index.

## Verification and limitations

The original nine unit tests cover the service distribution, regime boundary, no arrivals, exact two-slot service, seed reproducibility, conservation, last-slot drain, estimator accuracy on deterministic service and load calibration. Conservation assertions hold every slot, and both total and cohort completion are checked after drain. See `results/tests.txt` and `results/validation.txt`.

Remaining limitations: this is a qualitative independent reproduction with 30 rather than 100 seeds, only two of the paper's learning/reference policies, an explicit unseen-pair initialization and Weibull discretization convention, synthetic workloads, and a finite observation horizon. No direct cross-check against the authors' proceedings implementation or proof of stability has been completed. The arithmetic of the confidence bonus was rearranged for efficiency, so bit-for-bit agreement with V1 is not claimed. The expanded paper and released code already vary discounting; novelty is not claimed. Our load and drain definitions are explicit modeling choices. The results motivate a change-aware estimator, but do not establish that one will outperform fixed discounting. No real machine measurements or adaptive estimator are included.

## Files

- `simulator.py`: scheduling, load calibration, drain and raw estimate tracking.
- `experiments.py`: experiment driver, paired intervals and plots.
- `test_simulator.py`: 12 tests, including three new swap/capacity checks.
- `results/per_run.csv`, `summary.csv`, `paired_summary.csv`, `paired_per_seed.csv`: run-level data and contrasts.
- `results/sampled_queue_traces.npz`: per-seed sampled backlog; keys `scenario__load__policy`.
- `results/estimator_traces.npz`: arrays [seed, sampled slot, metric], metric order MAE, coverage, discounted count.
- `results/estimator_pair_mae.npz` and `estimator_pair_seed_counts.npz`: [sampled slot, class, server] mean absolute error and number of contributing seeds. NaN = undefined.
- `results/config.json`: actual seed list and environment versions.
- `STUDY_GUIDE.md`: hands-on work and theory exercises.

## V3 follow-up: preference reversal and load stress test

### Design

The V2 local slowdown makes all job types equally slow on a degraded server. To test whether reversal of the relative service-time ordering is sufficient to favor global discounting, `local_swap` changes only column 0 of the 10x10 service matrix to `SWITCH[:,0]` in slots 20,000–39,999, restoring `BASE` thereafter. The even/odd classes exchange p=.5 and p=.8 (mean 4.662 and 17.905 slots). This is a preference reversal, not a uniform slowdown. The remaining nine servers are unchanged. All policies use the same globally applied gamma, V2 initialization and c1=.01. We use the same 30 seeds as V2 to facilitate comparisons (not an independent held-out seed set), six gammas plus known-rate MaxWeight, a 60,000-slot arrival horizon and the V2 drain rule. We also report backlog for each third of the horizon, including the full active swap interval; for gradual drift the last third is the final shifted regime, not restoration.

The static common arrival-rate capacity is .2381935 before and after the swap and .2129654 during it. For gradual drift we solve the LP over **every distinct quantized service matrix** in the actual 60,000-slot environment and use the minimum (.1386201). Arrival probabilities are the chosen fraction of these minima. Thus gradual baseline p=.12 is already 86.57% of worst-regime capacity; the new 85% point is slightly lower, and 95% is higher. These are static capacity references, not utilization measurements. Swap and uniform slowdown have different capacities, magnitudes, and arrival probabilities even at the same nominal load; this is a targeted counterexample, not a fully matched causal factorial experiment.

| Scenario | Load | Per-class arrival probability |
|---|---:|---:|
| Local swap | 70% | .149076 |
| Local swap | 85% | .181021 |
| Local swap | 95% | .202317 |
| Gradual | 85% | .117827 |
| Gradual | 95% | .131689 |

Run the new experiment and the analysis using the bundled V2 results:

```bash
OPENBLAS_NUM_THREADS=1 python followup.py --workers 4
python analyze_followup.py
python -m unittest -v
```

### New mean backlog results



1. Cross-check proceedings stationary 1+Bernoulli configuration (arrival .75), using the proceedings-specific UCB formula and gamma mapping, against released `max_weight.py`. Match settings and compare independent seeded distributions, not necessarily identical sample paths.
2. Prototype fast/slow estimators with a calibrated disagreement threshold; test against best fixed gamma on held-out seeds, accounting for exploration and threshold tuning.
3. Collect real service durations from multiple machines under controlled load and document workload, hardware and measurement protocol.
4. Write a two-page report only after the checks and measurements.
| Scenario | Load | .99 | .995 | .999 | .9995 | .9999 | 1 | Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| local_swap | 0.70 | 22.85 | 15.23 | 10.96 | 10.62 | 10.51 | 10.19 | 11.09 |
| local_swap | 0.85 | 150.88 | 38.14 | 18.84 | 17.61 | 17.32 | 16.52 | 17.77 |
| local_swap | 0.95 | 5,417.33 | 756.46 | 48.27 | 36.91 | 33.39 | 31.68 | 31.98 |
| gradual | 0.85 | 13.70 | 11.06 | 9.07 | 9.39 | 29.84 | 2,935.01 | 9.44 |
| gradual | 0.95 | 20.71 | 16.33 | 13.39 | 16.59 | 208.93 | 5,185.01 | 12.45 |

![Follow-up backlog sweep](followup/sweep_mean_queue.png)

![Follow-up latency sweep](followup/sweep_p99_latency.png)

![Local swap time series](followup/swap_trace.png)

### Paired backlog contrasts

All contrasts are gamma=1 minus the indicated discount factor. Negative values favor gamma=1. Pointwise two-sided 95% paired t intervals, 30 seeds; exploratory and not multiplicity adjusted.

| Scenario | Load | 1 minus .999 (95% CI) | 1 minus .9999 (95% CI) |
|---|---:|---:|---:|
| local_swap | 0.70 | -0.77 [-0.91, -0.63] | -0.33 [-0.47, -0.18] |
| local_swap | 0.85 | -2.32 [-2.67, -1.96] | -0.80 [-1.20, -0.41] |
| local_swap | 0.95 | -16.59 [-22.72, -10.46] | -1.70 [-2.98, -0.43] |
| gradual | 0.85 | 2,925.95 [2,785.63, 3,066.26] | 2,905.18 [2,765.96, 3,044.40] |
| gradual | 0.95 | 5,171.62 [5,057.40, 5,285.84] | 4,976.08 [4,859.68, 5,092.47] |
| isolated | 0.70 | -0.81 [-0.94, -0.67] | -0.09 [-0.22, 0.04] |
| isolated | 0.85 | -2.23 [-2.64, -1.82] | -0.25 [-0.64, 0.14] |
| isolated | 0.95 | -19.95 [-32.97, -6.92] | 0.01 [-1.53, 1.55] |
| contention | 0.70 | -0.46 [-0.55, -0.36] | 0.00 [-0.08, 0.09] |
| contention | 0.85 | -1.03 [-1.22, -0.84] | -0.06 [-0.23, 0.10] |
| contention | 0.95 | -3.79 [-5.05, -2.53] | 0.37 [-0.26, 1.01] |

The local swap does not reverse the V2 finding: gamma=1 beats both .999 and .9999 on the primary metric at all three loads. At 95% load, the 1-minus-.999 contrast is -32.96 [-44.53,-21.39] jobs in the full active swap period and -5.11 [-6.12,-4.09] after restoration. For gradual drift, .999 wins at both new loads. For the original isolated and contention 95% experiments, .9999's small observed backlog advantage over 1 is not resolved by the intervals. Failure to reject zero is not evidence of equivalence.

### Changed vs unchanged server estimates

![Server-specific raw estimation error](followup/server_error.png)

At 95% load during the swap, .999/.9999/1 respectively give server-0 raw mean MAE 7.35/14.63/17.04 slots, and unchanged-server MAE 6.74/6.20/5.69 slots. These are descriptive averages of the saved per-slot/per-pair seed means over the active swap, not independent observations or a formal bias–variance decomposition. Global discounting improves the changed server's estimate but hurts estimation on the stable pairs; this is consistent with the hypothesized tradeoff, not proof that it causes the observed backlog difference. Note also that flattening preferences to ties in the original slowdown does change relative rates; stale estimates can affect the queue-weighted decision even when the strict ranking does not reverse. A local preference reversal is not sufficient for .999 to win, but the test cannot establish that locality alone explains the outcome or whether reversals are necessary for discounting to help in general. A future factorial test should vary the number of changed servers, magnitude, persistence, rank reversal, and load at matched absolute arrival rates and compare selective vs global discounting.

### Validation and outputs

1,050 additional simulation runs (35 configurations x 30 seeds), 2,010 preserved V2 runs, 3,060 distinct run keys total. Every run passes both arrival/completion conservation checks; all 12 unit tests pass. `followup/paired_summary.csv` and `paired_per_seed.csv` include both V2 and V3 contrasts, including full-phase metrics for new runs. `followup/summary.csv`, `per_run.csv`, trace and error archives contain only the new runs. See `followup/tests.txt`, `validation.txt`, and `config.json`. The simulator remains AI-assisted; the new test and analysis were AI-assisted as well. No claim of personal authorship or external validation is made.

## January follow-up (not implemented)

1. Cross-check proceedings stationary 1+Bernoulli configuration against released code.
2. Prototype selective and fast/slow estimators with held-out seeds and matched causal controls.
3. Collect real machine service durations under controlled load.
4. Write a two-page report after validation.


## V4 stationary controls and exploration ablation

### Design

`controls.py` uses the V3 60,000-slot horizon, seeds 20261214–20261243, identical per-slot arrival and service uniforms, c1=.01, and unchanged second-half backlog and second-half-arrival cohort p99 measures. The drain is unchanged. `simulator.py` and the V2/V3 artifacts are untouched; the diagnostic variant is in `ablation_simulator.py`.

- `stationary_matched`: the BASE matrix is constant; arrival probabilities match the V3 local-swap rates at 70%, 85%, and 95% of the swap's minimum static capacity. BASE capacity is 0.2381934965; swap minimum is 0.2129653758. Matched stationary loads relative to BASE are about 62.6%, 76.0%, and 84.9%, respectively. These are capacity ratios, not measured utilization.
- `stationary_own`: 95% of BASE capacity (arrival probability 0.2262838217 per class). It is a different arrival stream from the matched control, not an identical-arrivals comparison.
- All stationary controls test all six original gamma values and known-rate MaxWeight. The 2x2 ablation uses gamma values .999 and 1 independently for the mean and bonus. It is run at all three local-swap loads and both 95%-labeled stationary controls.
- For the local swap, server 0 changes at slot 20,000 and restores at 40,000. The primary outcome uses slots [30,000,60,000); the active-swap diagnostic uses [20,000,40,000). Phase-specific metrics are retained. All paired CIs are pointwise Student-t intervals, without multiple-comparison correction.

### Matched stationary results

Mean backlog (jobs):

| gamma | matched 70% | matched 85% | matched 95% | stationary own 95% |
|---:|---:|---:|---:|---:|
| .99 | 20.77 | 81.35 | 4536.99 | 14970.66 |
| .995 | 13.98 | 26.46 | 87.04 | 5979.63 |
| .999 | 10.07 | 15.72 | 24.39 | 90.77 |
| .9995 | 9.76 | 14.93 | 22.94 | 58.84 |
| .9999 | 9.33 | 14.30 | 21.34 | 50.26 |
| 1 | 9.28 | 14.14 | 21.04 | 51.55 |
| Oracle | 10.38 | 15.50 | 22.37 | 50.47 |

Gamma=.999 minus gamma=1 (positive favors no discounting): matched 70% +0.80 [0.73,0.87]; matched 85% +1.57 [1.30,1.85]; matched 95% +3.35 [2.81,3.89]; own 95% +39.23 [30.86,47.59]. The latter is a 76.1% observed increase. Gamma=.9999 vs 1 is not distinguishable by these pointwise intervals in the stationary controls (own 95% difference -1.29 [-3.04,0.47]). At matched 95%, the difference-in-discount-penalty (swap minus stationary) is +13.24 [7.11,19.37]. This isolates the effect of introducing the swap at fixed arrival rate, but the swap changes both relative rates and static capacity; it does not isolate preference change independently of load headroom. The paper's reported comparable stationary performance pertains to its own configuration, not an unconditional equality guarantee.

![Stationary sweep](controls/stationary_sweep.png)

### Factorial ablation

Maintain two discounted counts for each pair: N_m with discount gamma_m for the mean S_m/N_m, and N_b with discount gamma_b for the bonus. The bonus is c1*100*sqrt(log(W_b)/N_b), where W_b is the sum of gamma_b powers up to the current slot. Completion weights, per-slot updates and unseen-pair rules remain as in V3, except each count follows its own gamma. Keeping gamma_b=1 does not disable UCB or exploration; it gives the confidence formula an undiscounted count and horizon. The hybrid bonus is not a calibrated confidence bound for the hybrid mean, and no theorem is claimed. Diagonal gamma_m=gamma_b policies are identical to V3.

| mean / bonus | local swap 70% | local swap 85% | local swap 95% | matched stationary 95% | stationary own 95% |
|---|---:|---:|---:|---:|---:|
| 1 / 1 | 10.19 | 16.52 | 31.68 | 21.04 | 51.55 |
| .999 / 1 | 10.19 | 16.72 | 32.13 | 21.60 | 50.42 |
| 1 / .999 | 10.84 | 17.93 | 37.05 | 22.42 | 60.68 |
| .999 / .999 | 10.96 | 18.84 | 48.27 | 24.39 | 90.77 |

At local swap 95%, relative to neither: mean-only +0.44 [-1.33,2.21]; bonus-only +5.36 [2.39,8.33]; both +16.59 [10.46,22.72]. Holding mean discounting fixed, switching the bonus from discounted to undiscounted reduces backlog by 16.14 [9.78,22.51] (approximately 97% of the observed full-discount penalty). This is a descriptive contrast, not a causal mediation percentage. The interaction (both - mean-only - bonus-only + neither) is +10.78 [4.25,17.32], so a simple additive decomposition would be misleading. At stationary own 95%, the same interaction is +31.22 [22.89,39.54]. Both components matter and the interaction is substantial. The mean-only hybrid is not shown to outperform ordinary UCB; the interval includes zero and this is not an equivalence test.

![Factorial ablation](controls/factorial_ablation.png)

### Diagnostics (local swap 95%, during active reversal)

| mean / bonus | MAE server 0 | MAE other 9 | raw bonus server 0 | raw bonus other 9 | relative true-score shortfall other 9 |
|---|---:|---:|---:|---:|---:|
| 1 / 1 | 17.04 | 5.69 | 0.80 | 0.66 | 1.44% |
| .999 / 1 | 18.02 | 11.20 | 0.54 | 0.57 | 7.54% |
| 1 / .999 | 12.47 | 2.04 | 3.69 | 2.44 | 1.07% |
| .999 / .999 | 7.35 | 6.74 | 2.57 | 3.38 | 9.37% |

MAE and raw/effective bonuses are averaged over sampled known pairs and seeds, without workload weights. Effective bonus accounts for the denominator floor at 1. Decision diagnostics evaluate each free-server selection with positive true MaxWeight score using that policy's own current queue vector; mismatch can include tied choices, so relative score shortfall is more informative. True-score shortfall is 1 - selected true score / best true score. These are local action diagnostics, not comparisons on identical queue states across policies, nor an optimal-policy regret measure. Diagnostic choices may include selected queues with no waiting jobs, consistently with V3. The per-run file also includes dispatch counts and mean true service time of dispatched classes, plus the fraction of decisions with strictly lower true score and an actual dispatch.

Notably, the mean-only hybrid has **worse** raw MAE than both-discounted UCB on both server groups, despite much lower system backlog. Bonus-only has lower unchanged-server MAE than ordinary UCB, yet higher backlog. Both results warn against treating overall raw MAE as the causal explanation. Discounted bonuses and changed assignment/sampling patterns plausibly contribute; the ablation gives intervention evidence for the combined update mechanisms, not proof that every extra exploratory action caused delay. For follow-up, consider server-specific discounting and a separate bonus calibration policy, tested on held-out seeds.

![Mechanism diagnostics](controls/mechanism_diagnostics.png)

### Reproduce and validate

```bash
OPENBLAS_NUM_THREADS=1 python controls.py --runs 30 --workers 4
python analyze_controls.py
python -m unittest -v
```

`controls/per_run.csv` stores all 1,320 outcomes, `summary.csv` the configuration means, `paired_summary.csv` the pointwise paired contrasts (including factorial interaction and difference-in-penalty), and `paired_per_seed.csv` the seed-level differences. `validation.txt` confirms job conservation and matching V3 metrics for 180 repeated diagonal runs, `tests.txt` records 17 passing unit tests. Tests also compare all six diagonal policy outputs against V3 on a smaller deterministic input, check oracle score-shortfall, and verify hybrid drain and reproducibility. The seeds are reused for comparability; these are exploratory results, not held-out confirmation. The stationary controls do not rule out a shared modeling/implementation error; an external cross-check with the authors' code remains outstanding. Large backlog on the finite horizon is not proof of instability. No claims of novelty, real-machine validation, or transferred queue stability guarantees are made. AI assistance was used in developing these extensions and their analysis.

## V5 global-change ablation

The V4 hybrid policies were tested on two global-change settings without altering the simulation kernel or c1=.01. Four policies x two scenarios x 30 paired seeds (20261214–20261243). Abrupt switch: 300,000 slots, switch at 150,000, arrival probability .15 per class (about 63% of minimum static capacity). Gradual drift: 60,000 slots, drift from 20,000 to 40,000, 95% of minimum static capacity across quantized regimes, arrival probability .1316890867. These match previous settings, not each other in load or horizon. Second-half backlog and full second-half arrival cohort p99 are the primary performance metrics; final sixth backlog is a descriptive late-run diagnostic. Same arrivals/service uniform streams by seed, same drain and pointwise paired Student-t intervals.

| mean / bonus gamma | abrupt switch backlog | gradual drift backlog | abrupt p99 | gradual p99 |
|---|---:|---:|---:|---:|
| 1 / 1 | 59548.28 | 5185.01 | 126365.10 | 12152.03 |
| .999 / 1 | 29.01 | 19.34 | 476.77 | 119.40 |
| 1 / .999 | 54223.33 | 3941.71 | 84596.67 | 6865.77 |
| .999 / .999 | 14.63 | 13.39 | 131.90 | 83.30 |

Mean-only minus fully discounted backlog: abrupt +14.38 [9.68,19.08]; gradual +5.95 [3.57,8.33]. Mean-only minus ordinary UCB: abrupt -59519.26 [-59690.64,-59347.89]; gradual -5165.67 [-5279.04,-5052.30]. Mean-only retains substantial adaptation but full discounting is better over the second half, especially for tail latency. Bonus-only also improves on ordinary UCB but remains far worse than either mean-discounting policy. Late-run final-sixth mean-only vs both backlog: abrupt 9.60 vs 10.16, difference -0.57 [-0.64,-0.50]; gradual 7.91 vs 8.29, difference -0.39 [-0.49,-0.29]. These intervals are exploratory, not multiplicity-adjusted. Late-run results do not establish a steady-state theorem. The pattern suggests an exploration/adaptation trade-off; the hybrid confidence formula is not calibrated and the paper's stability guarantee does not transfer. No claim that bonus inflation alone explains the result. Test c1 sensitivity, additional loads and held-out seeds in future work; external cross-validation is still pending. AI assistance was used throughout.

![Global ablation](global_changes/global_ablation.png)

Run `OPENBLAS_NUM_THREADS=1 python global_ablation.py --workers 4` from the repository root. `global_changes/` includes per-run metrics, paired contrasts, traces, configuration, plot, and validation. All 240 runs conserve jobs; all 120 diagonal reruns match the saved prior metrics. All 17 existing unit tests pass. The initial analysis pass selected oracle rows as well as ordinary UCB when checking gamma=1; this was corrected by excluding the oracle and the saved results were revalidated without modifying any simulation outputs.
