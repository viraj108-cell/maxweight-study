# Adaptive Scheduling Under Nonstationary Server Performance

**Biraj Ghimire · Texas State University**

An AI-assisted, independent simulation study of MaxWeight with discounted UCB in heterogeneous queueing systems, following the [expanded version](https://arxiv.org/abs/2209.01126v3) of Yang, Srikant and Ying's AISTATS 2023 paper. This is a preliminary qualitative reproduction and exploratory extension, not an exact replication or a claim of a new stability theorem.

## Main findings

- Global discounting can increase backlog in stationary and localized-change settings, particularly near capacity. In the single-server preference reversal at 95% of minimum static capacity, mean backlog was 48.27 with γ = .999 versus 31.68 with γ = 1 (paired difference 16.59 jobs; 95% CI 10.46–22.72).
- Discounting the mean estimator alone gave 32.13 jobs in that same experiment, close to the undiscounted baseline (paired difference 0.44; 95% CI −1.33–2.21). The ablation and exploration diagnostics suggest an interaction between estimation and exploration, rather than a simple explanation based on mean-estimation accuracy.
- Mean-only discounting also retained substantial adaptation under global changes, although full discounting gave lower transition-period backlog and tail latency. This motivates studying separate, potentially change-aware memory for estimation and exploration.

## Results at a glance

Each cell reports mean system backlog over the second half of the arrival horizon, averaged over 30 paired seeds. Lower is better. Discounted components use γ = .999; others use γ = 1.

| Policy | Stationary at own 95% | Local swap at 95% | Abrupt global switch | Gradual drift at 95% |
|---|---:|---:|---:|---:|
| Neither discounted | 51.55 | 31.68 | 59,548.28 | 5,185.01 |
| Mean only | 50.42 | 32.13 | 29.01 | 19.34 |
| Bonus only | 60.68 | 37.05 | 54,223.33 | 3,941.71 |
| Both discounted | 90.77 | 48.27 | 14.63 | 13.39 |

These scenarios have different arrival rates and horizons; they are not a matched causal comparison across columns. Load percentages refer to minimum static capacity across service regimes, not measured utilization.

![Global-change ablation: mean total jobs over time, log scale](global_changes/global_ablation.png)

[Local ablation](controls/factorial_ablation.png) · [Stationary controls](controls/stationary_sweep.png) · [Exploration diagnostics](controls/mechanism_diagnostics.png)

## Reproduce

Python 3.11–3.13 recommended (macOS/Linux). From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python experiments.py --runs 2 --horizon 4000 --extension-horizon 2000 --out smoke
```

For full runs, configuration details, statistical methods and data formats, see **[Experimental report](EXPERIMENTS.md)**. The saved datasets include run-level results, configurations, paired intervals, diagnostics and figures. The [study guide](STUDY_GUIDE.md) contains learning and independent implementation exercises.

| Stage | Code and data |
|---|---|
| Reference reproduction and load sweeps (V2) | [`experiments.py`](experiments.py), [`results/`](results/) |
| Local preference reversal (V3) | [`followup.py`](followup.py), [`followup/`](followup/) |
| Matched stationary controls and ablation (V4) | [`controls.py`](controls.py), [`ablation_simulator.py`](ablation_simulator.py), [`controls/`](controls/) |
| Global-change ablation (V5) | [`global_ablation.py`](global_ablation.py), [`global_changes/`](global_changes/) |

## Scope and limitations

The experiments use synthetic Bernoulli arrivals and discretized truncated Weibull service durations. The study includes 4,620 executed V2–V5 runs, including 300 repeated baseline checks, and 17 unit tests. These are exploratory pointwise confidence intervals; the same seed set is reused across stages. Exact numerical replication and external cross-validation against the authors' implementation remain outstanding. The hybrid confidence bonuses are not theoretically calibrated, and the original stability guarantee does not automatically extend to them. AI assistance was used throughout; independent verification and understanding of the implementation are ongoing.

## Reference

Yang, Z., Srikant, R., and Ying, L. (2023). [Learning While Scheduling in Multi-Server Systems With Unknown Statistics: MaxWeight with Discounted UCB](https://proceedings.mlr.press/v206/yang23d.html). AISTATS, PMLR 206, 4275–4312. [Expanded paper](https://arxiv.org/abs/2209.01126v3) · [Authors' released proceedings code](https://github.com/Multi-wavelength/Learning-While-Scheduling-MaxWeight-With-Discounted-UCB).
