# Scheduling when servers change speed

Biraj Ghimire, Texas State University

A scheduler has to learn how fast each server is while it's sending them jobs. If the speeds change, old measurements become wrong, so one idea is to slowly forget them. [Yang, Srikant and Ying](https://arxiv.org/abs/2209.01126v3) (AISTATS 2023) do this with MaxWeight and discounted UCB. I simulated it to see when forgetting helps and when it hurts.

## What I found

Forgetting helps a lot when every server changes and hurts when only one does, or none.

The algorithm uses old data in two places: to estimate speed, and to decide how much to explore. I turned forgetting on for each one separately. The numbers are the average jobs in the system over 30 runs, so lower is better:

| What forgets | Nothing changes | One server changes | All change suddenly | All change slowly |
|---|---:|---:|---:|---:|
| Neither | 51.55 | 31.68 | 59,548.28 | 5,185.01 |
| Speed estimate only | 50.42 | 32.13 | 29.01 | 19.34 |
| Exploration only | 60.68 | 37.05 | 54,223.33 | 3,941.71 |
| Both | 90.77 | 48.27 | 14.63 | 13.39 |

Forgetting only in the speed estimate gets most of the benefit and costs almost nothing when little changes. Doing both is still best when everything changes.

The columns use different loads, so compare down a column and not across.

![Total jobs over time when every server changes](global_changes/global_ablation.png)

## Run it

Python 3.11 to 3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python experiments.py --runs 2 --horizon 4000 --extension-horizon 2000 --out smoke
```

That last line is a quick test. The full setup, all the results and the statistics are in [EXPERIMENTS.md](EXPERIMENTS.md).

## Limits

These are early results on synthetic jobs. I haven't matched the paper's exact numbers or compared against the authors' code. The versions where only one part forgets are my own, and the paper's stability proof doesn't cover them.
