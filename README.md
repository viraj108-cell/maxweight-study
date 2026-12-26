# Discounted UCB in MaxWeight scheduling

Biraj Ghimire, Texas State University

A scheduler must learn the speed of each server while it sends jobs to the servers. When a speed changes, the old measurements become wrong. [Yang, Srikant and Ying](https://arxiv.org/abs/2209.01126v3) (AISTATS 2023) use MaxWeight with discounted UCB, which slowly forgets old measurements. I simulated this method to find when it helps.

If all the servers change, the discount decreases the number of jobs in the system by a large factor. If one server or no server changes, the discount increases the number of jobs.

## Two uses of old data

The algorithm uses old data to estimate speed and to set the quantity of exploration. I applied the discount to each use separately. The table shows the average number of jobs in the system for 30 runs. A lower number is better.

| What forgets | Nothing changes | One server changes | All change suddenly | All change slowly |
|---|---:|---:|---:|---:|
| Neither | 51.55 | 31.68 | 59,548.28 | 5,185.01 |
| Speed estimate only | 50.42 | 32.13 | 29.01 | 19.34 |
| Exploration only | 60.68 | 37.05 | 54,223.33 | 3,941.71 |
| Both | 90.77 | 48.27 | 14.63 | 13.39 |

Compare the numbers in one column only, because each column has a different load.

A discount on only the speed estimate gives most of the benefit when all the servers change. When one server or no server changes, it has almost no cost. A discount on both is best when all the servers change.

![Total jobs over time when every server changes](global_changes/global_ablation.png)

## Run the code

Use Python 3.11 to 3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python experiments.py --runs 2 --horizon 4000 --extension-horizon 2000 --out smoke
```

The last command is a short test. For the full setup, the results and the statistics, see [EXPERIMENTS.md](EXPERIMENTS.md).

## Limits

These are early results on synthetic jobs. I did not reproduce the exact numbers in the paper or compare my code with the code of the authors. The versions with one discount are my own, and the stability proof in the paper does not include them.
