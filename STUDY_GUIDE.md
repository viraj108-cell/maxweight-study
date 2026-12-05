# Understand the prototype before outreach

This project was built with AI assistance. Read, rerun and modify the code yourself before describing the work as yours. Do not claim to have independently implemented, verified or discovered a result unless you actually did that work. A transparent description is “I have been working through your revised paper using an AI-assisted simulation prototype, and I am validating the implementation.”

## Five concepts

1. **Queue conservation**: Q(t+1)=Q(t)+arrivals−completions. Starting service does not remove a job from Q; completion does. A waiting queue is distinct from total jobs in system.
2. **Service rate**: 1/E[S], not E[1/S]. Estimating the average duration and then inverting it is the relevant quantity.
3. **Discounting**: a sample k slots old has relative weight gamma^k. At gamma=.999 the half-life is ln(.5)/ln(.999), about 693 slots. Gamma=.99 has a half-life about 69 slots; gamma=.9999 about 6931. Gamma=1 never forgets.
4. **Exploration**: fewer effective observations mean a larger bonus and a smaller optimistic service duration, giving uncertain pairs a chance to be sampled.
5. **Nonstationarity**: service durations change with dispatch time. Broad regime changes invalidate old data; transient local degradation may not. These experiments compare fixed gamma rather than implementing a change detector.

## Hands-on verification

- Run the tests, then the smoke experiment. Explain why the two-slot test has Q=1 at time 4 and Q=0 at time 5.
- Plot a distribution for p=.4 and p=.8 using `service_tables`; explain which has longer expected service duration.
- Trace one server's count and total before and after a completion, and calculate its score by hand.
- Rerun the full experiment using a different base seed (`--seed 20261301 --out heldout --workers 4`) and compare the summary, not just the best point.
- Try one modification you can explain: change which servers are affected or the duration of slowdown; compare results with the included pilot.

## Questions worth asking Dr. Yang

- Is our convention for discretizing the truncated Weibull consistent with your expanded paper implementation?
- Is the loss of useful samples under local, temporary changes a promising motivation for different memory lengths across servers or pairs?
- How would you distinguish latency improvements from changes in traffic slackness or load?
- Would a change-point detector with per-server discounting fit the research direction of your group?

The figures are preliminary. Do not describe the work as an exact Figure 4 reproduction, novel adaptive algorithm, or verified proof. The two other original baselines are not implemented here.

## Personal implementation exercises (December items 3 and 4)

The delivered reference solution is AI-assisted, not a claim that you wrote these features. To own them, start with the original V1 simulator in your own branch and implement the following independently before comparing your code to V2.

### Exercise 3: estimator error

1. Allocate a float array with shape `(ceil(h/100), n, m)`, initialized to NaN.
2. At the beginning of sampled slots, for each pair with positive usable count, compute `abs(total/count - true_mean)`; use the current regime, not the previous regime or sampled duration. Separately record counts and coverage.
3. Add a deterministic test: every service is two slots, so once observed, raw estimate must equal 2 and error must be zero. Unobserved pairs must be NaN.
4. Explain why a count of 1.14 is a discounted weight mass rather than 1.14 independent observations. Plot MAE and coverage for a single held-out seed.

### Exercise 4: drain

1. Replace the fixed loop with a condition that continues when the horizon is reached but arrivals exceed completions.
2. Gate arrival generation and queue-trace writes on `t<h`. During drain, freeze service distributions at the last regime; continue the same scheduling, discounting and completion logic. Preserve already sampled service durations.
3. Record each second-half arrival's latency once, using `completion_slot - arrival_slot + 1`. Do not use a histogram whose size is restricted to h, because a completion can occur much later.
4. Assert both full-run and cohort conservation at exit. A deterministic job arriving in the last slot with a two-slot service must complete one slot into drain, with latency 2 (in a one-class, one-server empty system). Test it.
5. Compare your version against the reference, then commit your own code and explain any differences. Do not claim independent implementation before actually doing this.

## MaxWeight proof preparation

Start with a simpler single-slot service model. For Q(t+1)=[Q(t)-D(t)]^+ + A(t), take L(Q)=sum Q_i^2/2. Expand the squares, upper-bound bounded quadratic terms by B, and show the expected drift is bounded by B + sum Q_i(lambda_i-E[D_i|Q]). With a feasible comparison policy providing lambda_i+epsilon, the MaxWeight objective makes this at most B-epsilon sum Q_i. Telescope over T slots to obtain a bound on time-average expected backlog. Explain what strict slackness does and why this simplified argument does NOT prove Yang's nonpreemptive unknown-statistics theorem. Read Srikant and Ying, *Communication Networks: An Optimization, Control, and Stochastic Networks Perspective*, and then Yang et al. Section 5 for the additional multi-slot and estimation arguments. Work through the proof without notes before outreach.

## V3: own the preference-swap test

Starting from V2, implement `local_swap` without looking at V3. Change just column 0 for the middle third; test that the other nine columns never change, and compute the capacity of both regimes. Derive the paired interval by hand from several per-seed differences, then reproduce it using the full 30 seeds. Explain why a server's raw estimation MAE can improve while global backlog worsens, why a fixed γ changes learning on all pairs, and why this experiment is not a fully matched causal factorial design. Be explicit about AI assistance.


## V4 hands-on checks

1. Recreate the matched stationary environment by using the constant BASE matrix with the V3 local-swap arrival probabilities. Explain why 95% of the swap capacity is only about 84.9% of BASE capacity.
2. Starting from V3, independently add a second observation count with its own gamma. Keep the mean count and service sum unchanged. Test the diagonal policies against V3 before running the off-diagonal hybrids. Explain why an undiscounted bonus does not mean no exploration.
3. Calculate a paired contrast and the factorial interaction from `controls/per_run.csv` for the 95% local swap. Explain why the interaction prevents assigning independent percentages of backlog to mean error and exploration.
4. Compare the mean-only hybrid's MAE and backlog with both-discounted UCB. Explain why a smaller unweighted MAE is not necessarily better for scheduling and why the hybrid has no established stability guarantee.
5. Explain what an identical-arrivals control does and does not isolate, and plan a held-out-seed confirmation.

## V5: global-change ablation

Run `python global_ablation.py --workers 4`. Explain why the mean-only policy can adapt to a global shift despite retaining an undiscounted confidence count, why bonus-only does not deliver comparable adaptation, and why full discounting still improves second-half backlog and p99. Inspect the late-run trace and contrast the transition cost with the final-sixth backlog. Recompute paired differences from the CSV. Design a future held-out-seed c1 sweep and explain why neither the hybrid nor any bonus schedule automatically inherits the original theorem.
