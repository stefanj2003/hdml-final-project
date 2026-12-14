# Notebook 7 game plan: ablations that close the obvious objections

Status: plan only, nothing built. Written 2026-12-14. Deadline 2026-12-15 midnight, so this notebook is lean:
about 1.5 h of GPU in total, every section independent and skippable, results cached per section.

## 0. Purpose

Notebooks 4-6 make the main claims. A grader will raise five objections; notebook 7 answers each with the cheapest
experiment that settles it. Each section ends with one number or one plot that goes straight into the report.

| # | objection | answer | GPU |
|---|-----------|--------|-----|
| 1 | "The ES only works because SFT did the hard part first." | ES from a zero LoRA, no warm start: does it ever learn the format? | 25 min |
| 2 | "You replaced SFT, not the RL step the handout talks about." | the reward-weighted objective (the paper's RL signal) under ES, vs the SFT-weighted one | 25 min |
| 3 | "The handout says inner loop; you optimised an offline objective." | the literal reading, oracle in the loop as F, run for exactly one round's budget, plus the budget arithmetic | 10 min |
| 4 | "One seed." | variance of one LLOME round over 3 inner-loop seeds at saved thetas (nb4, nb5, nb6 final rounds) | 20 min |
| 5 | "What did it cost?" | compute and wall-clock accounting of the three Train steps, from the saved histories | 0 min |
| 6 | "Did the ES gradient do anything, or was it a random walk?" | the shuffled-F control: same Adam steps with the F values permuted across directions, so the update has the same magnitude and zero signal; compare drift, parse rate and one round's proposals with the real ES | 20 min |

| 7 | "Your estimator settings were wrong, not the method." | the loop with the settings the notebook 6 study found: sigma = 3e-4, centred-rank shaping, isotropic. 9 rounds, 2 h; the one expensive section, run last and only if the GPU is free | 2 h |

Section 7 was added after notebook 6's results: cosine vs sigma is monotone (0.0067 at 1e-4 vs 0.0039 at 1e-3) and
rank shaping adds 30-40%, so the loop in notebooks 5 and 6 ran with an estimator that is roughly half as aligned as it
could be. The learned sigma did nothing (its signal is a 1.6% chi-square fluctuation per LoRA tensor); drop any
further sigma-learning experiments. A flag `RUN_BEST_ESTIMATOR_LOOP` controls section 7, default off.

Section 6 was added after notebook 5's results: its per-round objective barely moved while the parse rate fell from
93% to 88%, consistent with Adam turning a 1%-cosine gradient into a random walk of order 1e-3 per coordinate (the
scale of the B matrices). If the control reproduces notebook 5's drift and regret, the isotropic ES signal was nil at
this budget and the learned sigma's gain in notebook 6 is the whole story. Implementation: subclass with
`estimate_gradient` permuting `diff` before the outer product; 200 steps from theta_1, then one inner loop.

Sections 1-3 need only notebook 4's round 1. Section 4 needs notebooks 5 and 6 finished. Section 5 needs their
history files. Pythia-160M is out: a new SFT round 1 plus a loop is 2x the compute of notebook 5 and there is no time;
it is listed as future work. Bonus lookup datasets: only if everything else including the write-up is done.

## 1. ES without the SFT warm start

Setup: fresh LoRA (B = 0, so the policy is base Pythia-70M), round 1 Train step = the notebook 6 ES (chosen
granularity) on the seed pairs for the same number of evaluations as one notebook 5 round (12,800), then one inner
loop. Round 2 the same. Log per round: parse rate, feasible fraction, F on held-out pairs.

Prediction: F rises but the parse rate stays near zero, because the base model never emits the bracketed sequence
format and the per-token log-likelihood of the pairs is a weak signal 393K dimensions away from a formatted policy.
Compare with notebook 4's round 1 (74% parse after one SFT epoch). If parse rate does climb, that is a stronger result
for ES and gets reported as such.

Output: a two-line table (ES from scratch vs SFT round 1: parse rate, feasible, best f) and the F curve.

## 2. Reward-weighted objective: the paper's RL signal under ES

The paper's post-SFT step maximises a reward-weighted objective; notebook 5's OBJECTIVE="reward" weights each pair by
r(x, y) = f(y) - f(x), normalised to mean 1. Same code, one switch.

Setup: from theta_1 on the round-2 pairs, equal compute (12,800 evaluations), the notebook 6 estimator with the
chosen granularity, for OBJECTIVE in {sft, reward}. Then one inner loop from each resulting theta with the same
seed, 2000 oracle calls each: regret of the proposals, parse rate, feasible fraction, score histogram.

Also record: the correlation between the two objectives on the held-out batch during both runs (does maximising one
move the other?), and the weight distribution (how heavy-tailed r is: a few large-improvement pairs dominate).

If notebook 6 finished early and there are 2.5 h of GPU to spare, a flag runs the full 9-round loop with the reward
objective and adds a fifth curve to the comparison. Default: off.

Output: one table (two objectives x {F_sft, F_reward, parse, feasible, regret after one round}) and one plot.

## 3. The literal reading: oracle in the loop as the blackbox

F_oracle(theta) = mean oracle score of the policy's greedy proposals on a fixed set of m parents. Every evaluation of
F_oracle costs m oracle calls, so an ES step with N antithetic pairs costs 2 N m calls. One LLOME round's budget is
2000 calls:

| N | m | calls per step | steps per round |
|---|---|----------------|-----------------|
| 32 | 32 | 2048 | 1 |
| 8 | 16 | 256 | 8 |
| 4 | 8 | 64 | 31 |

Demonstration: N = 8, m = 16, 8 steps = 2048 calls, the budget of exactly one round, from theta_1 with the notebook 6
estimator. Report F_oracle before and after, the cosine of the estimate with a finite-difference "truth" is not
available here, so instead report the fraction of steps where F_oracle rose. Then one inner loop from the resulting
theta (another 2000 calls) and compare its proposals with notebook 5's round 2, which used the same 2000 calls plus
zero for training.

Prediction: F_oracle barely moves in 8 steps (the isotropic estimator aligns with the true gradient at ~1%), so the
2000 calls spent on training buy less than spending them on proposals. This is the argument for the offline objective
and it belongs in the report as a paragraph with this table.

## 4. Variance of one round over inner-loop seeds

Load the final theta of notebooks 4, 5 and 6 (round 10 LoRA weights) and the labelled set S_9 each saw. Run the
inner loop and filter three times with different seeds (the oracle is deterministic; the randomness is sampling and
the filter's tie-breaking), 2000 calls each. Report mean and spread of: best f among proposals, fraction with f at or
above 0.047 (the score level notebook 4 reached by round 10), parse rate, feasible fraction.

This does not replace a multi-seed training run, and the report says so, but it bounds how much of a one-round regret
difference between methods is noise.

Output: a table with one row per method, mean +- spread.

## 5. Compute accounting

From the three history files and es_curve records: per round, the number of sequences pushed through the model in the
Train step (SFT: pairs x 3 forward-equivalents; ES: steps x 2N x batch; learned ES: same plus the sigma update, which
is free), wall-clock minutes of Train step and inner loop, oracle calls (identical). One table and one bar chart.
Also the per-round estimator cosines from notebook 6 (isotropic vs learned), already saved in its history.

## 6. Notebook structure

Same skeleton as notebooks 5 and 6: intro with the five objections, config, load theta_1 and S_1 from notebook 4,
one section per objection with its own cache under results/nb7/, a final markdown Conclusions cell. No new module:
everything imports common/es.py, common/es_adaptive.py and common/hf_policy.py. A `RUN` dict of booleans at the top
lets any section be skipped.

## 7. Order and time

| section | GPU | needs |
|---------|-----|-------|
| 5 accounting | 0 | nb5, nb6 history files |
| 3 oracle-in-the-loop | 10 min | nb4 round 1 |
| 1 from scratch | 25 min | nb4 round 1 |
| 2 reward objective | 25 min | nb4 round 1, nb6's chosen granularity |
| 4 seed variance | 20 min | nb4, nb5, nb6 round-10 weights |
| 2b full reward loop (flag) | 2.5 h | only if time |

Run after notebook 6 (sharing the L40S would slow both). Sections 1-3 can start before notebook 6 finishes if the
pod is otherwise idle, at the cost of some slowdown. Write-up starts in parallel with the run: sections 5 and 3 are
already text once the numbers exist.
