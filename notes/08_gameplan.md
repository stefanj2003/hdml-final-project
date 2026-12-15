# Notebook 8 game plan: learning *directions*, not scales (Guided ES and a weight-scale Sigma)

Status: built 2026-12-14 as `08_llome_es_guided.ipynb` + `common/es_guided.py` (toy-tested; full dry run with a mocked LLM passed). Run on the pod 2026-12-15 (sections 1-3 in JupyterLab, loops under papermill); results in `results/nb8/`, Conclusions written in the notebook. Outcome: negative for the learned directions (cosine +5-15%, regret unchanged at 0.9375); the exact-gradient ceiling shows the step size, not only the direction, limits ES at this d. Written while notebook 7 section 6 (sigma = 3e-4 + rank shaping loop) ran.

## 0. What notebook 6 taught us, and what this notebook does about it

Notebook 6 learned a diagonal Sigma and got nothing: the sigma-signal of a group G of |G| coordinates is a chi-square
fluctuation of relative size sqrt(2/|G|) (1.6 % per LoRA tensor), orders of magnitude under the spread of F across
directions. The 64 function values per step cannot say *how much* to perturb each coordinate. But they can say *which
directions* pay: every gradient estimate ĝ_t, poor as it is (cosine 0.003-0.007 with the exact gradient), is a direction
with a positive expected projection on grad F. Stacking k of them spans a subspace that contains more of grad F than k
random directions do, and the sampling distribution can be tilted into that subspace. That is Guided ES
(Maheswaranathan, Metz, Tucker, Choi, Sohl-Dickstein, ICML 2019): N(0, I) replaced by a learned, low-rank-plus-isotropic
covariance built from the optimiser's own history. No backprop is needed anywhere.

A second, cheaper, non-learned Sigma is run as a control: sigma per LoRA tensor proportional to that tensor's RMS weight,
frozen. Notebook 6's learned sigma never found the 10x A/B scale gap; this control says what a Sigma that knows it would
have done.

Everything is measured the notebook 6 way: the estimator is run many times on a fixed minibatch against the exact
autograd gradient before any loop is run.

## 1. The maths that goes into the notebook (and the report)

Handout Eq. 9-10 with a general covariance: eps ~ N(0, sigma^2 S), F_S(theta) = E[F(theta + eps)],

    grad_theta F_S = (1 / sigma^2) E[ F(theta + eps) S^{-1} eps ]                                 (unbiased)
    S grad_theta F_S = (1 / sigma^2) E[ F(theta + eps) eps ]                                      (preconditioned)

S = I gives Eq. 10. Guided ES uses the second form: it estimates S grad F_S, an ascent direction for any positive
definite S, and it never needs S^{-1}. With

    S = alpha I + (1 - alpha) (d / k) U U^T,      U in R^{d x k} orthonormal columns,   0 < alpha <= 1

a sample is eps = sigma * ( sqrt(alpha) g + sqrt((1 - alpha) d / k) U z ),  g ~ N(0, I_d), z ~ N(0, I_k).
E|eps|^2 = sigma^2 d for every alpha, so sigma keeps notebook 5's meaning (per-coordinate scale, total norm sigma sqrt d)
and alpha only moves variance from the d isotropic directions into the k guide directions. alpha = 1 is notebook 5
bitwise. The antithetic estimator is

    ĝ = (1 / 2 N sigma^2) sum_i [F(theta + eps_i) - F(theta - eps_i)] eps_i ,

which is what `GaussianSmoothingES.estimate_gradient` already computes if `directions()` returns G_i = eps_i / sigma.
So the whole method is one override of `directions()` plus bookkeeping of U.

Where U comes from (the "learned" part):

| guide          | U spans                                                            | backprop | role                     |
|----------------|--------------------------------------------------------------------|----------|--------------------------|
| past_grads     | the last k estimates ĝ_{t-1} ... ĝ_{t-k}, orthonormalised by QR     | no       | the proposed variant     |
| adam_m         | past_grads plus Adam's first moment m_t as an extra column          | no       | variant, m_t is free     |
| exact          | the exact gradient of F on the current minibatch, k = 1            | yes      | upper bound, study only  |
| random         | k fixed random directions                                          | no       | control: alpha < 1 with no information must equal isotropic |

Why past_grads can work when a diagonal sigma could not: each ĝ_t has E[cos(ĝ_t, grad F)] ≈ c sqrt(N/d) ≈ 0.004 with
c ≈ 0.5 (notebook 6). The projection of grad F on the span of k such directions has squared cosine ≈ k * 0.004^2 at
worst (independent noise) and more if the signal parts align, against k/d = 4e-5 for k random directions at k = 16.
So the guided half of the variance sits where grad F is 10-100x more concentrated than in a random subspace. The
expected cosine of ĝ with grad F under S is what section 3 measures.

Weight-scale Sigma (control): S = diag(s_j^2) with s_j = rms(tensor containing j) / mean_tensors rms, so mean_j s_j = 1
and sigma keeps its meaning. Implemented with `AdaptiveGaussianES(learn_sigma=False)` + `set_log_sigma`, no new code.

## 2. Code: `common/es_guided.py`

`class GuidedES(GaussianSmoothingES)`: `__init__(model, sigma, alpha=0.5, k=16, guide="past_grads", n_pairs=32, lr=3e-4,
shaping=None, seed=0)`; buffer of the last k ĝ (d x k, float32, 25 MB at k = 16); `U` recomputed by `torch.linalg.qr` of
the buffer after each step (d x k QR, negligible); `directions()` as in section 1; `step()` = base step, then push ĝ into
the buffer; `set_guide(vectors)` for the exact / random guides; `set_theta(theta, reset_guide=False)`; `subspace_fraction(g)`
= |U^T g| / |g|, the share of a vector that lies in the span of U (used for grad F exact: how much of the true gradient the
learned subspace captured, baseline sqrt(k/d) = 0.0064 for random U). Until the buffer holds k vectors, missing columns
are isotropic (alpha effectively larger), so the first k steps are a warm-up, not a special case.

Toy test on the laptop with a dummy module (no LLM, allowed): alpha = 1 is bitwise notebook 5; alpha -> 0 with the exact
guide gives cosine -> 1; random guide at alpha = 0.5 gives the isotropic cosine; past_grads on a quadratic raises the
cosine over steps.

Sigma, shaping and lr: **notebook 7 section 6 (sigma 3e-4 + ranks) lost to notebook 5 in the loop (regret 0.938 vs
0.906, parse 70 % vs 88 %) despite the higher cosine, so ES_REF := sigma 1e-3, lr 3e-4, no shaping, notebook 5's
setting.** Written into one config dict, every section reads it. Consequence for this notebook: cosine on a fixed
minibatch is not enough to pick a setting; every candidate must also show a one-step gain (section 3) and a better
equal-compute curve (section 4) before it enters the loop. Rank shaping is not used (it fixes the estimate's magnitude,
and a constant-magnitude estimate fed to Adam is a constant-speed random walk when the signal is 1 % of the estimate).

## 3a. First: tune the isotropic baseline properly (sigma, lr, optimiser, drift control; about 75 min GPU)

Notebook 5 tuned (sigma, lr) on a 2 x 3 grid of 50-step runs and the winner (1e-3, 3e-4) is the smallest value on both
axes, so the optimum is outside the grid. Notebook 6 showed cosine keeps rising down to sigma = 1e-4; lr below 3e-4 was
never run; notebook 7 section 6 changed sigma and shaping together. And every bad loop failed the same way: the policy
drifted (parse rate and candidate feasibility fell) while the objective barely moved. Nothing so far controls drift.

All runs: 100 steps x 64 evaluations from theta_1, the same seeded minibatch stream, no shaping, one CSV row per run
(resumable). Scored by four numbers: F_eval on the fixed held-out batch at step 100, the best F_eval along the path,
the parse rate of 200 greedy edits of round-1 parents (the metric every bad loop lost first), and the displacement
|theta_100 - theta_1| (drift, in the units of nb4's per-round SFT displacement |theta_r - theta_{r-1}|, computed from the
saved nb4 LoRA folders and printed first as the reference).

- (sigma, lr) grid for Adam: sigma in {1e-4, 3e-4, 1e-3} x lr in {3e-5, 1e-4, 3e-4}, 9 runs, ~36 min. If the best cell is
  on the boundary, one more row or column in that direction.
- SGD column at the best sigma: the random-walk diagnosis blames Adam's per-coordinate normalisation (every coordinate
  moves ~lr per step whatever its signal-to-noise). Plain SGD steps lr * ĝ instead; |ĝ| ~ 50-100 at sigma 1e-3 against an
  Adam step norm of lr * sqrt(d) ~ 0.19, so the matched SGD range is lr in {3e-4, 1e-3, 3e-3}. 3 runs, ~12 min.
- drift controls at the best (sigma, lr, optimiser), each a `control` option of one driver `run_es_controlled` (new, in
  `common/es_guided.py`; `common/es.py` untouched):
    * "best": evaluate the held-out batch every 10 steps, return the best theta of the run, not the last. Free.
    * "accept": after each step evaluate the held-out batch; if F fell, undo the step (theta and Adam state restored).
      One extra evaluation per step, 1.5 % overhead; the (1+1)-ES safeguard against noise-dominated steps.
    * "trust": clamp |theta - theta_start| to a radius = the median nb4 SFT per-round displacement (projection onto the
      ball after each step).
  3 runs, ~12 min.
- seed spread: a second seed on the final best configuration and on notebook 5's (1e-3, 3e-4, Adam, none), ~8 min.

The winner is ES_REF (sigma, lr, optimiser, control) for sections 3-5 and runs in the loop as "ES tuned" (section 5a).
Expectation stated up front: this makes the baseline defensible and may stop the drift; it will not close the gap to
SFT (0.035 vs 0.006 per round of objective gain).

## 3. Estimator study at theta_1, many repetitions (about 40 min GPU)

Fixed: theta_1, S_1, the fixed 64-pair batch and its exact gradient, as in notebook 6. R = 10 repetitions per cell,
seeds recorded, every row appended to results/nb8/estimator_study.csv on completion, resumable.

- alpha scan with the exact guide (k = 1), N = 32, alpha in {1, 0.9, 0.7, 0.5, 0.3, 0.1}: the ceiling of what a
  subspace can give, and the shape of the alpha trade-off (too small an alpha kills exploration of the other d - k
  directions; the paper's default is 0.5).
- the same scan with the random guide (k = 16): must sit on the isotropic line at every alpha. If it does not, the
  normalisation is wrong and nothing downstream is valid.
- past_grads and adam_m, k in {4, 16, 64}, alpha = 0.5: warm up with 30 ES steps on the minibatch stream (the buffer
  must contain real history), then R repetitions of the estimator at the resulting theta against the exact gradient at
  that theta. Compare with isotropic at the same theta. Also record subspace_fraction(grad F exact) for each U.
- weight-scale Sigma, N = 32: cosine against isotropic.
- N scan {8, 16, 32, 64, 128} for isotropic vs the best guided setting.
- sigma scan {1e-4, 3e-4, 1e-3, 3e-3} for the best guided setting: concentrating sigma sqrt d of perturbation into k
  directions is a bigger move along those directions than isotropic noise ever makes, so the smoothing bias may bite at
  a smaller sigma than before. This is the one check that can change ES_REF for the guided loop.

Measures per cell, as in notebook 6: cosine, directional derivative along ĝ, one-step Adam gain on the held-out
objective, subspace_fraction. Figures: cosine vs alpha (exact, random, past_grads), cosine vs N (iso vs guided), cosine vs
sigma (guided), subspace_fraction vs k with the sqrt(k/d) line.

## 4. Equal compute from theta_1 (about 30 min GPU)

100 steps x 64 evaluations from theta_1, same seeded minibatch stream, F_eval on the fixed batch every 10 steps, cosine
check (R = 3, N = 32) and subspace_fraction every 20 steps. All arms use ES_REF's sigma, lr, optimiser and
drift control from section 3a, so the comparison is about the sampling distribution only. Arms: isotropic (ES_REF),
weight-scale Sigma, guided past_grads (k, alpha from section 3), guided adam_m, guided random (control), and guided
exact as a dashed reference line (uses backprop once per step; a diagnostic, never a candidate). Each arm also reports
the parse rate of 200 greedy edits and the displacement, as in section 3a. Figures: F_eval vs forward passes; cosine vs step
per arm; subspace_fraction vs step for past_grads (does the subspace get better as history accumulates?).

Pick the loop arm by F_eval at 100 steps. Rule: past_grads is the proposed variant and runs in the loop unless adam_m
beats it by more than the spread between repetitions; weight-scale runs in the loop only if it beats isotropic.

## 5. The loops (three, each behind its own flag; 2-3 h GPU each, resumable per round)

All three: rounds 2..10 from notebook 4's round 1, identical to notebooks 5-7 except the Train step, oracle budget
2000 per round / 30K total, per round roundK.npz, lora_roundK/, es_curve, parse rate and candidate feasibility.

- **5a. ES tuned** (`RUN["loop_tuned"]`): isotropic ES with the section 3a winner (sigma, lr, optimiser, drift control).
  The fair isotropic baseline; replaces notebook 5's curve in the final comparison if it is better, and the write-up
  reports both.
- **5b. ES guided** (`RUN["loop_guided"]`): GuidedES with the section 4 arm, ES_REF's sigma / lr / control, the guide
  buffer **kept across rounds** (the objective of round r+1 shares most of its pairs with round r, so the subspace is
  still informative; stated as a design choice, like sigma in notebook 6). Per round also: the cosine check isotropic
  vs guided at that round's theta and subspace_fraction of the exact gradient.
- **5c. SFT, second seed** (`RUN["loop_sft_seed2"]`, ~50 min): notebook 4's loop again with a different SFT and
  inner-loop seed, from the same S_0 and round-1 pairs. Nothing new to learn; it puts a second point under the headline
  curve, the comparison every reader will question first.

Steps per round for 5a and 5b: 200 (notebook 5's budget) by default; **400 if section 3a or 4 shows the gain is still
growing at step 100** (notebook 6: more steps beat more samples), which makes each loop about 3 h. One setting for both
loops, so they stay comparable.

Order on the pod: 5a, 5c, 5b (5a is the baseline everything is read against; 5c is short; 5b is the proposed
variant). Guided runs even if section 4 is null: the handout asks for the variant, and a null loop with a measured
estimator study is a complete answer.

## 6. Comparison and conclusions

Regret vs oracle calls: GA, SFT (nb4, both seeds as a band), ES isotropic (nb5), ES learned sigma (nb6), ES best
estimator (nb7 s6), ES tuned (nb8 5a), ES guided (nb8 5b). Side-by-side table of round-10 distribution metrics
(parse rate, feasible candidates, mass at f >= 0.047), the metrics notebook 7 showed to be seed-stable, plus the
per-round drift |theta_r - theta_{r-1}| for SFT, nb5 and the two nb8 loops. Tables of section 3a (the tuning grid with
drift) and of the estimator study (cosine at N = 32 for isotropic / weight-scale / guided exact / guided past_grads,
with standard errors).

Conclusions answer, with numbers: (1) was notebook 5's ES under-tuned, and does a drift control stop the parse-rate
decay; (2) does a direction-learning Sigma raise the estimator's cosine where a scale-learning Sigma could not, and by
how much against the exact-guide ceiling; (3) how much of grad F the learned subspace captures vs sqrt(k/d); (4) does
either buy anything per step at equal compute; (5) do the loops move, and where the SFT seed band puts them;
(6) what the trade-off alpha / k / sigma looks like, so the report can say which part of the design matters.

## 7. Schedule (deadline Tuesday 2026-12-15 midnight; the user has the pod and the time for all of it)

- build: `common/es_guided.py` (GuidedES, weight-scale sigma helper, `run_es_controlled`), toy tests, notebook:
  about 2 h of my time.
- GPU, in notebook order: 3a about 75 min, 3 about 40 min, 4 about 30 min, then 5a / 5c / 5b about 2-3 h + 1 h + 2-3 h.
  Everything is cached per row / per round, so the notebook can be run in parts and restarted.
- the write-up is drafted in parallel from notebooks 1-7 and gets the notebook 8 paragraphs when its numbers land.

Fixed decisions, so the notebook needs no choices at run time: alpha = 0.5 and k = 16 as defaults (scans in section 3
only change them if the gain is outside the repetition spread); the preconditioned estimator (eps form) throughout;
ES_REF = the section 3a winner (notebook 5's setting until then), selection rules written into the notebook; steps per
round 200 unless the 100-step curves are still rising (then 400, both loops); `common/es.py` and
`common/es_adaptive.py` untouched.

## 8. Considered and not done (for the write-up)

- Lower-dimensional theta (LoRA rank 1, a random subspace, a subset of tensors): in a random m-dimensional subspace
  the alignment is sqrt(N/m) but only sqrt(m/d) of the gradient is there, and the product is sqrt(N/d) again. A
  subspace helps only if it is informative, which is Guided ES. The LoRA rank cannot change without redoing round 1.
- A different objective (the paper's MargE loss, a surrogate reward): notebook 7 showed the reward weights are flat
  on Ehrlich at this stage and the objective choice changed nothing; a sampled-reward objective would also break the
  deterministic numerics the estimator relies on.
- A bigger model, more Ehrlich instances, the molecular bonus: hours each, none changes the mechanism.
