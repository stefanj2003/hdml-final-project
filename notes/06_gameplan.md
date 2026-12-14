# Notebook 6 game plan: learned sampling distribution, built around the gradient estimator

Status: plan only, nothing built. Written 2026-12-14.

## 0. Why the estimator is the centre of this notebook

Every result in notebooks 5 and 6 rests on one step: draw directions g, evaluate F at theta +/- sigma * g,
and form the Monte Carlo gradient

    grad_hat_j = (1 / 2N) * sum_i [F(theta + sigma*g_i) - F(theta - sigma*g_i)] * g_ij / sigma_j        (diagonal Sigma)

Notebook 5 verifies this once, at theta_1, with 3 repetitions and N <= 128. Notebook 6 treats the estimator as the object
of study: it is run many times, under controlled variation, and its quality is measured directly (against the exact
autograd gradient) and indirectly (by the progress one step buys). Only then is the learned sigma judged, because the
learned sigma is nothing but a change to this one step.

Quality measures, all computed on a fixed minibatch so the only randomness is g:

- cosine(grad_hat, grad_exact)              how well aligned; reference value sqrt(N/d) for isotropic Gaussian
- directional derivative grad_exact . grad_hat / |grad_hat|   how much of the true slope we capture
- variance of grad_hat across repetitions   Var = mean over reps of |grad_hat - mean(grad_hat)|^2
- one-step gain F(theta + Adam step) - F(theta)   what the step actually buys, at matched learning rate
- for the sigma update: sign consistency across reps of d F_Sigma / d log sigma_G per group G

## 1. The maths that goes into the notebook (and the report)

eps ~ N(0, Sigma),  F_Sigma(theta) = E[F(theta + eps)].

    grad_theta F_Sigma = E[ F(theta + eps) Sigma^{-1} eps ]                                      (general Sigma)

Sigma = sigma^2 I recovers handout Eq. 10 exactly. Diagonal Sigma = diag(sigma^2), eps = sigma * g, g ~ N(0, I):

    grad_theta F_Sigma = E[ F(theta + sigma*g) * g / sigma ]                                     (elementwise)
    d F_Sigma / d log sigma_j = E[ F(theta + sigma*g) * (g_j^2 - 1) ]                            (NES rule)

Antithetic pairs share g^2, so the sigma signal of pair i is (F_i^+ + F_i^-)/2 minus the batch mean. Fitness values are
replaced by centred ranks for the sigma update (scale free; one outlier cannot inflate sigma), log sigma is stepped by
Adam (same learning rate works at every granularity), and sigma is clamped to [1e-4, 1e-1].

Granularities, implemented as one class with a group-index vector:

| name        | groups | expected behaviour                                                                  |
|-------------|--------|-------------------------------------------------------------------------------------|
| isotropic   | fixed  | notebook 5, control                                                                 |
| global      | 1      | self-tuned sigma; should remove the need for notebook 5's sigma sweep               |
| per-matrix  | 48     | one sigma per LoRA tensor (6 layers x 4 module types x {A, B}); signal of a group's sigma-gradient sums over ~8K coordinates, noise grows as sqrt; expected winner |
| per-coord   | 393K   | 393K variances from 64 function values per step; expected noise-dominated; shown as a negative result, which is the high-dimensional point |

Design choice to state: Adam moments on theta are reset each LLOME round (as in notebook 5); sigma carries over between
rounds because it encodes landscape geometry, not progress on one round's pairs.

## 2. Numerics first: the noise floor of F differences (10 min GPU)

sigma ~ 1e-3 on LoRA weights produces F^+ - F^- differences of order 1e-4 to 1e-3 in a per-token log-likelihood. Two
things can swamp that:

1. TF32 matmuls (enabled in notebook 4's config for speed) carry ~10 mantissa bits, relative error ~1e-3.
2. Non-deterministic reductions on the GPU.

Checks, all cheap:

- Evaluate F at the same theta and batch 20 times; report max |F - F|. Must be well below sigma * typical |g . grad|.
- Cosine check at N = 32 with TF32 on vs off. If off is better, ES evaluations run with TF32 off (the generation step
  can keep it on).
- Cosine versus sigma at fixed N = 32, sigma in {1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2}: too small -> numerics, too large ->
  smoothing bias. This replaces notebook 5's indirect sigma sweep with a direct measurement.

## 3. The estimator study at theta_1 (about 45 min GPU)

Fixed: theta_1 and S_1 from results/nb4/pythia-70m_T10, a fixed evaluation batch of 64 pairs (same as F's minibatch),
exact gradient from autograd on that batch computed once.

Varied:

- N in {4, 8, 16, 32, 64, 128, 256} (pairs; 2N evaluations)
- estimator variant: isotropic antithetic (notebook 5 default), + orthogonal directions, + rank shaping,
  forward-difference baseline; diagonal sigma from per-matrix and global after warm-up (see section 4)
- R = 10 repetitions per cell, seeds recorded as seed(rep, N, variant) so every number is reproducible

Every (variant, N, rep) result is appended to results/nb6/estimator_study.csv immediately; the loop skips rows already
present, so an interruption costs nothing.

Cost: sum over N of 2N = 1016 evaluations per (variant, rep); 6 variants x 10 reps ~ 61K evaluations. At the notebook 5
rate (~65-85 ms per evaluation of a 64-sequence batch) that is 65-85 min, so cap N = 256 at R = 5 and drop N = 4,
bringing it to ~45 min. Optional speed-up: evaluate a chunk of perturbed models at once with torch.func.functional_call
+ vmap over the LoRA parameter dict; only if it works out of the box with PEFT, otherwise the plain loop.

Figures:

- cosine vs N, one line per variant, error bars over reps, dashed sqrt(N/d) reference (log-log)
- directional derivative vs N
- one-step gain vs number of evaluations (equal compute: N = 32 x 1 step is the unit; also N = 64, 128 with the same
  Adam lr), i.e. is a better estimate worth more than more steps?

## 4. Granularity comparison from theta_1 (about 30 min GPU)

Four runs from the same theta_1, same minibatch stream (seeded), same number of evaluations: isotropic at notebook 5's
swept (sigma, lr); global; per-matrix; per-coord. 100 ES steps each, N = 32 (notebook 5's setting) so the comparison is
about the distribution, not the budget.

Logged per step: F_sigma, F_eval on the fixed batch every 10 steps, |grad_hat|, the full log sigma vector (per-matrix:
48 numbers per step; per-coord: summary statistics per matrix group).

Figures:

- F_eval vs forward passes, four lines
- heatmap of log sigma (48 x steps) for per-matrix, rows ordered layer x module x {A, B}: which adapters want larger
  perturbations (prediction: B matrices, which are near zero after one SFT round, want larger sigma than A)
- histogram of final per-coordinate log sigma grouped by matrix type, next to the per-matrix values: does the
  per-coordinate rule find the same structure, or a random walk around 0?
- cosine with the exact gradient every 10 steps for isotropic vs per-matrix: does the learned sigma raise the cosine?
  (This re-runs the estimator at the current theta, R = 5, N = 32; 10 x 5 x 64 evaluations per run, a few minutes.)

Pick the granularity for section 5 by F_eval at 100 steps. If per-matrix and global tie, take per-matrix (it is the
proposed variant).

## 5. Budget versus steps at equal compute (optional, 40 min GPU; skip if behind schedule)

Same total of 12,800 evaluations as one notebook 5 round: N = 16 x 400 steps, N = 32 x 200, N = 64 x 100, N = 128 x 50.
Best granularity from section 4. Answers the direct question "should the crucial step be run with more samples or more
often?" and sets ES_STEPS and n_pairs for the loop. If skipped, keep N = 32 x 200 so the loop matches notebook 5.

## 6. Full LLOME loop (2.5 to 3 h GPU)

Rounds 2..10 from notebook 4's round 1, identical to notebook 5 except for the Train step: AdaptiveGaussianES with the
chosen granularity and settings, sigma carried across rounds, Adam on theta reset per round. Per round save
roundK.npz, lora_roundK/, es_curve_roundK.csv, sigma_roundK.npy under results/nb6/pythia-70m_T10_<granularity>/.
Resume from the last saved round. Oracle budget identical to notebooks 4 and 5 (2000 per round, 30K total).

Also saved per round: the cosine check (R = 5, N = 32) of isotropic vs learned sigma at that round's theta, so the
"learned sigma gives a better estimator" claim is tested along the whole trajectory, not only at theta_1.

## 7. Comparison and conclusions

Regret vs oracle evaluations: GA, SFT (notebook 4), isotropic ES (notebook 5), learned-sigma ES (notebook 6).
Per-round F curves overlaid. Table of the estimator study (cosine at N = 32 per variant, with standard errors).
Conclusions should answer, with numbers: (1) how good is the estimator in 393K dimensions and does the sqrt(N/d) law
hold, (2) which variance-reduction tricks matter, (3) does a learned sigma improve the estimator and the regret, (4) at
what granularity, and why the per-coordinate version fails if it does.

## 8. Order, time and dependencies

| step                         | GPU time | depends on                                        |
|------------------------------|----------|---------------------------------------------------|
| module + unit tests (laptop) | 0        | nothing                                           |
| 2 numerics                   | 10 min   | theta_1 (have it)                                 |
| 3 estimator study            | 45 min   | 2 (sigma range, TF32 decision)                    |
| 4 granularity comparison     | 30 min   | notebook 5's swept (sigma, lr) for the control    |
| 5 budget vs steps (optional) | 40 min   | 4                                                 |
| 6 loop                       | 2.5-3 h  | 4 (and 5 if run)                                  |
| 7 comparison                 | 2 min    | notebook 5 finished                               |

Total about 4 to 4.5 hours of pod time without section 5. Notebook 6 only needs notebook 4's saved round 1, so sections
2-4 can start while notebook 5 is still running (the 70M model is small; both fit on the L40S with some slowdown).
Every section writes its results as it goes and skips what is already done.

## 9. Fixed decisions (so the notebook is not re-litigated while building)

- N = 32 pairs, antithetic, Adam on theta, as in notebook 5, unless section 5 says otherwise.
- sigma learning rate 0.02 in log space, Adam, centred-rank fitness, clamp [1e-4, 1e-1]; no sweep, stated as a choice.
- theta-gradient uses Sigma^{-1} eps (the direct generalisation of Eq. 10). The NES "natural gradient" direction
  Sigma grad_theta F_Sigma = E[F eps] differs only by a per-coordinate rescaling that Adam largely undoes; noted in the
  text, not run.
- Guided ES / low-rank Sigma from gradient history: discussion only.
- The code lives in common/es_adaptive.py as a subclass of GaussianSmoothingES; common/es.py is not modified while
  notebook 5 runs.
