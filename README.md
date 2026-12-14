# High-Dimensional ML final project — Problem 2 (LLOME + blackbox optimisation)

Re-testing Chen et al. 2024, *LLMs are Highly-Constrained Biophysical Sequence Optimizers* (LLOME),
with the LLM training step replaced by Gaussian-smoothing blackbox optimisation.

## Notebooks (exploration phase)

| Notebook | What it does |
|---|---|
| `01_ehrlich_functions.ipynb` | Ehrlich test functions from scratch in numpy, all sanity checks from App. A.1, exact cross-check against the authors' `pytorch-holo` implementation |
| `02_genetic_algorithm.ipynb` | The paper's genetic-algorithm baseline (Alg. 5–7), regret curves on $f_1$, comparison with the authors' optimiser, a look at the LLOME seed data |
| `03_llome_pipeline_without_llm.ipynb` | Every non-LLM part of LLOME (reward, PropEn pairing, text format, iterative refinement, filter, temperature rule, metrics) run end to end with a stand-in policy |
| `04_llome_sft_baseline_small_pythia.ipynb` | The paper's method with a small model: LLOME-SFT with Pythia-70M + LoRA, 10 outer rounds, paper-scale batched inner loop; the baseline our blackbox variant is compared against. Results and LoRA weights per round under `results/nb4/<run>/`; reruns resume from there |
| `05_llome_es_gaussian_smoothing.ipynb` | **The project's main experiment**: the Train step of rounds 2–10 replaced by gradient ascent on the Gaussian smoothing of the training objective over the LoRA weights (handout Eq. 9–10, Monte Carlo estimator with antithetic pairs, optional orthogonal directions), warm-started from notebook 4's round 1. Checks the estimator against the exact gradient, compares ES with backprop at equal compute, sweeps sigma and the step size, then runs the full loop and compares with LLOME-SFT and the GA at equal oracle budget |
| `06_llome_es_learned_distribution.ipynb` | **The proposed improvement**: the sampling distribution $\mathcal{N}(0, \Sigma)$ is learned with $\theta$ (diagonal $\Sigma$, NES rule on $\log\sigma$) at three granularities (one $\sigma$, one per LoRA tensor, one per coordinate). Built around the Monte Carlo gradient itself: noise-floor and TF32 check, cosine vs $\sigma$, the estimator repeated over many seeds and $N$ for four variants, granularities compared at equal compute with $\sigma$ heatmaps, then the full loop and a four-way comparison (GA, SFT, isotropic ES, learned ES). Plan in `notes/06_gameplan.md`; results under `results/nb6/<run>/`, resumable |
| `07_llome_ablations.ipynb` | **Ablations**, one per objection: compute accounting of the three Train steps; the literal "oracle in the loop" reading run for one round's budget; four arms from $\theta_1$ at equal compute (no Train step, ES on the SFT objective, ES on the reward-weighted objective, ES with shuffled $F$ values as a zero-signal control); ES from a zero LoRA with no SFT warm start; the final policies of notebooks 4–6 under new inner-loop seeds; optionally the loop with the estimator settings notebook 6 recommends. Plan in `notes/07_gameplan.md`; results under `results/nb7/` |
| `08_llome_es_guided.ipynb` | **The tuned baseline and the learned-direction variant.** A proper $(\sigma, \text{lr})$ grid below notebook 5's boundary winner, an SGD column and three drift controls (best-of-trajectory, accept-or-undo, trust region at the SFT per-round displacement), all scored by held-out $F$, greedy parse rate and displacement; **Guided ES** (`common/es_guided.py`): $\mathcal N(0, \sigma^2 S)$ with $S = \alpha I + (1-\alpha)\frac{d}{k}UU^\top$ and $U$ spanned by the last $k$ gradient estimates, measured many times against the exact gradient (exact-guide ceiling, random-guide control, $\alpha$ / $k$ / $N$ / $\sigma$ scans, share of $\nabla F$ inside the learned subspace) and at equal compute from $\theta_1$; then three loops: ES tuned, SFT with a second seed, ES guided. Plan in `notes/08_gameplan.md`; results under `results/nb8/` |

Each notebook writes the code it explains into `common/` (`ehrlich.py`, `ga.py`, `llome_utils.py`, `hf_policy.py`, `es.py`, `es_adaptive.py`, `es_guided.py`) so later notebooks import the same code.

## Setup

```
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/jupyter lab          # or pick the "Python (hdml final project)" kernel in VS Code
```

Run the notebooks in order the first time (they generate the `common/` modules).

### GPU box (RunPod, from notebook 4 on)

Notebook 4 and later run on a rented GPU. The project is cloned at `/workspace/hdml` on the pod, with a venv at
`/workspace/venv` and the Hugging Face cache at `/workspace/hf`, all on the persistent volume. Code goes
laptop → GitHub → pod with `git push` / `git pull`; results come back the same way. After a pod restart, run
`bash /workspace/hdml/pod_setup.sh` once (it restores the deploy key permissions and the Jupyter kernel).

## Sources

* Paper (local PDF is arXiv v3; the published ICML 2025 version is v5, retitled *Generalists vs. Specialists*): https://arxiv.org/abs/2410.22296
* Authors' code: https://github.com/prescient-design/llome and https://github.com/prescient-design/holo-bench (`pip install pytorch-holo`)
