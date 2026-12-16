# High-Dimensional ML final project — Problem 2 (LLOME + blackbox optimisation)

Re-testing Chen et al. 2024, *LLMs are Highly-Constrained Biophysical Sequence Optimizers* (LLOME),
with the LLM training step replaced by Gaussian-smoothing blackbox optimisation over the LoRA weights
of a small Pythia model, plus two variants that learn the sampling distribution.

## Notebooks

| Notebook | What it does |
|---|---|
| `01_ehrlich_functions.ipynb` | Ehrlich test functions in numpy, sanity checks, cross-check against the authors' `pytorch-holo` |
| `02_genetic_algorithm.ipynb` | The paper's genetic-algorithm baseline (Alg. 5–7) and the LLOME seed data |
| `03_llome_pipeline_without_llm.ipynb` | Every non-LLM part of LLOME (PropEn pairing, iterative refinement, filter, metrics) with a stand-in policy |
| `04_llome_sft_baseline_small_pythia.ipynb` | LLOME-SFT with Pythia-70M + LoRA, 10 rounds at the paper's inner-loop scale; the baseline |
| `05_llome_es_gaussian_smoothing.ipynb` | The Train step replaced by gradient ascent on the Gaussian smoothing of the training objective (Monte Carlo gradient, isotropic) |
| `06_llome_es_learned_distribution.ipynb` | Learned diagonal covariance (NES rule) at three granularities, estimator study, full loop |
| `07_llome_ablations.ipynb` | Compute accounting, oracle-in-the-loop reading, shuffled-signal control, no warm start, seed variance |
| `08_llome_es_guided.ipynb` | Tuned isotropic baseline with drift controls, Guided ES (learned directions), estimator study, three loops |

Each notebook writes the code it explains into `common/` (`ehrlich.py`, `ga.py`, `llome_utils.py`, `hf_policy.py`,
`es.py`, `es_adaptive.py`, `es_guided.py`) so later notebooks import the same code. Every notebook caches its
results under `results/nb<N>/` (tables, figures, per-round labels and LoRA weights) and reloads them on a rerun,
so all eight can be re-executed top to bottom from the cache without a GPU-hour of training.

## Setup

```
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/jupyter lab
```

Notebooks 1–3 run on a laptop. Notebooks 4–8 were run on a rented GPU (RunPod, one L40S) with the project cloned
at `/workspace/hdml`, a venv at `/workspace/venv`, the Hugging Face cache at `/workspace/hf` and a Jupyter kernel
named `hdml`; `pod_setup.sh` restores that kernel after a pod restart. To re-execute a notebook headlessly and
keep its outputs:

```
papermill 08_llome_es_guided.ipynb 08_llome_es_guided.ipynb -k hdml --log-output
```

## Sources

* Paper (local PDF is arXiv v3; the published ICML 2025 version is v5, retitled *Generalists vs. Specialists*): https://arxiv.org/abs/2410.22296
* Authors' code: https://github.com/prescient-design/llome and https://github.com/prescient-design/holo-bench (`pip install pytorch-holo`)
