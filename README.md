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

Each notebook writes the code it explains into `common/` (`ehrlich.py`, `ga.py`, `llome_utils.py`, `hf_policy.py`) so later notebooks import the same code.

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
