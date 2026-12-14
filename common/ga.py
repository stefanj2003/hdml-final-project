"""
Genetic algorithm baseline of Chen et al. 2024, App. A.3.3 (Algorithms 5, 6, 7), in numpy.

Hyperparameters used in the paper: n = 1000 particles, survival quantile alpha = 0.1,
mutation probability p_m = 0.005 (also 0.01), recombination probability p_r = 0.0882.
"""
import numpy as np


def mutate(X, p_m, v, rng):
    """Alg. 6: each position is replaced by a uniform random state with probability p_m."""
    mask = rng.random(X.shape) < p_m
    sub = rng.integers(0, v, size=X.shape)
    return np.where(mask, sub, X)


def recombine(X_top, p_r, n, rng):
    """Alg. 7: n children; each position comes from parent 1 with prob p_r, else parent 2."""
    if n <= 0:
        return X_top[:0]
    p1 = X_top[rng.integers(0, len(X_top), n)]
    p2 = X_top[rng.integers(0, len(X_top), n)]
    mask = rng.random(p1.shape) < p_r
    return np.where(mask, p1, p2)


def genetic_algorithm(f, x0, num_rounds, n=1000, alpha=0.1, p_m=0.005, p_r=0.0882,
                      seed=0, infeasible_value=0.0, verbose=False):
    """Alg. 5. Returns the best sequence found plus the full history of evaluated sequences
    (the oracle-labelled data that seeds LLOME).

    f must be callable on an (n, L) array and return scores with -inf for infeasible rows.
    For selection, infeasible scores are replaced by `infeasible_value` (the paper uses 0).
    """
    rng = np.random.default_rng(seed)
    v, L = f.v, f.L
    x0 = np.asarray(x0).reshape(L)
    best_x, best_f = x0.copy(), float(f(x0)[0])

    pop = mutate(np.repeat(x0[None], n, axis=0), p_m, v, rng)       # line 2
    hist = {"round": [], "evals": [], "best_f": [], "round_max_f": [], "round_mean_f": [],
            "frac_feasible": [], "frac_unique": [], "frac_feasible_unique": [], "n_survivors": []}
    all_X, all_f = [], []
    for t in range(1, num_rounds + 1):
        vals = f(pop)                                                  # line 4 (n oracle calls)
        feas = np.isfinite(vals)
        sel = np.where(feas, vals, infeasible_value)
        all_X.append(pop.copy()); all_f.append(vals.copy())
        if sel.max() > best_f:                                         # lines 5-8
            best_f = float(sel.max()); best_x = pop[sel.argmax()].copy()
        tau = np.quantile(sel, 1 - alpha)                              # line 9
        top = pop[sel >= tau]                                          # line 10 (ties all survive)
        children = recombine(top, p_r, n - len(top), rng)              # lines 11-12
        pop = mutate(np.concatenate([top, children]), p_m, v, rng)     # line 13
        hist["round"].append(t); hist["evals"].append(t * n); hist["best_f"].append(best_f)
        hist["round_max_f"].append(float(sel.max())); hist["round_mean_f"].append(float(sel.mean()))
        _, ui = np.unique(pop if t == 1 else all_X[-1], axis=0, return_index=True)   # unique rows of this round
        hist["frac_feasible"].append(float(feas.mean())); hist["n_survivors"].append(int(len(top)))
        hist["frac_unique"].append(len(ui) / n); hist["frac_feasible_unique"].append(float(feas[ui].mean()))
        if verbose and (t % 5 == 0 or t == 1):
            print(f"round {t:3d} | evals {t * n:6d} | best f {best_f:.4f} | feasible {feas.mean():.2f} | survivors {len(top)}")
    hist = {k: np.array(val) for k, val in hist.items()}
    return {"best_x": best_x, "best_f": best_f, "history": hist,
            "X": np.concatenate(all_X), "f": np.concatenate(all_f)}
