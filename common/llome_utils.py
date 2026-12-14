"""
The non-LLM parts of LLOME (Chen et al. 2024, Alg. 1-4 and Sec. 4): reward, PropEn-style
dataset formatting, text formatting, iterative refinement, filtering, temperature adjustment,
and the evaluation metrics.  The LLM itself is abstracted behind a tiny `Proposer` interface.
"""
import numpy as np


# ------------------------------------------------------------------ scores and rewards
def score_or_zero(fvals):
    """The paper sets f(x) = 0 for infeasible x whenever -inf would be inconvenient."""
    f = np.asarray(fvals, dtype=float)
    return np.where(np.isfinite(f), f, 0.0)


def reward(f_x, f_y):
    """Paper Eq. 9:  r(x, y) = f(y) - f(x) if f(y) > f(x) else 0   (infeasible counts as 0)."""
    fx, fy = score_or_zero(f_x), score_or_zero(f_y)
    return np.where(fy > fx, fy - fx, 0.0)


def fractional_hamming(X, Y):
    """Pairwise fractional Hamming distance, X: (n, L), Y: (m, L) -> (n, m)."""
    return (X[:, None, :] != Y[None, :, :]).mean(axis=-1)


# ------------------------------------------------------------------ Alg. 2: dataset formatting
def propen_dataset(X, fvals, k_n=30, delta_x=0.25, kind="pairs", chunk=200):
    """PropEn-style matching (Alg. 2, Eq. 30-31).

    pairs:   (i, j) with x_j among the k_n nearest neighbours of x_i, d(x_i, x_j) <= delta_x and f(x_j) > f(x_i)
    triples: (i, j, k) with both x_j, x_k among the neighbours, d <= delta_x, f(x_j) > f(x_i) >= f(x_k)
    X must be de-duplicated. Returns an integer array of index tuples.
    """
    X = np.asarray(X); fz = score_or_zero(fvals); n = len(X)
    out = []
    for start in range(0, n, chunk):
        q = slice(start, min(start + chunk, n))
        D = fractional_hamming(X[q], X)
        D[np.arange(q.stop - q.start), np.arange(q.start, q.stop)] = np.inf      # exclude self
        nn = np.argpartition(D, min(k_n, n - 1), axis=1)[:, :k_n]                 # k_n nearest
        for r, i in enumerate(range(q.start, q.stop)):
            cand = nn[r][D[r, nn[r]] <= delta_x]
            better = cand[fz[cand] > fz[i]]
            if kind == "pairs":
                out += [(i, j) for j in better]
            else:
                worse = cand[fz[cand] <= fz[i]]
                out += [(i, j, k) for j in better for k in worse]
    return np.array(out, dtype=np.int64).reshape(-1, 2 if kind == "pairs" else 3)


# ------------------------------------------------------------------ text format used for the LLM
def format_input(x):
    """App. A.3.1: inputs look like '<inc> [3, 1, ..., 5]'; the control code asks for a higher score."""
    return "<inc> [" + ", ".join(str(int(t)) for t in x) + "]"


def format_output(y):
    return "[" + ", ".join(str(int(t)) for t in y) + "]"


def parse_output(text, L, v):
    """Parse a generated list; return None if it is not a valid sequence (wrong length / range)."""
    try:
        body = text.strip()
        body = body[body.index("[") + 1: body.index("]")]
        vals = [int(t) for t in body.split(",")]
    except (ValueError, IndexError):
        return None
    if len(vals) != L or min(vals) < 0 or max(vals) >= v:
        return None
    return np.array(vals, dtype=np.int64)


# ------------------------------------------------------------------ the policy interface
class Proposer:
    """What LLOME needs from the policy pi_theta(y | x). An LLM implements exactly these two calls."""

    def sample(self, x, temperature, n):
        """Return n edited copies of x, shape (n, L)."""
        raise NotImplementedError

    def log_likelihood(self, x, Y):
        """Return log pi_theta(y | x) for each row y of Y, shape (n,)."""
        raise NotImplementedError

    def greedy(self, x):
        """Greedy decoding: the single most likely edit of x."""
        raise NotImplementedError


class MutationProposer(Proposer):
    """A deliberately dumb stand-in for the LLM, used only to exercise the pipeline.

    Edits each position with probability base_edit_rate * temperature; a substituted state is
    drawn from the DMP transition row of its left neighbour, so edits are often (not always)
    feasible. 'Likelihood' decays with the number of edits, so likelihood-ranking prefers
    small edits, which mimics a model trained on PropEn pairs with d <= 0.25.
    """

    def __init__(self, A, base_edit_rate=0.05, seed=0):
        self.A = np.asarray(A, dtype=float); self.v = self.A.shape[0]
        self.cum = np.cumsum(self.A, axis=1)
        self.base_edit_rate = base_edit_rate
        self.rng = np.random.default_rng(seed)

    def _substitute(self, left_states):
        u = self.rng.random(len(left_states))
        return np.minimum((self.cum[left_states] < u[:, None]).sum(axis=1), self.v - 1)

    def sample(self, x, temperature, n):
        x = np.asarray(x); L = len(x)
        Y = np.repeat(x[None], n, axis=0)
        mask = self.rng.random(Y.shape) < min(1.0, self.base_edit_rate * temperature)
        rows, cols = np.nonzero(mask)
        left = np.where(cols > 0, x[np.maximum(cols - 1, 0)], self.rng.integers(0, self.v, len(cols)))
        Y[rows, cols] = self._substitute(left)
        return Y

    def log_likelihood(self, x, Y):
        n_edits = (np.atleast_2d(Y) != np.asarray(x)).sum(axis=1)
        return -n_edits * np.log(self.v)

    def greedy(self, x):
        return self.sample(x, temperature=0.5, n=1)[0]


# ------------------------------------------------------------------ Alg. 3: iterative refinement
def iterative_refinement(proposer, X_seed, f_seed, n_s=200, n_i=10, n_o=10,
                         temperatures=(0.6, 0.8, 1.0, 1.2, 1.4, 1.6)):
    """Inner loop of LLOME. No oracle calls: candidates are ranked by the policy's own likelihood.

    Returns (candidates, likelihoods, parents): unique proposed sequences, the max likelihood with
    which each was proposed, and the seed index each descends from.
    """
    fz = score_or_zero(f_seed)
    order = np.argsort(-fz, kind="stable")[:n_s]                         # top n_s seeds by score
    store = {}

    def add(Y, x_in, seed_idx):
        ll = proposer.log_likelihood(x_in, Y)
        for y, l in zip(Y, ll):
            key = y.tobytes()
            if key not in store or store[key][0] < l:
                store[key] = (l, seed_idx)

    for seed_idx in order:
        x = X_seed[seed_idx]
        xi = x.copy()
        for _ in range(n_i):                                               # greedy chain
            xi_next = proposer.greedy(xi); add(xi_next[None], xi, seed_idx); xi = xi_next
        for t in temperatures:                                             # one chain per temperature
            xi = x.copy()
            for _ in range(n_i):
                Y = proposer.sample(xi, t, n_o); add(Y, xi, seed_idx)
                xi = Y[np.argmax(proposer.log_likelihood(xi, Y))]          # most likely sample continues
    L = X_seed.shape[1]
    cands = np.frombuffer(b"".join(store.keys()), dtype=np.int64).reshape(-1, L)
    liks = np.exp(np.array([val[0] for val in store.values()]))
    parents = np.array([val[1] for val in store.values()])
    return cands, liks, parents


def adjust_temperatures(base=(0.6, 0.8, 1.0, 1.2, 1.4, 1.6), avg_hamming=None):
    """App. A.3.2 anti-collapse rule: raise all temperatures when last round's edits were tiny.
    (< 0.075 -> +0.6, < 0.1 -> +0.4, < 0.125 -> +0.2; the paper's text has a typo in the last bracket.)"""
    base = np.array(base)
    if avg_hamming is None: return base
    if avg_hamming < 0.075: return base + 0.6
    if avg_hamming < 0.1: return base + 0.4
    if avg_hamming < 0.125: return base + 0.2
    return base


# ------------------------------------------------------------------ Alg. 4: filter
def filter_candidates(cands, liks, is_feasible, k, p_min=0.0, p_max_infeas=0.2, rng=None):
    """Keep likelihood > p_min, cap the infeasible share at p_max_infeas, subsample to k.
    `is_feasible` is the cheap constraint check (no score needed), applied BEFORE oracle labelling."""
    rng = np.random.default_rng() if rng is None else rng
    keep = liks > p_min
    cands, liks, feas = cands[keep], liks[keep], np.asarray(is_feasible)[keep]
    idx_f, idx_i = np.flatnonzero(feas), np.flatnonzero(~feas)
    n_max_infeas = int(len(idx_f) * p_max_infeas / (1 - p_max_infeas))
    idx_i = rng.choice(idx_i, min(len(idx_i), n_max_infeas), replace=False)
    idx = np.concatenate([idx_f, idx_i])
    idx = rng.choice(idx, min(k, len(idx)), replace=False)
    return cands[idx], liks[idx]


# ------------------------------------------------------------------ metrics (Fig. 2, 3)
def summarize(X, fvals, name=""):
    X = np.asarray(X); f = np.asarray(fvals, dtype=float)
    uniq, idx = np.unique(X, axis=0, return_index=True)
    fu = f[idx]
    return {"set": name, "n": len(X), "% unique": 100 * len(uniq) / len(X),
            "% feasible (of unique)": 100 * np.isfinite(fu).mean(),
            "min regret": float(1 - score_or_zero(f).max()), "mean regret": float((1 - score_or_zero(fu)).mean())}
