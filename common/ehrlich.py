"""
Ehrlich test functions in plain numpy.

Written from the description in Chen et al. 2024, "LLMs are Highly-Constrained Biophysical
Sequence Optimizers" (Sec. 3 and Appendix A.1), and aligned with the authors' reference
implementation (pytorch-holo, holo/test_functions/closed_form/_ehrlich.py) so that numbers
are directly comparable.

Notation (paper):  V = vocabulary of v states, L = sequence length, c = number of motifs,
                   k = motif length, q = quantization level (1 <= q <= k).
"""
import numpy as np


# ---------------------------------------------------------------- A.1.1 transition matrix
def banded_mask(v, bandwidth):
    """0/1 matrix with ones where |i - j| <= bandwidth, wrapping around the edges."""
    mask = np.zeros((v, v), dtype=bool)
    for i in range(v):
        for d in range(-bandwidth, bandwidth + 1):
            mask[i, (i + d) % v] = True
    return mask


def sample_transition_matrix(v, bandwidth, rng, softmax_temp=0.5):
    """Random ergodic transition matrix with banded infeasible transitions (App. A.1.1).

    Steps: randn -> row softmax (temperature tau) -> multiply by a row-shuffled banded mask
    with the diagonal forced on (self-transitions always feasible) -> renormalise rows.
    """
    Z = rng.standard_normal((v, v)) / softmax_temp
    Z = Z - Z.max(axis=1, keepdims=True)
    dense = np.exp(Z)
    dense /= dense.sum(axis=1, keepdims=True)

    mask = banded_mask(v, bandwidth)[rng.permutation(v)]   # shuffle the rows of the band
    mask |= np.eye(v, dtype=bool)                           # keep x -> x feasible

    A = np.where(mask, dense, 0.0)
    A /= A.sum(axis=1, keepdims=True)

    # Perron-Frobenius check (paper Eq. 11): A^m > 0 entrywise with m = (v - 1)^2 + 1
    m = (v - 1) ** 2 + 1
    if not np.all(np.linalg.matrix_power(A, m) > 0):
        raise RuntimeError("transition matrix is not ergodic")
    return A


def stationary_distribution(A):
    """Solve pi A = pi, sum(pi) = 1 by least squares."""
    v = A.shape[0]
    M = np.vstack([(np.eye(v) - A).T, np.ones((1, v))])
    b = np.zeros(v + 1)
    b[-1] = 1.0
    pi = np.linalg.lstsq(M, b, rcond=None)[0]
    return pi / pi.sum()


def sample_dmp(A, init_dist, length, n, rng):
    """Sample n sequences of the discrete Markov process (DMP) with transition matrix A."""
    v = A.shape[0]
    X = np.zeros((n, length), dtype=np.int64)
    X[:, 0] = rng.choice(v, size=n, p=init_dist)
    cum = np.cumsum(A, axis=1)
    for t in range(1, length):
        u = rng.random(n)
        X[:, t] = np.minimum((cum[X[:, t - 1]] < u[:, None]).sum(axis=1), v - 1)
    return X


# ---------------------------------------------------------------- the test function
class Ehrlich:
    """An Ehrlich function f : V^L -> [0, 1] U {-inf}   (paper Eq. 4 and 5).

    f(x) = prod_i h_q(x, m^(i), s^(i))  if x is feasible under the DMP, else -inf.
    h_q   = max over anchor positions l of  (#motif elements present at l + s_j) // (k/q) / q.
    """

    def __init__(self, num_states=32, seq_len=32, num_motifs=4, motif_length=4,
                 quantization=None, seed=0):
        v, L, c, k = num_states, seq_len, num_motifs, motif_length
        q = k if quantization is None else quantization
        if L < c * k:
            raise ValueError("need L >= c * k so that all motifs fit")
        self.v, self.L, self.c, self.k, self.q, self.seed = v, L, c, k, q, seed
        rng = np.random.default_rng(seed)

        bandwidth = int(0.4 * v)                         # same choice as the reference code
        self.A = sample_transition_matrix(v, bandwidth, rng)
        self.pi = stationary_distribution(self.A)

        # A.1.2: motifs = ONE feasible DMP sequence of length c*k, chunked into c pieces,
        # so placing the motifs end to end is itself feasible.
        all_motifs = sample_dmp(self.A, self.pi, c * k, 1, rng)[0]
        self.motifs = [all_motifs[i * k:(i + 1) * k] for i in range(c)]

        # Spacing offsets s^(i): s_1 = 0, s_{j+1} = s_j + 1 + floor(w_j * (L - c k) // c),
        # with w ~ Uniform on the (k-1)-simplex  (paper Eq. 12-13).
        slack = L - c * k
        self.spacings = []
        for _ in range(c):
            w = rng.random(k - 1)
            w /= w.sum()
            gaps = 1 + np.floor(w * (slack // c)).astype(int)
            self.spacings.append(np.concatenate([[0], np.cumsum(gaps)]))

    @classmethod
    def from_components(cls, A, motifs, spacing_offsets, quantization=None, seq_len=None):
        """Build an Ehrlich function from an explicit transition matrix, motifs and offsets
        (used to cross-check against the authors' implementation)."""
        self = cls.__new__(cls)
        self.A = np.asarray(A, dtype=float)
        self.pi = stationary_distribution(self.A)
        self.motifs = [np.asarray(m, dtype=np.int64) for m in motifs]
        self.spacings = [np.asarray(s, dtype=np.int64) for s in spacing_offsets]
        self.v = self.A.shape[0]
        self.c = len(self.motifs)
        self.k = len(self.motifs[0])
        self.q = self.k if quantization is None else quantization
        self.L = seq_len if seq_len is not None else sum(int(s[-1]) + 1 for s in self.spacings)
        self.seed = None
        return self

    # --- feasibility: every consecutive transition must have non-zero probability
    def is_feasible(self, X):
        X = np.atleast_2d(np.asarray(X))
        return np.all(self.A[X[:, :-1], X[:, 1:]] > 0, axis=1)

    # --- h_q for motif i (Eq. 5), vectorised over the rows of X
    def motif_quality(self, X, i):
        X = np.atleast_2d(np.asarray(X))
        m, s = self.motifs[i], self.spacings[i]
        n_anchor = self.L - s[-1]                              # anchors l with l + s_k <= L - 1
        idx = np.arange(n_anchor)[:, None] + s[None, :]        # (n_anchor, k) positions to read
        present = (X[:, idx] == m).sum(axis=-1)                # (n, n_anchor) motif elements found
        qf1 = int(np.ceil(self.k / self.q))                    # quantisation as in reference code
        qf2 = self.k / qf1                                     # (identical to Eq. 5 when q | k)
        return ((present // qf1) / qf2).max(axis=1)

    def __call__(self, X):
        X = np.atleast_2d(np.asarray(X))
        f = np.prod([self.motif_quality(X, i) for i in range(self.c)], axis=0)
        return np.where(self.is_feasible(X), f, -np.inf)

    # --- helper solutions
    def initial_solution(self, n=1, seed=None):
        """A.1.3: initial solution = a DMP sample of length L (always feasible)."""
        rng = np.random.default_rng(self.seed if seed is None else seed)
        return sample_dmp(self.A, self.pi, self.L, n, rng)

    def optimal_solution(self):
        """A.1.2: motifs placed end to end, gaps filled by repeating the previous element."""
        x = []
        for m, s in zip(self.motifs, self.spacings):
            cur = None
            for pos in range(int(s[-1]) + 1):
                hit = np.flatnonzero(s == pos)
                if hit.size:
                    cur = int(m[hit[0]])
                x.append(cur)
        x += [x[-1]] * (self.L - len(x))
        x = np.array(x, dtype=np.int64)
        assert self(x)[0] == 1.0, "constructed solution is not optimal"
        return x

    def __repr__(self):
        return (f"Ehrlich(v={self.v}, L={self.L}, c={self.c}, k={self.k}, q={self.q}, "
                f"motifs={[m.tolist() for m in self.motifs]}, "
                f"spacings={[s.tolist() for s in self.spacings]})")


def regret(fvals):
    """Paper: regret = 1 - f(y); infeasible sequences count as f = 0 (regret 1)."""
    f = np.asarray(fvals, dtype=float)
    return 1.0 - np.where(np.isfinite(f), f, 0.0)
