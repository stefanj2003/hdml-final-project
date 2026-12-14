"""
Gaussian smoothing with a LEARNED diagonal covariance (notebook 6).

eps ~ N(0, Sigma),  F_Sigma(theta) = E F(theta + eps),  grad_theta F_Sigma = E[ F(theta + eps) Sigma^{-1} eps ].
Sigma = diag(sigma^2), eps = sigma * g with g ~ N(0, I):
    grad_theta F_Sigma      = E[ F(theta + sigma*g) * g / sigma ]            (elementwise; Eq. 10 when sigma is a scalar)
    d F_Sigma / d log sigma_j = E[ F(theta + sigma*g) * (g_j^2 - 1) ]          (natural-evolution-strategies rule)
sigma is shared within groups of coordinates ("global": 1 group, "matrix": one per LoRA tensor, "coord": one per
coordinate); the gradient w.r.t. a group's log sigma is the sum of the per-coordinate ones. Both theta and log sigma
are stepped by Adam; the sigma update uses centred-rank fitness and log sigma is clamped.
"""
import re
import numpy as np
import torch
from torch.nn.utils import vector_to_parameters

from common.es import GaussianSmoothingES, centered_ranks, trainable_params


def short_name(name):
    """'base_model.model.gpt_neox.layers.3.mlp.dense_h_to_4h.lora_A.default.weight' -> 'L3.mlp.in.A'"""
    layer = re.search(r"layers\.(\d+)", name)
    mod = ("attn.qkv" if "query_key_value" in name else "attn.out" if "attention.dense" in name else
           "mlp.in" if "dense_h_to_4h" in name else "mlp.out" if "dense_4h_to_h" in name else "other")
    ab = "A" if "lora_A" in name else "B" if "lora_B" in name else "?"
    return f"L{layer.group(1) if layer else '?'}.{mod}.{ab}"


class AdaptiveGaussianES(GaussianSmoothingES):
    """Antithetic ES with a learned diagonal sigma at one of three granularities.

    granularity: "global" | "matrix" | "coord"
    sigma0     : initial sigma (all coordinates)
    lr_sigma   : Adam step on log sigma; learn_sigma=False freezes sigma (then this is exactly the isotropic
                 estimator when all sigma are equal)
    sigma_min/max: clamp
    """

    def __init__(self, model, granularity="matrix", sigma0=3e-3, n_pairs=32, lr=1e-3, lr_sigma=0.02,
                 sigma_min=1e-4, sigma_max=1e-1, shaping=None, learn_sigma=True, seed=0):
        super().__init__(model, sigma=sigma0, n_pairs=n_pairs, lr=lr, antithetic=True, orthogonal=False,
                         shaping=shaping, seed=seed)
        self.granularity, self.lr_sigma, self.learn_sigma = granularity, lr_sigma, learn_sigma
        self.log_min, self.log_max = float(np.log(sigma_min)), float(np.log(sigma_max))
        # coordinate -> LoRA tensor index (always kept, for reporting), and coordinate -> sigma group
        names = [n for n, p in model.named_parameters() if p.requires_grad]
        self.matrix_names = [short_name(n) for n in names]
        self.matrix_groups = torch.cat([torch.full((p.numel(),), i, dtype=torch.long) for i, p in enumerate(self.params)]).to(self.device)
        if granularity == "global":
            self.groups = torch.zeros(self.d, dtype=torch.long, device=self.device); self.group_names = ["all"]
        elif granularity == "matrix":
            self.groups = self.matrix_groups; self.group_names = self.matrix_names
        elif granularity == "coord":
            self.groups = torch.arange(self.d, device=self.device); self.group_names = None
        else:
            raise ValueError(granularity)
        self.n_groups = int(self.groups.max()) + 1
        self.log_sigma = torch.nn.Parameter(torch.full((self.n_groups,), float(np.log(sigma0)), device=self.device))
        self.opt_sigma = torch.optim.Adam([self.log_sigma], lr=lr_sigma)
        self._sigma_grad = None

    # ---------------------------------------------------------------- sigma bookkeeping
    @property
    def sigma_vec(self):
        """Per-coordinate sigma, shape (d,)."""
        return self.log_sigma.detach().exp()[self.groups]

    def sigma_by_matrix(self):
        """Mean log sigma per LoRA tensor (shape 48 for Pythia-70M), at any granularity. For plotting."""
        ls = self.log_sigma.detach()[self.groups]
        n_mat = int(self.matrix_groups.max()) + 1
        s = torch.zeros(n_mat, device=self.device).index_add_(0, self.matrix_groups, ls)
        c = torch.zeros(n_mat, device=self.device).index_add_(0, self.matrix_groups, torch.ones_like(ls))
        return (s / c).cpu().numpy()

    def set_log_sigma(self, log_sigma):
        with torch.no_grad():
            self.log_sigma.copy_(torch.as_tensor(log_sigma, device=self.device, dtype=torch.float32).reshape(-1))
        self.opt_sigma.state.clear()

    # ---------------------------------------------------------------- estimator
    @torch.no_grad()
    def estimate_gradient(self, F, batch, G=None):
        """Returns (grad_hat for theta, stats); also stores the gradient w.r.t. log sigma. Leaves the model at theta."""
        theta, s = self.theta.data, self.sigma_vec
        G = torch.randn(self.n, self.d, generator=self.gen, device=self.device) if G is None else G
        Fp = torch.empty(self.n, device=self.device); Fm = torch.empty(self.n, device=self.device)
        for i in range(self.n):
            vector_to_parameters(theta + s * G[i], self.params); Fp[i] = F(batch)
            vector_to_parameters(theta - s * G[i], self.params); Fm[i] = F(batch)
        vector_to_parameters(theta, self.params)
        # theta: (1/2N) sum_i (F+ - F-) g_i / sigma      (Sigma^{-1} eps with eps = sigma*g)
        vals = torch.cat([Fp, Fm])
        if self.shaping == "ranks": vals = centered_ranks(vals)
        diff = (vals[:self.n] - vals[self.n:]) / 2
        grad = (diff[:, None] * G).sum(dim=0) / (self.n * s)
        # log sigma: (1/N) sum_i u_i (g_ij^2 - 1), u = centred ranks of the pair averages (F+ + F-)/2, summed per group
        u = centered_ranks((Fp + Fm) / 2)
        per_coord = (u[:, None] * (G * G - 1)).sum(dim=0) / self.n
        self._sigma_grad = torch.zeros(self.n_groups, device=self.device).index_add_(0, self.groups, per_coord)
        stats = dict(F_sigma=float(vals.mean() if self.shaping is None else torch.cat([Fp, Fm]).mean()),
                     grad_norm=float(grad.norm()), n_eval=2 * self.n,
                     sigma_mean=float(s.mean()), sigma_min=float(s.min()), sigma_max=float(s.max()))
        return grad, stats

    def step(self, F, batch):
        grad, stats = self.estimate_gradient(F, batch)
        self.theta.grad = -grad                                   # ascent on F
        self.opt.step(); self.theta.grad = None; self.t += 1
        with torch.no_grad(): vector_to_parameters(self.theta.data, self.params)
        if self.learn_sigma:
            self.log_sigma.grad = -self._sigma_grad               # ascent on F_Sigma w.r.t. log sigma
            self.opt_sigma.step(); self.log_sigma.grad = None
            with torch.no_grad(): self.log_sigma.clamp_(self.log_min, self.log_max)
        return stats

    def set_theta(self, theta, reset_sigma=False):
        """Reset Adam on theta and move the model to theta. sigma is kept unless reset_sigma (it is landscape
        geometry, not progress on one round's pairs)."""
        super().set_theta(theta)
        if reset_sigma:
            self.set_log_sigma(torch.full((self.n_groups,), float(np.log(self.sigma)), device=self.device))


def cosine_check(model, F, batch, g_true, sigma, n_pairs=32, reps=3, seed=0, log_sigma=None, groups_like=None):
    """Repeat the estimator `reps` times at the model's current theta and return the cosines with g_true.
    sigma: scalar (isotropic) or, with log_sigma + groups_like (an AdaptiveGaussianES), its learned sigma."""
    out = []
    for r in range(reps):
        if groups_like is None:
            es = AdaptiveGaussianES(model, granularity="global", sigma0=sigma, n_pairs=n_pairs, learn_sigma=False, seed=seed + r)
        else:
            es = AdaptiveGaussianES(model, granularity=groups_like.granularity, sigma0=sigma, n_pairs=n_pairs, learn_sigma=False, seed=seed + r)
            es.set_log_sigma(log_sigma)
        g_hat, _ = es.estimate_gradient(F, batch)
        out.append(float(torch.dot(g_hat, g_true) / (g_hat.norm() * g_true.norm())))
    return np.array(out)
