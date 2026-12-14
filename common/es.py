"""
Blackbox optimisation of the LoRA weights: the Train step of LLOME done by gradient ascent on the Gaussian
smoothing F_sigma(theta) = E_g F(theta + sigma g), with the gradient (1/sigma) E[F(theta + sigma g) g]
estimated by Monte Carlo (handout Eq. 9-10). theta is the flat vector of all trainable (LoRA) parameters.
"""
import time
import numpy as np
import pandas as pd
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from common.hf_policy import encode_pairs, collate


def trainable_params(model):
    return [p for p in model.parameters() if p.requires_grad]


def _loglik(model, ids, lab, att):
    """Per-example sum of log pi(token) over completion tokens and the number of such tokens."""
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
    tgt = lab[:, 1:]
    lp = logits.gather(-1, tgt.clamp(min=0)[..., None])[..., 0] - torch.logsumexp(logits, dim=-1)
    mask = tgt != -100
    return (lp * mask).sum(dim=1), mask.sum(dim=1)


# ------------------------------------------------------------------ the blackbox objective
class OfflineObjective:
    """F(theta) = sum_i w_i * (1/T_i) log pi_theta(y_i | x_i) / sum_i w_i on a minibatch of labelled pairs.

    weights=None gives the SFT objective (all pairs equal); weights = rewards gives the RL-flavoured one.
    Weights are normalised to mean 1 so both have the same scale (a per-token log-likelihood, <= 0)."""

    def __init__(self, model, tok, device, X_in, X_out, weights=None, batch_size=64, seed=0):
        self.model, self.device, self.batch_size = model, device, batch_size
        self.examples = encode_pairs(tok, X_in, X_out)
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        w = np.ones(len(self.examples)) if weights is None else np.asarray(weights, dtype=np.float64)
        self.w = torch.tensor(w / w.mean(), dtype=torch.float32)
        self.rng = np.random.default_rng(seed)
        self.n_forward = 0                       # number of sequences pushed through the model (compute accounting)

    def sample_batch(self, idx=None):
        if idx is None:
            idx = self.rng.choice(len(self.examples), min(self.batch_size, len(self.examples)), replace=False)
        ids, lab, att = collate([self.examples[i] for i in idx], self.pad_id)
        return ids.to(self.device), lab.to(self.device), att.to(self.device), self.w[idx].to(self.device)

    def _value(self, batch):
        ids, lab, att, w = batch
        ll, n = _loglik(self.model, ids, lab, att)
        self.n_forward += len(ids)
        return (w * ll / n).sum() / w.sum()

    @torch.no_grad()
    def __call__(self, batch):
        self.model.eval()
        return self._value(batch).item()

    def value_and_grad(self, batch):
        """Exact gradient by autograd (for the sanity check and the backprop baseline only)."""
        params = trainable_params(self.model)
        self.model.eval()
        for p in params: p.grad = None
        with torch.enable_grad():
            val = self._value(batch)
            val.backward()
        grad = parameters_to_vector([p.grad for p in params]).detach().clone()
        for p in params: p.grad = None
        return val.item(), grad


# ------------------------------------------------------------------ the estimator and the optimiser
def centered_ranks(x):
    r = torch.empty_like(x); r[x.argsort()] = torch.arange(len(x), dtype=x.dtype, device=x.device)
    return r / (len(x) - 1) - 0.5


class GaussianSmoothingES:
    """Gradient ascent on F_sigma(theta) with the Monte Carlo estimator of handout Eq. 10.

    antithetic=True : (1 / 2 N sigma) sum_i [F(theta + sigma g_i) - F(theta - sigma g_i)] g_i      (2N evaluations)
    antithetic=False: (1 / N sigma)   sum_i [F(theta + sigma g_i) - F(theta)] g_i                  (N + 1 evaluations;
                      subtracting F(theta) keeps the estimator unbiased since E[g] = 0, and reduces variance)
    orthogonal=True : the g_i are made mutually orthogonal (QR), keeping their Gaussian norms.
    shaping="ranks" : replace the F values by centred ranks (biased, scale-free; Salimans et al. 2017).
    The step is taken by Adam (or SGD) on the flat parameter vector; the model always holds the current theta."""

    def __init__(self, model, sigma=3e-3, n_pairs=32, lr=1e-3, antithetic=True, orthogonal=False, shaping=None,
                 optimizer="adam", seed=0):
        self.model, self.params = model, trainable_params(model)
        self.sigma, self.n, self.antithetic, self.orthogonal, self.shaping = sigma, n_pairs, antithetic, orthogonal, shaping
        self.theta = torch.nn.Parameter(parameters_to_vector(self.params).detach().clone())
        self.d, self.device = self.theta.numel(), self.theta.device
        self.gen = torch.Generator(device=self.device); self.gen.manual_seed(seed)
        self.opt = torch.optim.Adam([self.theta], lr=lr) if optimizer == "adam" else torch.optim.SGD([self.theta], lr=lr)
        self.t = 0

    def directions(self):
        G = torch.randn(self.n, self.d, generator=self.gen, device=self.device)
        if self.orthogonal:
            norms = G.norm(dim=1, keepdim=True)
            Q, _ = torch.linalg.qr(G.T, mode="reduced")           # d x n with orthonormal columns
            G = Q.T * norms
        return G

    @torch.no_grad()
    def estimate_gradient(self, F, batch, G=None):
        """Return (grad_hat, stats). Leaves the model at theta."""
        theta = self.theta.data
        G = self.directions() if G is None else G
        Fp = torch.empty(self.n, device=self.device); Fm = torch.empty(self.n, device=self.device)
        for i in range(self.n):
            vector_to_parameters(theta + self.sigma * G[i], self.params); Fp[i] = F(batch)
            if self.antithetic:
                vector_to_parameters(theta - self.sigma * G[i], self.params); Fm[i] = F(batch)
        vector_to_parameters(theta, self.params)
        if self.antithetic:
            vals = torch.cat([Fp, Fm])
            if self.shaping == "ranks": vals = centered_ranks(vals)
            diff = (vals[:self.n] - vals[self.n:]) / 2
        else:
            F0 = F(batch)
            vals = torch.cat([Fp, torch.tensor([F0], device=self.device)])
            if self.shaping == "ranks": vals = centered_ranks(vals)
            diff = vals[:self.n] - vals[self.n]
        grad = (diff[:, None] * G).sum(dim=0) / (self.n * self.sigma)
        stats = dict(F_sigma=float(torch.cat([Fp, Fm]).mean() if self.antithetic else Fp.mean()),
                     grad_norm=float(grad.norm()), n_eval=2 * self.n if self.antithetic else self.n + 1)
        return grad, stats

    def step(self, F, batch):
        grad, stats = self.estimate_gradient(F, batch)
        self.theta.grad = -grad                                   # ascent on F
        self.opt.step(); self.theta.grad = None; self.t += 1
        with torch.no_grad(): vector_to_parameters(self.theta.data, self.params)
        return stats

    def set_theta(self, theta):
        """Reset the optimiser state and the model to a given flat parameter vector."""
        with torch.no_grad():
            self.theta.data.copy_(theta); vector_to_parameters(self.theta.data, self.params)
        self.opt.state.clear(); self.t = 0


def run_es(es, F, steps, F_eval=None, eval_batch=None, eval_every=10, log_every=0, tag=""):
    """ES for `steps` steps on fresh minibatches. Returns a DataFrame with F_sigma per step and F_eval on a fixed
    held-out batch every `eval_every` steps, plus the cumulative number of forward passes."""
    rows, t0, n0 = [], time.time(), F.n_forward
    for k in range(1, steps + 1):
        stats = es.step(F, F.sample_batch())
        row = dict(step=k, F_sigma=stats["F_sigma"], grad_norm=stats["grad_norm"], n_forward=F.n_forward - n0, seconds=time.time() - t0)
        if F_eval is not None and (k % eval_every == 0 or k == 1):
            row["F_eval"] = F_eval(eval_batch)
        rows.append(row)
        if log_every and k % log_every == 0:
            print(f"  {tag}step {k:4d}  F_sigma {stats['F_sigma']:.4f}" + (f"  F_eval {row['F_eval']:.4f}" if "F_eval" in row else "") +
                  f"  |grad| {stats['grad_norm']:.3g}  ({time.time() - t0:.0f} s)")
    return pd.DataFrame(rows)


def backprop_steps(model, F, steps, lr=1e-4, F_eval=None, eval_batch=None, eval_every=10):
    """Adam on the same minibatch objective with exact gradients (the notebook-4 optimiser), for the equal-compute
    comparison. One step = one forward + one backward pass (counted as 3 forward-equivalents)."""
    params = trainable_params(model)
    opt = torch.optim.Adam(params, lr=lr)
    rows, t0, n0 = [], time.time(), F.n_forward
    for k in range(1, steps + 1):
        batch = F.sample_batch()
        val, grad = F.value_and_grad(batch)
        for p, g in zip(params, _split_like(grad, params)): p.grad = -g      # ascent on F
        opt.step()
        for p in params: p.grad = None
        row = dict(step=k, F=val, n_forward=3 * (F.n_forward - n0), seconds=time.time() - t0)
        if F_eval is not None and (k % eval_every == 0 or k == 1):
            row["F_eval"] = F_eval(eval_batch)
        rows.append(row)
    return pd.DataFrame(rows)


def _split_like(vec, params):
    out, k = [], 0
    for p in params:
        out.append(vec[k:k + p.numel()].view_as(p)); k += p.numel()
    return out
