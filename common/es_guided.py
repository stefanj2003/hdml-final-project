"""
Notebook 8: a learned *direction* structure for the sampling distribution (Guided ES), a frozen weight-scale sigma,
and a controlled ES driver (best-of-trajectory / accept-or-undo / trust region) that any estimator can run under.

Guided ES (Maheswaranathan, Metz, Tucker, Choi, Sohl-Dickstein, ICML 2019), in the normalisation of notebook 5:

    eps = sigma * ( sqrt(alpha) g + sqrt((1 - alpha) d / k) U z ),   g ~ N(0, I_d),  z ~ N(0, I_k),
    U in R^{d x k} with orthonormal columns (the guide subspace), 0 < alpha <= 1.

E|eps|^2 = sigma^2 d for every alpha, so sigma keeps its meaning and alpha only moves variance from the d isotropic
directions into the k guide directions; alpha = 1 is the isotropic estimator bitwise. The antithetic estimator
    (1 / 2 N sigma^2) sum_i [F(theta + eps_i) - F(theta - eps_i)] eps_i
is an estimate of S grad F_S with S = alpha I + (1 - alpha)(d/k) U U^T, an ascent direction for any positive definite S.
It is what `GaussianSmoothingES.estimate_gradient` computes when `directions()` returns eps_i / sigma, so the whole
method is one override of `directions()` plus the bookkeeping of U. `common/es.py` is untouched.
"""
import time
import numpy as np
import pandas as pd
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from common.es import GaussianSmoothingES, trainable_params


class GuidedES(GaussianSmoothingES):
    """guide: "past_grads" (U spans the last k gradient estimates), "adam_m" (past_grads plus Adam's first moment),
    "fixed" (U given by set_guide: the exact gradient for the ceiling, random vectors for the control).
    Until the buffer holds k vectors the missing columns simply carry no variance (the first k steps are a warm-up)."""

    def __init__(self, model, sigma=1e-3, alpha=0.5, k=16, guide="past_grads", n_pairs=32, lr=3e-4, shaping=None,
                 optimizer="adam", seed=0):
        super().__init__(model, sigma=sigma, n_pairs=n_pairs, lr=lr, antithetic=True, orthogonal=False,
                         shaping=shaping, optimizer=optimizer, seed=seed)
        assert 0 < alpha <= 1 and k >= 1 and guide in ("past_grads", "adam_m", "fixed")
        self.alpha, self.k, self.guide = float(alpha), int(k), guide
        self.buffer, self.fixed, self.U = [], None, None

    # ---------------------------------------------------------------- the subspace
    def set_guide(self, vectors):
        """vectors: d x m tensor (or a list of d-vectors). Used with guide="fixed"; also allowed as a seed for the others."""
        V = torch.stack(list(vectors), dim=1) if isinstance(vectors, (list, tuple)) else vectors
        self.fixed = V.to(self.device, torch.float32).reshape(self.d, -1)
        self._refresh()

    def _refresh(self):
        cols = []
        if self.fixed is not None: cols.append(self.fixed)
        if self.guide != "fixed" and self.buffer: cols.append(torch.stack(self.buffer, dim=1))
        if self.guide == "adam_m":
            st = self.opt.state.get(self.theta, {})
            if "exp_avg" in st: cols.append(st["exp_avg"].detach()[:, None].float())
        if not cols:
            self.U = None; return
        V = torch.cat(cols, dim=1)[:, -self.k:]                    # at most k columns, the most recent ones
        Q, R = torch.linalg.qr(V, mode="reduced")
        keep = R.diagonal().abs() > 1e-6 * R.diagonal().abs().max()   # drop linearly dependent columns
        self.U = Q[:, keep]

    def subspace_fraction(self, g):
        """|U^T g| / |g|: the share of g inside the guide subspace (sqrt(k/d) for a random U)."""
        if self.U is None: return 0.0
        return float((self.U.T @ g).norm() / g.norm().clamp_min(1e-12))

    # ---------------------------------------------------------------- the estimator
    def directions(self):
        G = torch.randn(self.n, self.d, generator=self.gen, device=self.device)
        if self.alpha >= 1 or self.U is None:
            return G
        m = self.U.shape[1]
        Z = torch.randn(self.n, m, generator=self.gen, device=self.device)
        return float(np.sqrt(self.alpha)) * G + float(np.sqrt((1 - self.alpha) * self.d / self.k)) * (Z @ self.U.T)

    def step(self, F, batch):
        grad, stats = self.estimate_gradient(F, batch)
        self.theta.grad = -grad                                   # ascent on F
        self.opt.step(); self.theta.grad = None; self.t += 1
        with torch.no_grad(): vector_to_parameters(self.theta.data, self.params)
        if self.guide in ("past_grads", "adam_m"):
            self.buffer.append((grad / grad.norm().clamp_min(1e-12)).detach())
            self.buffer = self.buffer[-self.k:]
            self._refresh()
        stats["n_guide"] = 0 if self.U is None else int(self.U.shape[1])
        return stats

    def set_theta(self, theta, reset_guide=False):
        super().set_theta(theta)
        if reset_guide:
            self.buffer, self.fixed, self.U = [], None, None
        else:
            self._refresh()                                       # Adam's moment is gone; keep the gradient history


# ---------------------------------------------------------------- a frozen, data-free Sigma from the weight scales
def weight_scale_log_sigma(model, sigma):
    """log sigma per trainable tensor: sigma * rms(tensor) / mean over tensors of rms (so the mean scale is 1 and
    sigma keeps its meaning). For `AdaptiveGaussianES(granularity="matrix", learn_sigma=False)` + `set_log_sigma`."""
    rms = torch.tensor([p.detach().float().pow(2).mean().sqrt().item() for p in trainable_params(model)])
    return torch.log(sigma * (rms / rms.mean()).clamp_min(1e-6))


def lora_vector(folder, keys=None):
    """Flat parameter vector of a saved LoRA adapter folder (safetensors), in a fixed key order; for displacements."""
    from safetensors.torch import load_file
    sd = load_file(str(folder) + "/adapter_model.safetensors")
    keys = sorted(sd) if keys is None else keys
    return torch.cat([sd[k].float().reshape(-1) for k in keys]), keys


# ---------------------------------------------------------------- the controlled driver
def run_es_controlled(es, F, steps, F_hold, hold_batch, control=None, radius=None, eval_every=10, log_every=0,
                      tag="", before_step=None, callback=None, callback_every=0):
    """ES on fresh minibatches with an optional drift control:
         None     : plain (notebook 5)
         "best"   : evaluate the held-out batch every `eval_every` steps and return the best theta seen, not the last
         "accept" : after every step evaluate the held-out batch; if it fell, undo the step (theta restored; the
                    optimiser state keeps its moments). One extra evaluation per step.
         "trust"  : after every step project theta back onto the ball |theta - theta_start| <= radius
       before_step(es, F, batch) is an optional hook (the exact-gradient guide uses it); callback(es, k) is called
       every `callback_every` steps (cosine checks), after the step and its control.
       Returns (curve DataFrame, info dict: F_hold_start/end/best, displacement, rejected, n_forward)."""
    assert control in (None, "best", "accept", "trust")
    if control == "trust": assert radius is not None and radius > 0
    theta0 = es.theta.data.clone()
    rows, t0, n0 = [], time.time(), F.n_forward
    F_prev = F_hold(hold_batch); F_start = F_prev
    best_val, best_theta, rejected = F_prev, theta0.clone(), 0
    for k in range(1, steps + 1):
        batch = F.sample_batch()
        if before_step is not None: before_step(es, F, batch)
        theta_prev = es.theta.data.clone() if control == "accept" else None
        st = es.step(F, batch)
        row = dict(step=k, F_sigma=st["F_sigma"], grad_norm=st["grad_norm"], n_forward=F.n_forward - n0,
                   seconds=time.time() - t0, n_guide=st.get("n_guide", np.nan))
        with torch.no_grad():
            if control == "trust":
                delta = es.theta.data - theta0; nrm = delta.norm()
                if nrm > radius:
                    es.theta.data.copy_(theta0 + delta * (radius / nrm)); vector_to_parameters(es.theta.data, es.params)
            if control == "accept":
                val = F_hold(hold_batch)
                if val < F_prev:
                    es.theta.data.copy_(theta_prev); vector_to_parameters(es.theta.data, es.params); rejected += 1
                    row["accepted"] = 0
                else:
                    F_prev = val; row["accepted"] = 1
                row["F_hold"] = F_prev
            elif k % eval_every == 0 or k == 1 or k == steps:
                val = F_hold(hold_batch); row["F_hold"] = val
                if control == "best" and val > best_val:
                    best_val, best_theta = val, es.theta.data.clone()
            row["displacement"] = float((es.theta.data - theta0).norm())
        rows.append(row)
        if callback is not None and callback_every and (k % callback_every == 0 or k == 1):
            callback(es, k)
        if log_every and k % log_every == 0:
            print(f"   {tag}step {k:4d}  F_sigma {st['F_sigma']:.4f}" + (f"  F_hold {row['F_hold']:.4f}" if "F_hold" in row else "") +
                  f"  |grad| {st['grad_norm']:.3g}  disp {row['displacement']:.3f}" + (f"  rejected {rejected}" if control == "accept" else "") +
                  f"  ({time.time() - t0:.0f} s)")
    if control == "best":
        with torch.no_grad():
            es.theta.data.copy_(best_theta); vector_to_parameters(es.theta.data, es.params)
    F_end = F_hold(hold_batch)
    info = dict(F_hold_start=F_start, F_hold_end=F_end, F_hold_best=max(best_val, F_end),
                displacement=float((es.theta.data - theta0).norm()), rejected=rejected, n_forward=F.n_forward - n0,
                seconds=time.time() - t0)
    return pd.DataFrame(rows), info


def cosine(a, b):
    return float(torch.dot(a, b) / (a.norm() * b.norm()).clamp_min(1e-12))


def one_step_gain(es, g_hat, F_test, test_batch, lr):
    """F_test after one Adam-style first step (lr * g / |g| per coordinate, which is Adam's bias-corrected first step)
    minus F_test before it. Leaves theta unchanged."""
    theta = es.theta.data
    with torch.no_grad():
        before = F_test(test_batch)
        vector_to_parameters(theta + lr * g_hat / (g_hat.abs() + 1e-12), es.params)
        after = F_test(test_batch)
        vector_to_parameters(theta, es.params)
    return after - before
