"""
Differentiable Top-K operator via entropic optimal transport (Sinkhorn).

Ported from google-research/soft_topk/soft_ot.py (Apache License 2.0):
    https://github.com/google-research/google-research/tree/master/soft_topk
Paper: Xie et al., "Differentiable Top-k Operator with Optimal Transport",
    NeurIPS 2020, arXiv:2002.06504.

Changes w.r.t. the original:
  * device handling follows the input tensor instead of torch.cuda.is_available()
    (so the operator also runs on CPU and on non-default GPUs);
  * computations are done in float32 regardless of the input dtype (the
    backward linear algebra is done in float64 for stability);
  * scores are negated internally so that the k LARGEST scores are selected
    (the original assigns the k smallest values to the first anchor);
  * masked items (-inf) are removed from the transport problem: per row, eligible
    items get source mass 1/n_valid and masked items mass 0, the target masses
    are [k/n_valid, (n_valid-k)/n_valid]. Masked items therefore receive exactly
    zero weight and zero gradient (the original fills -inf with a finite value);
  * the cost normalisation is per row over eligible items only (the original uses
    a batch-global, detached max) and is differentiable w.r.t. those scores;
  * rows with fewer than k eligible items raise a ValueError; rows with exactly
    k eligible items (degenerate OT problem, target mass 0) bypass Sinkhorn and
    return the constant hard selection (weight 1 on all eligible items, zero grad);
  * the backward uses a safe 1/mu (0 for masked items) and clamps the k x k
    matrix Kappa (>= 0 in exact arithmetic, -> 0 for hard selections) away from 0.
  * Sinkhorn stops once the relative row-marginal error is below `tol` (default
    1e-5, checked every 10 iterations, capped at `max_iter`=5000; a warning is
    raised if the cap is hit). The implicit-differentiation backward assumes a
    converged plan; the saved (final) plan is the converged one.
The Sinkhorn update rules and the implicit-differentiation formula are unchanged.
"""

import warnings

import torch
import torch.nn.functional as F
from torch.autograd import Function


CHECK_EVERY = 10  # convergence is checked every CHECK_EVERY Sinkhorn iterations


def row_marginal_error(Gamma, mu):
    """max_i |sum_j Gamma_ij - mu_i| / mu_i over items with mu_i > 0 (column
    marginals are exact after each Sinkhorn update, so this is the residual)."""
    valid = mu > 0
    rel = (Gamma.sum(-1, keepdim=True) - mu).abs() / mu.clamp_min(1e-30)
    return rel.masked_fill(~valid, 0.0).amax().item()


def sinkhorn_forward(C, mu, nu, epsilon, max_iter, tol=0.0):
    """Sinkhorn forward (probability domain); stops when the row-marginal error < tol."""
    bs, _, k_ = C.size()
    v = torch.ones([bs, 1, k_], device=C.device, dtype=C.dtype) / k_
    G = torch.exp(-C / epsilon)
    n_iter, err = 0, float('nan')
    for n_iter in range(1, max_iter + 1):
        u = mu / (G * v).sum(-1, keepdim=True)
        v = nu / (G * u).sum(-2, keepdim=True)
        if tol > 0 and (n_iter % CHECK_EVERY == 0 or n_iter == max_iter):
            err = row_marginal_error(u * G * v, mu)
            if err < tol:
                break
    Gamma = u * G * v
    if tol <= 0:
        err = row_marginal_error(Gamma, mu)
    return Gamma, n_iter, err


def sinkhorn_forward_stablized(C, mu, nu, epsilon, max_iter, tol=0.0):
    """Sinkhorn forward in log space (numerically stable for small epsilon);
    stops when the row-marginal error < tol."""
    bs, n, k_ = C.size()
    f = torch.zeros([bs, n, 1], device=C.device, dtype=C.dtype)
    g = torch.zeros([bs, 1, k_], device=C.device, dtype=C.dtype)
    epsilon_log_mu = epsilon * torch.log(mu)
    epsilon_log_nu = epsilon * torch.log(nu)

    def min_epsilon_row(Z):
        return -epsilon * torch.logsumexp(-Z / epsilon, -1, keepdim=True)

    def min_epsilon_col(Z):
        return -epsilon * torch.logsumexp(-Z / epsilon, -2, keepdim=True)

    n_iter, err = 0, float('nan')
    for n_iter in range(1, max_iter + 1):
        f = min_epsilon_row(C - g) + epsilon_log_mu
        g = min_epsilon_col(C - f) + epsilon_log_nu
        if tol > 0 and (n_iter % CHECK_EVERY == 0 or n_iter == max_iter):
            err = row_marginal_error(torch.exp((-C + f + g) / epsilon), mu)
            if err < tol:
                break
    Gamma = torch.exp((-C + f + g) / epsilon)
    if tol <= 0:
        err = row_marginal_error(Gamma, mu)
    return Gamma, n_iter, err


KAPPA_MIN = 1e-12  # lower bound for Kappa (float64), avoids division by ~0 / sign flips


def sinkhorn_backward(grad_output_Gamma, Gamma, mu, nu, epsilon):
    """
    Analytic gradient of the OT plan w.r.t. the cost matrix (Xie et al., 2020).
    mu: [bs or 1, n, 1] (entries may be 0 for masked items), nu: [bs or 1, 1, k+1].
    Computed in float64; rows with mu = 0 have Gamma = 0 and get zero gradient.
    """
    out_dtype = grad_output_Gamma.dtype
    grad_output_Gamma, Gamma = grad_output_Gamma.double(), Gamma.double()
    mu, nu = mu.double(), nu.double()

    nu_ = nu[:, :, :-1]
    Gamma_ = Gamma[:, :, :-1]

    mu_flat = mu.squeeze(-1)  # [bs or 1, n]
    inv_mu = torch.where(mu_flat > 0, 1.0 / mu_flat.clamp_min(1e-300), torch.zeros_like(mu_flat))
    Kappa = torch.diag_embed(nu_.squeeze(-2))         - torch.matmul(Gamma_.transpose(-1, -2) * inv_mu.unsqueeze(-2), Gamma_)  # [bs, k, k]
    if Kappa.shape[-1] == 1:  # top-k uses k = 1 anchor dimension: scalar Kappa >= 0
        Kappa = Kappa.clamp_min(KAPPA_MIN)
    inv_Kappa = torch.inverse(Kappa)  # [bs, k, k]

    Gamma_mu = inv_mu.unsqueeze(-1) * Gamma_
    L = Gamma_mu.matmul(inv_Kappa)  # [bs, n, k]
    G1 = grad_output_Gamma * Gamma  # [bs, n, k+1]

    g1 = G1.sum(-1)
    G21 = (g1 * inv_mu).unsqueeze(-1) * Gamma
    g1_L = g1.unsqueeze(-2).matmul(L)  # [bs, 1, k]
    G22 = g1_L.matmul(Gamma_mu.transpose(-1, -2)).transpose(-1, -2) * Gamma
    G23 = - F.pad(g1_L, pad=(0, 1), mode='constant', value=0) * Gamma
    G2 = G21 + G22 + G23

    g2 = G1.sum(-2).unsqueeze(-1)[:, :-1, :]  # [bs, k, 1]
    G31 = - L.matmul(g2) * Gamma
    G32 = F.pad(inv_Kappa.matmul(g2).transpose(-1, -2), pad=(0, 1), mode='constant', value=0) * Gamma
    G3 = G31 + G32

    return ((-G1 + G2 + G3) / epsilon).to(out_dtype)  # [bs, n, k+1]


class TopKFunc(Function):
    @staticmethod
    def forward(ctx, C, mu, nu, epsilon, max_iter, tol, stats):
        with torch.no_grad():
            if epsilon > 1e-2:
                Gamma, n_iter, err = sinkhorn_forward(C, mu, nu, epsilon, max_iter, tol)
                if bool(torch.any(Gamma != Gamma)):
                    Gamma, n_iter, err = sinkhorn_forward_stablized(C, mu, nu, epsilon, max_iter, tol)
            else:
                Gamma, n_iter, err = sinkhorn_forward_stablized(C, mu, nu, epsilon, max_iter, tol)
        stats['n_iter'], stats['marginal_error'] = n_iter, err
        stats['converged'] = (tol <= 0) or (err < tol)
        if not stats['converged']:
            warnings.warn(f"SoftTopK: Sinkhorn did not converge in {max_iter} iterations "
                          f"(row-marginal error {err:.2e} > tol {tol:.0e}); "
                          f"gradients may be inaccurate.", RuntimeWarning)
        # the backward (implicit differentiation) uses this final, converged plan
        ctx.save_for_backward(mu, nu, Gamma)
        ctx.epsilon = epsilon
        return Gamma

    @staticmethod
    def backward(ctx, grad_output_Gamma):
        mu, nu, Gamma = ctx.saved_tensors
        with torch.no_grad():
            grad_C = sinkhorn_backward(grad_output_Gamma, Gamma, mu, nu, ctx.epsilon)
        return grad_C, None, None, None, None, None, None


class SoftTopK(torch.nn.Module):
    """
    Soft top-k membership.

    Input  scores: [B, N] (entries may be -inf to exclude items, e.g. history).
    Output A:      [B, N] with A in [0, 1] and sum_j A[b, j] = k;
                   A -> hard top-k indicator as epsilon -> 0.
    """

    def __init__(self, k, epsilon=0.1, max_iter=5000, tol=1e-5):
        """
        max_iter: cap on Sinkhorn iterations; tol: stop once the relative
        row-marginal error is below tol (tol <= 0 runs exactly max_iter iterations).
        After each forward, self.last_stats holds n_iter / marginal_error / converged.
        """
        super().__init__()
        self.k = k
        self.epsilon = epsilon
        self.max_iter = max_iter
        self.tol = tol
        self.last_stats = {}

    def forward(self, scores):
        scores = scores.float()
        bs, n = scores.size()
        assert 0 < self.k < n, "k must be in (0, n_items)"

        mask = torch.isinf(scores) & (scores < 0)          # excluded items
        n_valid = (~mask).sum(dim=1)                       # [bs]
        if bool((n_valid < self.k).any()):
            bad = torch.nonzero(n_valid < self.k).flatten().tolist()
            raise ValueError(
                f"SoftTopK: rows {bad} have fewer than k={self.k} unmasked items "
                f"(unmasked counts: {n_valid[bad].tolist()}); cannot select k items.")

        # masked scores never enter the graph -> exactly zero gradient for them
        x = -scores.masked_fill(mask, 0.0)
        hard_full = (~mask).float() + 0.0 * x              # selection for rows with n_valid == k

        regular = n_valid > self.k
        if not bool(regular.any()):
            self.last_stats = {'n_iter': 0, 'marginal_error': 0.0, 'converged': True}
            return hard_full
        idx = torch.nonzero(regular).flatten()
        A_reg = self._sinkhorn_topk(x[idx], mask[idx], n_valid[idx])
        if idx.numel() == bs:
            return A_reg
        return hard_full.index_copy(0, idx, A_reg)

    def _sinkhorn_topk(self, x, mask, n_valid):
        """x = -scores (masked entries arbitrary), rows with n_valid > k."""
        bs, n = x.size()
        nv = n_valid.to(x.dtype).view(bs, 1, 1)

        # The OT plan sends the k *smallest* x (= largest scores) to anchor 0.
        anchors = torch.tensor([0., 1.], device=x.device).view(1, 1, 2)
        C = (x.view(bs, n, 1) - anchors) ** 2
        C = C.masked_fill(mask.unsqueeze(-1), 0.0)         # masked rows of C are irrelevant (mu = 0)
        C = C / C.amax(dim=(1, 2), keepdim=True).clamp_min(1e-12)

        mu = (~mask).to(x.dtype).unsqueeze(-1) / nv        # [bs, n, 1], 0 for masked items
        nu = torch.cat([self.k / nv, (nv - self.k) / nv], dim=-1)  # [bs, 1, 2]

        stats = {}
        Gamma = TopKFunc.apply(C, mu, nu, self.epsilon, self.max_iter, self.tol, stats)
        self.last_stats = stats
        return Gamma[:, :, 0] * nv.view(bs, 1)
