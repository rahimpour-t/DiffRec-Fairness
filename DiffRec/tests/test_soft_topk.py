"""
Standalone checks for DiffRec/models/soft_topk.py (SoftTopK).

Usage (from the repository root or anywhere):
    python DiffRec/tests/test_soft_topk.py [path-to-DiffRec-folder]
The DiffRec folder defaults to the parent of this tests/ directory.
Runs on CPU and, if available, CUDA. Exit code 1 if any test FAILs at the supported
epsilons (0.1, 0.05, 0.01); eps=0.001 is a stress test reported separately.
Does not modify any repository file.
"""
import os
import sys
import math
import torch

_DEFAULT_DIFFREC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_arg = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('-') else None
sys.path.insert(0, _arg or _DEFAULT_DIFFREC)
from models.soft_topk import SoftTopK  # noqa: E402
import models.soft_topk as st  # noqa: E402

B, N, K = 4, 1293, 50                      # FTKY profile-matched dimensions
MASK_COUNTS = [0, 10, 300, 1200]           # per-row #masked items (1200 -> 93 left > K)
EPSILONS = [0.1, 0.05, 0.01]               # 0.01 = default (code, CLI, run_topk.sh)
MAX_ITER = 5000                            # cap (convergence-based stopping)
TOL = 1e-5                                 # Sinkhorn row-marginal tolerance

TOL_SUM = 1e-3        # |sum_j A_bj - K|
TOL_RANGE = 1e-3      # A in [-tol, 1 + tol]
TOL_MASKED = 0.0      # masked items must get exactly zero weight
TOL_MONO = 1e-4       # A must be non-increasing in score (up to tol)
MIN_OVERLAP = 0.90    # |topk(A) ∩ topk(scores)| / K

results = []


STRESS = False   # set while running unsupported eps=0.001 stress configuration


def report(name, ok, detail='', info=False):
    status = 'INFO' if info else ('PASS' if ok else 'FAIL')
    if STRESS and not info:
        status = 'STRESS-' + status
    results.append((name, status, detail))
    print(f'[{status}] {name}' + (f'  -- {detail}' if detail else ''))


def make_scores(device, seed=0, mask_counts=MASK_COUNTS):
    """DiffRec-like x0 predictions: popularity-skewed values in ~[-0.2, 0.8]."""
    g = torch.Generator().manual_seed(seed)
    pop = torch.log1p(torch.arange(N, 0, -1).float()) / math.log1p(N)     # skew
    pop = pop[torch.randperm(N, generator=g)]
    scores = 0.5 * pop.unsqueeze(0) + 0.1 * torch.randn(len(mask_counts), N, generator=g)
    mask = torch.zeros(len(mask_counts), N, dtype=torch.bool)
    for b, m in enumerate(mask_counts):
        mask[b, torch.randperm(N, generator=g)[:m]] = True
    scores = scores.masked_fill(mask, float('-inf'))
    return scores.to(device), mask.to(device)


def run_config(device, eps, mask_counts=MASK_COUNTS, tag=''):
    name = f'[{device} eps={eps}{tag}]'
    scores, mask = make_scores(device, mask_counts=mask_counts)
    s = scores.clone().requires_grad_(True)
    op = SoftTopK(K, epsilon=eps, max_iter=MAX_ITER, tol=TOL)
    A = op(s)
    stt = op.last_stats

    # 11a. Sinkhorn converged before the cap; backward uses this converged plan
    report(f'{name} 11a Sinkhorn converged (tol={TOL:g}, cap={MAX_ITER})',
           stt['converged'] and stt['marginal_error'] < TOL and stt['n_iter'] < MAX_ITER,
           f"iterations={stt['n_iter']}, row-marginal error={stt['marginal_error']:.2e}")

    # 9a. NaN/Inf in forward
    report(f'{name} 9a forward finite', bool(torch.isfinite(A).all()),
           f'non-finite entries: {int((~torch.isfinite(A)).sum())}')

    # 1. shape and row sums
    sums = A.sum(1)
    err = (sums - K).abs().max().item()
    report(f'{name} 1 shape & row sums == K',
           tuple(A.shape) == (len(mask_counts), N) and err < TOL_SUM,
           f'shape={tuple(A.shape)}, max|sum-K|={err:.2e}')

    # 2. range
    lo, hi = A.min().item(), A.max().item()
    report(f'{name} 2 weights in [0,1]', lo >= -TOL_RANGE and hi <= 1 + TOL_RANGE,
           f'min={lo:.3e}, max={hi:.6f}')

    # 3. masked items ~ 0 (6: per row with different mask counts)
    per_row = []
    ok3 = True
    for b, m in enumerate(mask_counts):
        if m == 0:
            per_row.append(f'row{b}(m=0): n/a')
            continue
        mx = A[b][mask[b]].max().item()
        tot = A[b][mask[b]].sum().item()
        ok3 &= mx <= TOL_MASKED
        per_row.append(f'row{b}(m={m}): max={mx:.1e} total={tot:.1e}')
    report(f'{name} 3/6 masked items exactly 0 weight', ok3, '; '.join(per_row))

    # backward with a random linear objective (sum(A) is constant = K -> zero grad)
    w = torch.randn(A.shape, generator=torch.Generator().manual_seed(1)).to(device)
    (A * w).sum().backward()
    gr = s.grad

    # 9b. NaN/Inf in backward
    report(f'{name} 9b backward finite', bool(torch.isfinite(gr).all()),
           f'non-finite grads: {int((~torch.isfinite(gr)).sum())}')

    # 4. finite & nonzero grads for unmasked scores
    unm = ~mask
    row_norms = [gr[b][unm[b]].norm().item() for b in range(len(mask_counts))]
    frac_nz = (gr[unm] != 0).float().mean().item()
    ok4 = bool(torch.isfinite(gr[unm]).all()) and all(r > 0 for r in row_norms)
    report(f'{name} 4 unmasked grads finite & nonzero (per row)', ok4,
           'row grad norms=' + ', '.join(f'{r:.2e}' for r in row_norms)
           + f'; elementwise nonzero fraction={frac_nz:.3f}')

    # 5. masked scores get no gradient
    if mask.any():
        mg = gr[mask].abs().max().item()
        report(f'{name} 5 masked scores zero grad', mg == 0.0, f'max|grad| masked={mg:.1e}')

    # 8. ranking / soft selection vs hard torch.topk
    hard_idx = scores.topk(K, dim=1).indices
    hard = torch.zeros_like(A).scatter_(1, hard_idx, 1.0)
    soft_idx = A.detach().topk(K, dim=1).indices
    overlaps, mono_viol, mass = [], [], []
    for b in range(len(mask_counts)):
        overlaps.append(len(set(hard_idx[b].tolist()) & set(soft_idx[b].tolist())) / K)
        order = scores[b].argsort(descending=True)
        order = order[unm[b][order]]                       # unmasked, by score desc
        a_sorted = A[b].detach()[order]
        mono_viol.append(max(0.0, (a_sorted[1:] - a_sorted[:-1]).max().item()))
        mass.append((A[b].detach() * hard[b]).sum().item() / K)
    report(f'{name} 8a top-K set overlap with torch.topk', min(overlaps) >= MIN_OVERLAP,
           'overlap per row=' + ', '.join(f'{o:.2f}' for o in overlaps))
    report(f'{name} 8b soft weights monotone in score', max(mono_viol) <= TOL_MONO,
           f'max increase along descending score={max(mono_viol):.2e}')
    l1 = (A.detach() - hard).abs().sum(1) / (2 * K)
    report(f'{name} 8c soft mass on hard top-K', True,
           'share per row=' + ', '.join(f'{m:.3f}' for m in mass)
           + '; L1/(2K)=' + ', '.join(f'{v:.3f}' for v in l1.tolist()), info=True)


FD_STEP = 3e-3   # float32 central differences are unstable for h <= 1e-3 at eps=0.01


def fd_check(device, eps):
    """4b: finite-difference check of the full gradient (Sinkhorn backward +
    differentiable fill / cost normalisation). Random directions over all unmasked
    scores, *including* each row's min/max score."""
    scores, mask = make_scores(device, seed=3)
    w = torch.randn(scores.shape, generator=torch.Generator().manual_seed(4)).to(device)
    op = SoftTopK(K, epsilon=eps, max_iter=MAX_ITER, tol=TOL)
    s = scores.clone().requires_grad_(True)
    (op(s) * w).sum().backward()
    base = scores.masked_fill(mask, 0.0)
    f = lambda x: (op(x.masked_fill(mask, float('-inf'))) * w).double().sum().item()  # noqa: E731
    errs, parts = [], []
    for seed in (5, 6, 7):
        d = torch.randn(scores.shape, generator=torch.Generator().manual_seed(seed)).to(device)
        d = d.masked_fill(mask, 0.0)
        d = d / d.norm()
        fd = (f(base + FD_STEP * d) - f(base - FD_STEP * d)) / (2 * FD_STEP)
        an = (s.grad.masked_fill(mask, 0.0) * d).sum().item()
        rel = abs(fd - an) / max(abs(fd), abs(an), 1e-8)
        errs.append(rel)
        parts.append(f'an={an:+.4f}/fd={fd:+.4f}')
    report(f'[{device} eps={eps}] 4b grad matches finite difference (h={FD_STEP:g}, 3 dirs)',
           max(errs) < 0.05, '; '.join(parts) + f'; max rel.err={max(errs):.2%}')


def reference_soft_topk(scores, k, eps, tol=1e-10, max_iter=20000):
    """Float64 reference: per row, masked items are physically removed and the
    (original, unmasked) OT top-k problem is solved on the eligible items with plain
    autograd through log-domain Sinkhorn (no custom backward). Masked -> weight 0."""
    scores = scores.double()
    rows = []
    for b in range(scores.shape[0]):
        valid = ~(torch.isinf(scores[b]) & (scores[b] < 0))
        x = -scores[b][valid]
        n = x.numel()
        out = torch.zeros_like(scores[b])
        if n == k:
            out = out.masked_fill(valid, 1.0) + 0.0 * scores[b].masked_fill(~valid, 0.0)
            rows.append(out)
            continue
        C = (x.view(1, n, 1) - torch.tensor([0., 1.], dtype=x.dtype, device=x.device).view(1, 1, 2)) ** 2
        C = C / C.max()
        mu = torch.full([1, n, 1], 1.0 / n, dtype=x.dtype, device=x.device)
        nu = torch.tensor([k / n, (n - k) / n], dtype=x.dtype, device=x.device).view(1, 1, 2)
        f = torch.zeros([1, n, 1], dtype=x.dtype)
        g = torch.zeros([1, 1, 2], dtype=x.dtype)
        for it in range(1, max_iter + 1):
            f = -eps * torch.logsumexp(-(C - g) / eps, -1, keepdim=True) + eps * torch.log(mu)
            g = -eps * torch.logsumexp(-(C - f) / eps, -2, keepdim=True) + eps * torch.log(nu)
            if it % 10 == 0:
                with torch.no_grad():
                    P = torch.exp((-C + f + g) / eps)
                    if ((P.sum(-1, keepdim=True) - mu).abs() / mu).max().item() < tol:
                        break
        a = torch.exp((-C + f + g) / eps)[0, :, 0] * n
        rows.append(out.masked_scatter(valid, a))
    return torch.stack(rows)


def reference_check(device, eps):
    """4c: full gradient vs. unrolled-autograd float64 reference."""
    scores, mask = make_scores(device, seed=3)
    w = torch.randn(scores.shape, generator=torch.Generator().manual_seed(4)).to(device)
    s1 = scores.clone().requires_grad_(True)
    (SoftTopK(K, eps, MAX_ITER, TOL)(s1) * w).sum().backward()
    s2 = scores.clone().double().requires_grad_(True)
    (reference_soft_topk(s2, K, eps) * w.double()).sum().backward()
    g1, g2 = s1.grad.masked_fill(mask, 0).double(), s2.grad.masked_fill(mask, 0)
    rel = ((g1 - g2).norm() / g2.norm()).item()
    cos = torch.nn.functional.cosine_similarity(g1.flatten(), g2.flatten(), 0).item()
    report(f'[{device} eps={eps}] 4c grad matches float64 unrolled-autograd reference',
           rel < 1e-2, f'rel.err={rel:.2e}, cosine={cos:.6f}')


def edge_cases(device):
    # 10a. fewer unmasked items than K -> explicit ValueError (no silent K reduction)
    scores, _ = make_scores(device, mask_counts=[0, N - 30])
    try:
        SoftTopK(K, epsilon=0.01)(scores)
        report(f'[{device}] 10a row with 30 < K unmasked raises ValueError', False, 'no error raised')
    except ValueError as e:
        report(f'[{device}] 10a row with 30 < K unmasked raises ValueError', 'rows [1]' in str(e),
               f'ValueError: {e}')
    # 10b. exactly K eligible items: hard selection, masked exactly 0, zero grads
    scores, mask = make_scores(device, mask_counts=[N - K])
    s = scores.clone().requires_grad_(True)
    A = SoftTopK(K, epsilon=0.01)(s)
    (A * torch.randn_like(A)).sum().backward()
    unm_mass = A[0][~mask[0]].sum().item()
    ok = (unm_mass == K and A[0][mask[0]].abs().max().item() == 0.0
          and bool((A[0][~mask[0]] == 1).all()) and bool(torch.isfinite(s.grad).all()))
    report(f'[{device}] 10b row with exactly K eligible items', ok,
           f'mass on eligible={unm_mass:.4f}, max masked={A[0][mask[0]].abs().max().item():.1e}, '
           f'all eligible == 1: {bool((A[0][~mask[0]] == 1).all())}, '
           f'grads finite={bool(torch.isfinite(s.grad).all())}, max|grad|={s.grad.abs().max().item():.1e}')

    # 10c. near-degenerate rows (K+1, K+2 eligible) at all supported eps
    for eps in EPSILONS:
        scores, mask = make_scores(device, mask_counts=[N - K - 1, N - K - 2])
        w = torch.randn(scores.shape, generator=torch.Generator().manual_seed(8)).to(device)
        s = scores.clone().requires_grad_(True)
        op = SoftTopK(K, epsilon=eps, max_iter=MAX_ITER, tol=TOL)
        A = op(s)
        (A * w).sum().backward()
        s2 = scores.clone().double().requires_grad_(True)
        A2 = reference_soft_topk(s2, K, eps)
        (A2 * w.double()).sum().backward()
        g1, g2 = s.grad.masked_fill(mask, 0).double(), s2.grad.masked_fill(mask, 0)
        rel = ((g1 - g2).norm() / g2.norm().clamp_min(1e-30)).item()
        fwd = (A.double() - A2).abs().max().item()
        finite = bool(torch.isfinite(A).all()) and bool(torch.isfinite(s.grad).all())
        report(f'[{device} eps={eps}] 10c near-degenerate rows (K+1, K+2 eligible)',
               finite and fwd < 1e-3 and rel < 1e-2 and A[mask].abs().max().item() == 0.0,
               f'finite={finite}, max|A-ref|={fwd:.1e}, grad rel.err vs ref={rel:.1e}, '
               f'max masked={A[mask].abs().max().item():.1e}, row sums={[round(v, 4) for v in A.sum(1).tolist()]}, '
               f"iterations={op.last_stats['n_iter']}, marginal err={op.last_stats['marginal_error']:.1e}")

    # 10d. mixed batch: full row + regular rows; regular rows unaffected by the full row
    scores, mask = make_scores(device, mask_counts=[N - K, 0, 300, 1200])
    s = scores.clone().requires_grad_(True)
    A = SoftTopK(K, epsilon=0.01)(s)
    (A * torch.randn_like(A)).sum().backward()
    A_alone = SoftTopK(K, epsilon=0.01)(scores[1:])
    diff = (A[1:] - A_alone).abs().max().item()
    ok = (diff == 0.0 and bool((A[0][~mask[0]] == 1).all()) and A[mask].abs().max().item() == 0.0
          and bool(torch.isfinite(s.grad).all()) and s.grad[mask].abs().max().item() == 0.0)
    report(f'[{device}] 10d mixed batch (exactly-K row + regular rows)', ok,
           f'regular rows vs computed alone max|diff|={diff:.1e}, full row hard={bool((A[0][~mask[0]] == 1).all())}, '
           f'max masked weight={A[mask].abs().max().item():.1e}, masked grad max={s.grad[mask].abs().max().item():.1e}')

    # 11b. hitting the iteration cap raises a RuntimeWarning and flags converged=False
    import warnings
    scores, _ = make_scores(device, mask_counts=[N - K - 1])
    op = SoftTopK(K, epsilon=0.01, max_iter=20, tol=TOL)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        op(scores)
    warned = any(issubclass(c.category, RuntimeWarning) and 'did not converge' in str(c.message) for c in caught)
    report(f'[{device}] 11b non-convergence (cap=20) warns', warned and not op.last_stats['converged'],
           f"warning raised={warned}, converged={op.last_stats['converged']}, "
           f"error={op.last_stats['marginal_error']:.1e}")

    # all scores tied
    s = torch.zeros(2, N, device=device, requires_grad=True)
    A = SoftTopK(K, epsilon=0.01)(s)
    (A * torch.randn_like(A)).sum().backward()
    ok = bool(torch.isfinite(A).all()) and bool(torch.isfinite(s.grad).all())
    report(f'[{device}] edge: all scores tied', ok,
           f'A min/max={A.min().item():.4f}/{A.max().item():.4f} (uniform K/N={K / N:.4f})')


def main():
    torch.manual_seed(0)
    devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
    print(f'torch {torch.__version__}; devices: {devices}; B={B}, N={N}, K={K}, max_iter={MAX_ITER}\n')
    if 'cuda' not in devices:
        report('7 CUDA tests', True, 'SKIP: torch.cuda.is_available() is False', info=True)
    for dev in devices:
        for eps in EPSILONS:
            run_config(dev, eps)
            fd_check(dev, eps)
            reference_check(dev, eps)
            print()
        global STRESS
        STRESS = True                       # eps=0.001: stress test, not supported
        run_config(dev, 0.001, tag=' (stress)')
        STRESS = False
        print()
        edge_cases(dev)
        print()
    if len(devices) == 2:   # 7. CPU/CUDA consistency
        sc, _ = make_scores('cpu')
        a_cpu = SoftTopK(K, 0.01)(sc)
        a_gpu = SoftTopK(K, 0.01)(sc.cuda()).cpu()
        diff = (a_cpu - a_gpu).abs().max().item()
        report('7 CPU vs CUDA outputs agree', diff < 1e-4, f'max|diff|={diff:.2e}')

    n_fail = sum(1 for _, st, _ in results if st == 'FAIL')
    n_pass = sum(1 for _, st, _ in results if st == 'PASS')
    n_info = sum(1 for _, st_, _ in results if st_ == 'INFO')
    sp = sum(1 for _, st_, _ in results if st_ == 'STRESS-PASS')
    sf = sum(1 for _, st_, _ in results if st_ == 'STRESS-FAIL')
    print(f'\nSummary (supported settings eps in {EPSILONS}): {n_pass} PASS, {n_fail} FAIL, {n_info} INFO')
    print(f'Stress test (eps=0.001, unsupported, not counted): {sp} PASS, {sf} FAIL')
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
