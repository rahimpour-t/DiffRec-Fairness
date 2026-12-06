# DiffRec-Fairness
Thesis implementation: Diffusion-based recommendation with differentiable Top-K and fairness objectives

## Layout (`DiffRec/`)
| File | Role |
|---|---|
| `main.py`, `inference.py`, `models/gaussian_diffusion.py`, `models/DNN.py` | **Vanilla DiffRec** (Wang et al., SIGIR 2023), kept unchanged as the baseline |
| `models/soft_topk.py` | Differentiable top-K via entropic OT / Sinkhorn (port of [google-research/soft_topk](https://github.com/google-research/google-research/tree/master/soft_topk), Xie et al. 2020) |
| `models/topk_diffusion.py` | `TopKFairDiffusion`: subclass of the vanilla diffusion that adds a soft top-K exposure regulariser |
| `calculate_fairness.py` | Provider (APLT, ΔExp, coverage, Gini, entropy) and consumer (ΔRecall, ΔNDCG) fairness metrics |
| `topk_main.py` | Train and evaluate vanilla (default) or SoftTopK-DiffRec (`--use_topk`) with one pipeline; writes `results/*.json` |
| `scripts/run_topk.sh`, `scripts/summarize_results.py` | Reproducible vanilla-vs-SoftTopK sweep and result table |

## Method: SoftTopK-DiffRec
A2G-DiffRec (Li et al., SIGIR 2026, arXiv:2602.14706) penalises popularity imbalance in the top-K list:
head over-exposure, tail under-exposure, and an entropy gap to a target distribution
`T = γ·H̄ + (1-γ)·Q`. Its top-K list comes from a hard `torch.topk`, so the regulariser
cannot send gradients to the denoiser.

We replace the hard top-K with the Sinkhorn soft top-K operator. For each user, the
predicted x̂₀ (history items masked) is mapped to a soft membership vector `A ∈ [0,1]^I`
with `ΣA = K`. The head/mid/tail shares `A·onehot(bin)/K` are then differentiable:

    L = L_DiffRec + λ · sg[mean L_DiffRec] · L_pop^soft

The default (`--topk_lambda_relative True`) scales λ by the stop-gradient DiffRec loss.
This makes λ comparable across datasets, because the SNR-reweighted DiffRec loss varies by orders of magnitude.
Inference is identical to vanilla DiffRec. With λ = 0 the method reproduces vanilla results exactly.

Item groups follow A2G-DiffRec and Malitesta et al. (RecSys 2025):
- Short-head items are the top 20% by training interactions; the rest are long-tail.
- Popularity bins use interaction mass: head and tail each cover 20% of interactions.

You can override the derived groups with `--item_groups_path` and `--pop_bins_path`.
For consumer fairness (e.g. gender), pass `--user_groups_path`.

## Reproduce
```bash
cd DiffRec
bash scripts/run_topk.sh ml1m 1 0      # dataset, seed, gpu
bash scripts/run_topk.sh ftky 1 0
python scripts/summarize_results.py ./results/ --k 20
```
