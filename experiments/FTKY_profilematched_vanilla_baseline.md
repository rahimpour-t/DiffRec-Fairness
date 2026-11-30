# Vanilla DiffRec Baseline — FTKY Profile-Matched 5-Core

## Dataset
- Dataset: FTKY Tokyo check-ins
- Dataset variant: Profile-matched subset
- Filtering: Iterative 5-core
- Users: 500
- Items: 1,293
- Training interactions: 11,836
- Validation interactions: 1,921
- Test interactions: 3,693
- Split: Chronological 7:1:2
- Preprocessing seed: 42
- Gender metadata: 471 male, 29 female

Note: This is the profile-matched FTKY subset used for our fairness experiments. It is substantially smaller than the dataset reported in the original A2G-DiffRec paper.

## Environment
- GPU: NVIDIA Tesla T4
- PyTorch: 2.14.1+cu130
- CUDA: 13.0

## Training configuration
- Learning rate: 0.0001
- Weight decay: 0
- Batch size: 400
- Dimensions: [1000]
- Embedding size: 10
- Mean type: x0
- Diffusion steps: 100
- Noise schedule: linear-var
- Noise scale: 0.1
- Noise minimum: 0.0001
- Noise maximum: 0.02
- Reweight: True
- Sampling steps: -1 (clamped to 100 during inference)
- Top-N: [10, 20, 50, 100]
- Fairness optimization: Disabled
- Random seed: 1
- Best epoch: 15
- Early stopping epoch: 45
- Best validation Recall@20: 0.0216

## Best validation results
| Metric | @10 | @20 | @50 | @100 |
|---|---:|---:|---:|---:|
| Precision | 0.0040 | 0.0034 | 0.0034 | 0.0032 |
| Recall | 0.0125 | 0.0216 | 0.0475 | 0.0817 |
| NDCG | 0.0079 | 0.0111 | 0.0188 | 0.0273 |
| MRR | 0.0110 | 0.0128 | 0.0154 | 0.0169 |

## Best test results
| Metric | @10 | @20 | @50 | @100 |
|---|---:|---:|---:|---:|
| Precision | 0.0156 | 0.0138 | 0.0109 | 0.0091 |
| Recall | 0.0213 | 0.0378 | 0.0717 | 0.1182 |
| NDCG | 0.0212 | 0.0281 | 0.0409 | 0.0554 |
| MRR | 0.0519 | 0.0575 | 0.0629 | 0.0652 |

## Test fairness and exposure metrics
| Metric | @10 | @20 | @50 | @100 |
|---|---:|---:|---:|---:|
| APLT | 0.6678 | 0.6990 | 0.7128 | 0.7289 |
| DeltaExp | 0.1956 | 0.1575 | 0.1308 | 0.1073 |
| Item Coverage | 0.2676 | 0.3882 | 0.6025 | 0.7579 |
| Long-Tail Coverage | 0.2512 | 0.3681 | 0.5903 | 0.7469 |
| Gini | 0.9487 | 0.9162 | 0.8453 | 0.7686 |
| Entropy | 6.2561 | 7.0107 | 8.0071 | 8.6487 |

## Checkpoint and logs
- Best checkpoint: Epoch 15
- Checkpoint archived on Google Drive:
  `experiments/A2G/FTKY_profilematched_5core_vanilla_DiffRec_seed1/checkpoint/best_model_epoch15.pth`
- Training log archived on Google Drive:
  `experiments/A2G/FTKY_profilematched_5core_vanilla_DiffRec_seed1/logs/training_seed1.log`
- Checkpoint size: 29.75 MB
- Log size: 18.65 KB

## Notes
- Vanilla model; fairness optimization disabled.
- Best checkpoint selected using validation Recall@20.
- Test evaluation performed in inference-only mode.
- Test Recall@20 (0.0378) is higher than validation Recall@20 (0.0216).
- This is not an exact reproduction of the original paper's FTKY dataset.
- Checkpoint and training log are stored on Google Drive, not in Git.

## Dataset size comparison with the original paper

| Statistic | Original paper FTKY | Our profile-matched FTKY |
|---|---:|---:|
| Users | 11,485 | 500 |
| Items | 31,931 | 1,293 |
| Interactions | 618,309 | 17,450 (all splits) |

Our profile-matched dataset contains approximately **4.35% of the users** and **4.05% of the items** reported in the original paper. The total number of interactions is also substantially smaller.

This difference is primarily due to matching check-in users with the demographic profile dataset before applying 5-core filtering. Therefore, our current baseline is conducted on a smaller dataset and should not be considered an exact reproduction of the original paper's FTKY results.
