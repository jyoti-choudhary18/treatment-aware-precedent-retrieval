# nDCG@10 on test (n = 626 queries), reference: `S3_System2`

| System | Mean | 95% CI | Diff vs ref | 95% CI of diff | p (Holm) |
|---|---|---|---|---|---|
| S3_+distinguished | 0.537 | [0.509, 0.566] | +0.000 | [+0.000, +0.000] | 1.0000 |
| S3_+followed | 0.537 | [0.509, 0.566] | +0.000 | [+0.000, +0.000] | 1.0000 |
| S3_System2 | 0.537 | [0.509, 0.566] | (reference) | |  |
| S3_full | 0.533 | [0.505, 0.562] | -0.004 | [-0.008, -0.001] | 0.0440 * |
| S3_+overruled | 0.533 | [0.505, 0.562] | -0.004 | [-0.008, -0.001] | 0.0440 * |
| S3_oracle_filter | 0.533 | [0.505, 0.562] | -0.004 | [-0.008, -0.001] | 0.0440 * |

* = significant at 0.05 after Holm correction (paired randomization test, 10000 sign flips; CIs from 10000 paired bootstrap resamples).
