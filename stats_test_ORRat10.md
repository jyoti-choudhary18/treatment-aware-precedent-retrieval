# ORR@10 on test (n = 626 queries), reference: `S3_System2`

| System | Mean | 95% CI | Diff vs ref | 95% CI of diff | p (Holm) |
|---|---|---|---|---|---|
| S3_+distinguished | 0.011 | [0.008, 0.014] | +0.000 | [+0.000, +0.000] | 1.0000 |
| S3_+followed | 0.011 | [0.008, 0.014] | +0.000 | [+0.000, +0.000] | 1.0000 |
| S3_System2 | 0.011 | [0.008, 0.014] | (reference) | |  |
| S3_+overruled | 0.000 | [0.000, 0.000] | -0.011 | [-0.014, -0.008] | 0.0005 * |
| S3_full | 0.000 | [0.000, 0.000] | -0.011 | [-0.014, -0.008] | 0.0005 * |
| S3_oracle_filter | 0.000 | [0.000, 0.000] | -0.011 | [-0.014, -0.008] | 0.0005 * |

* = significant at 0.05 after Holm correction (paired randomization test, 10000 sign flips; CIs from 10000 paired bootstrap resamples).
