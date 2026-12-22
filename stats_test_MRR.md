# MRR on test (n = 626 queries), reference: `S3_System2`

| System | Mean | 95% CI | Diff vs ref | 95% CI of diff | p (Holm) |
|---|---|---|---|---|---|
| S3_+distinguished | 0.613 | [0.581, 0.645] | +0.000 | [+0.000, +0.000] | 0.0005 * |
| S3_+followed | 0.613 | [0.581, 0.645] | +0.000 | [+0.000, +0.000] | 1.0000 |
| S3_System2 | 0.613 | [0.581, 0.645] | (reference) | |  |
| S3_full | 0.610 | [0.578, 0.643] | -0.003 | [-0.007, +0.000] | 0.7455 |
| S3_+overruled | 0.610 | [0.578, 0.643] | -0.003 | [-0.007, +0.000] | 0.7455 |
| S3_oracle_filter | 0.610 | [0.578, 0.643] | -0.003 | [-0.007, +0.000] | 0.7455 |

* = significant at 0.05 after Holm correction (paired randomization test, 10000 sign flips; CIs from 10000 paired bootstrap resamples).
