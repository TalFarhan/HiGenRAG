# hotpotqa: all eval cells on the first 500 claims

- every cell is cut to the same first 500 claims of the checkpoint claim order
- `n_full` = fewest claims any of the method's cells was originally evaluated on
- tests: paired randomization on reciprocal rank, McNemar on Hit@3; `*` = p < 0.05

## Hit@3 / MRR

| method | dense_only | hybrid | queries_only | dense_fusion | n_full |
|---|---|---|---|---|---|
| `fixed_token` | 0.918 / 0.869 | 0.900 / 0.778 | 0.034 / 0.019 | 0.286 / 0.193 | 7405 |
| `llm_chunks` | 0.862 / 0.813 | 0.862 / 0.762 | 0.022 / 0.011 | 0.254 / 0.153 | 7405 |
| `multi` | 0.868 / 0.816 | 0.860 / 0.777 | 0.014 / 0.008 | 0.306 / 0.199 | 7405 |
| `multi_forced` | 0.868 / 0.816 | 0.862 / 0.784 | 0.028 / 0.019 | 0.328 / 0.218 | 7405 |
| `local_multi` | 0.872 / 0.819 | 0.872 / 0.789 | 0.034 / 0.018 | 0.270 / 0.171 | 7405 |
| `local_multi_forced` | 0.872 / 0.819 | 0.872 / 0.791 | 0.012 / 0.006 | 0.356 / 0.223 | 7405 |
| `entities` | 0.868 / 0.816 | 0.862 / 0.776 | 0.044 / 0.028 | 0.240 / 0.171 | 500 |

## Paired comparisons (b - a)

| a | b | mode | dHit@3 | p McNemar | dMRR | 95% CI | p rand |
|---|---|---|---|---|---|---|---|
| `fixed_token` | `llm_chunks` | dense_only | -0.056* | 0.0002 | -0.057* | [-0.083, -0.031] | 0.0001 |
| `fixed_token` | `llm_chunks` | hybrid | -0.038* | 0.0204 | -0.015 | [-0.050, +0.020] | 0.3973 |
| `fixed_token` | `llm_chunks` | queries_only | -0.012 | 0.3075 | -0.007 | [-0.019, +0.004] | 0.2446 |
| `fixed_token` | `llm_chunks` | dense_fusion | -0.032 | 0.1949 | -0.040* | [-0.072, -0.008] | 0.0179 |
| `fixed_token` | `multi` | dense_only | -0.050* | 0.0031 | -0.053* | [-0.085, -0.022] | 0.0006 |
| `fixed_token` | `multi` | hybrid | -0.040* | 0.0245 | -0.001 | [-0.036, +0.035] | 0.9852 |
| `fixed_token` | `multi` | queries_only | -0.020 | 0.0525 | -0.011 | [-0.023, +0.001] | 0.0849 |
| `fixed_token` | `multi` | dense_fusion | +0.020 | 0.4796 | +0.006 | [-0.031, +0.044] | 0.7460 |
| `fixed_token` | `multi_forced` | dense_only | -0.050* | 0.0031 | -0.053* | [-0.085, -0.022] | 0.0006 |
| `fixed_token` | `multi_forced` | hybrid | -0.038* | 0.0319 | +0.006 | [-0.029, +0.041] | 0.7339 |
| `fixed_token` | `multi_forced` | queries_only | -0.006 | 0.7111 | +0.000 | [-0.014, +0.015] | 1.0000 |
| `fixed_token` | `multi_forced` | dense_fusion | +0.042 | 0.1281 | +0.026 | [-0.013, +0.064] | 0.2006 |
| `fixed_token` | `local_multi` | dense_only | -0.046* | 0.0044 | -0.050* | [-0.078, -0.022] | 0.0005 |
| `fixed_token` | `local_multi` | hybrid | -0.028 | 0.1089 | +0.011 | [-0.024, +0.045] | 0.5514 |
| `fixed_token` | `local_multi` | queries_only | +0.000 | 1.0000 | -0.000 | [-0.012, +0.012] | 1.0000 |
| `fixed_token` | `local_multi` | dense_fusion | -0.016 | 0.5801 | -0.021 | [-0.059, +0.015] | 0.2668 |
| `fixed_token` | `local_multi_forced` | dense_only | -0.046* | 0.0044 | -0.050* | [-0.078, -0.022] | 0.0005 |
| `fixed_token` | `local_multi_forced` | hybrid | -0.028 | 0.1089 | +0.013 | [-0.022, +0.047] | 0.4629 |
| `fixed_token` | `local_multi_forced` | queries_only | -0.022* | 0.0266 | -0.012* | [-0.024, -0.002] | 0.0274 |
| `fixed_token` | `local_multi_forced` | dense_fusion | +0.070* | 0.0108 | +0.030 | [-0.007, +0.067] | 0.1269 |
| `fixed_token` | `entities` | dense_only | -0.050* | 0.0031 | -0.053* | [-0.085, -0.022] | 0.0006 |
| `fixed_token` | `entities` | hybrid | -0.038* | 0.0344 | -0.002 | [-0.037, +0.034] | 0.9370 |
| `fixed_token` | `entities` | queries_only | +0.010 | 0.4996 | +0.010 | [-0.006, +0.025] | 0.2357 |
| `fixed_token` | `entities` | dense_fusion | -0.046 | 0.0845 | -0.021 | [-0.059, +0.018] | 0.2839 |
| `multi` | `multi_forced` | dense_only | +0.000 | 1.0000 | +0.000 | [+0.000, +0.000] | 1.0000 |
| `multi` | `multi_forced` | hybrid | +0.002 | 1.0000 | +0.007 | [-0.002, +0.017] | 0.1691 |
| `multi` | `multi_forced` | queries_only | +0.014 | 0.1435 | +0.011 | [-0.001, +0.024] | 0.0915 |
| `multi` | `multi_forced` | dense_fusion | +0.022 | 0.4127 | +0.019 | [-0.017, +0.054] | 0.2912 |
| `local_multi` | `local_multi_forced` | dense_only | +0.000 | 1.0000 | +0.000 | [+0.000, +0.000] | 1.0000 |
| `local_multi` | `local_multi_forced` | hybrid | +0.000 | 1.0000 | +0.002 | [-0.007, +0.012] | 0.6797 |
| `local_multi` | `local_multi_forced` | queries_only | -0.022* | 0.0127 | -0.012* | [-0.023, -0.003] | 0.0157 |
| `local_multi` | `local_multi_forced` | dense_fusion | +0.086* | 0.0008 | +0.052* | [+0.018, +0.085] | 0.0037 |
| `multi` | `local_multi` | dense_only | +0.004 | 0.8746 | +0.003 | [-0.020, +0.026] | 0.8017 |
| `multi` | `local_multi` | hybrid | +0.012 | 0.4408 | +0.012 | [-0.015, +0.038] | 0.4100 |
| `multi` | `local_multi` | queries_only | +0.020* | 0.0213 | +0.010 | [+0.000, +0.021] | 0.0618 |
| `multi` | `local_multi` | dense_fusion | -0.036 | 0.1417 | -0.028 | [-0.062, +0.005] | 0.1143 |
| `multi_forced` | `local_multi_forced` | dense_only | +0.004 | 0.8746 | +0.003 | [-0.020, +0.026] | 0.8017 |
| `multi_forced` | `local_multi_forced` | hybrid | +0.010 | 0.5424 | +0.007 | [-0.020, +0.034] | 0.6328 |
| `multi_forced` | `local_multi_forced` | queries_only | -0.016 | 0.0963 | -0.013* | [-0.025, -0.001] | 0.0456 |
| `multi_forced` | `local_multi_forced` | dense_fusion | +0.028 | 0.3130 | +0.005 | [-0.033, +0.042] | 0.8235 |
| `multi` | `entities` | dense_only | +0.000 | 1.0000 | +0.000 | [+0.000, +0.000] | 1.0000 |
| `multi` | `entities` | hybrid | +0.002 | 1.0000 | -0.001 | [-0.008, +0.006] | 0.9072 |
| `multi` | `entities` | queries_only | +0.030* | 0.0026 | +0.020* | [+0.007, +0.034] | 0.0037 |
| `multi` | `entities` | dense_fusion | -0.066* | 0.0053 | -0.028 | [-0.061, +0.007] | 0.1207 |
