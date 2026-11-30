# RSI_L_TSC 模拟验证

数据类型为 `synthetic`。留出 sim-center-1，48 例，其中 CIN2+ 16 例。种子 17，预算 4。

| 方法 | 敏感度 | 特异度 | 平均调用 |
| --- | ---: | ---: | ---: |
| `all_evidence` | 68.75% | 90.62% | 15.812 |
| `dime_grouped` | 37.50% | 87.50% | 4.000 |
| `fixed_order` | 62.50% | 81.25% | 4.000 |
| `greedy` | 37.50% | 87.50% | 3.771 |
| `initial_only` | 37.50% | 87.50% | 0.000 |
| `ppo_errors` | 43.75% | 84.38% | 1.708 |
| `ppo_once` | 68.75% | 62.50% | 3.125 |
| `ppo_recoverable` | 68.75% | 71.88% | 3.958 |
| `ppo_recoverable_preference` | 68.75% | 81.25% | 3.646 |
| `ppo_uniform` | 81.25% | 56.25% | 2.021 |
| `random_order` | 68.75% | 78.12% | 4.000 |

## 同病例配对差与 95% CI

| 参照 | 指标 | 差值 | 95% CI |
| --- | --- | ---: | --- |
| `ppo_uniform` | sensitivity | -0.1250 | [-0.3125, +0.0000] |
| `ppo_uniform` | specificity | +0.2500 | [+0.0625, +0.4227] |
| `ppo_uniform` | mean_calls | +1.6250 | [+1.4266, +1.8125] |
| `ppo_once` | sensitivity | +0.0000 | [-0.1578, +0.1250] |
| `ppo_once` | specificity | +0.1875 | [+0.0625, +0.3438] |
| `ppo_once` | mean_calls | +0.5208 | [+0.3016, +0.6984] |
| `ppo_errors` | sensitivity | +0.2500 | [-0.0625, +0.5625] |
| `ppo_errors` | specificity | -0.0312 | [-0.1250, +0.0789] |
| `ppo_errors` | mean_calls | +1.9375 | [+1.7599, +2.1458] |
| `ppo_recoverable` | sensitivity | +0.0000 | [-0.1250, +0.1578] |
| `ppo_recoverable` | specificity | +0.0938 | [-0.0312, +0.2352] |
| `ppo_recoverable` | mean_calls | -0.3125 | [-0.4583, -0.1766] |

## 偏好更新

| 轮次 | 样本数 | 额外梯度步 | 更新前平均对数赔率 | 更新后平均对数赔率 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 1 | -0.08841991424560547 | -0.07761979103088379 |
| 2 | 17 | 1 | -0.21794898808002472 | -0.21469160914421082 |
| 3 | 9 | 1 | -0.18749788403511047 | -0.17776471376419067 |

原始输出位于 `runs/synthetic-0001`。复跑时改用新的 `--out` 路径。

`.venv/bin/python -m rsi_tsc.benchmark --data research/data/demo.jsonl --config configs/pilot.json --out runs/synthetic-0001 --holdout sim-center-1 --budgets 4 --seeds 17 --rounds 3 --bootstrap 100`

状态为 `needs_data`。真实数据选优和独立外部验证待提供合规的队列特征。
