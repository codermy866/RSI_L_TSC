## Plan-relative evaluation

We separate a proposal generator from a plan evaluator trained on within-case utility differences. We compare absolute regression, ranking, conditional rollout and regret-weighted learning. A selective gate discounts the estimated advantage by ensemble dispersion. A second variant calibrates the maximum overstatement across an entire patient tree. A six-round update rolls out the current continuation under each forced first choice, penalizes harmful changes and missed opportunities, then independently verifies and confirms the proposed revision.
