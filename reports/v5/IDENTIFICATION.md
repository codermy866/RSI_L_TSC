# What is identifiable from service replay?

## Intervention

Let X include all pre-feedback information, the fixed prefix, its availability, the budget, remaining positions, the initial risk and the complete ordered menu. F denotes the responses actually returned by the prefix. For one patient let U_a be the realized terminal score of finishing with suffix a, including already paid costs. The response in the risk reader always comes from the recipient. A donor affects only the choice, never the terminal reader.

The estimand is the utility effect of disclosing F to a specified frozen controller. It is identifiable by computing both full suffixes for every patient under immutable archived observations, no interference, and support for each queried service. It is not a clinical intervention, a value for unobserved services, or a result about arbitrary policies. The prefix is determined before any new response. Budget and the one revision opportunity are fixed, so retrieval count and opportunity frequency cannot explain the disclosure contrast. The actual switch rate can change. An additional reassignment test holds even the realized assignment histogram fixed.

## Conditional decision value

Define m_a(X,F)=E[U_a|X,F], b_a(X)=E[U_a|X] and V=E[max_a m_a−max_a b_a]. For any deterministic maximizer b of the blind decision problem, the tower property gives

    V = E[max_a (m_a − m_b)] ≥ 0.

The integrand is nonnegative because b is feasible. Thus V vanishes exactly when a blind maximizer is conditionally optimal almost surely, allowing ties. Feedback can improve prediction of all actions through the same additive shift while V remains zero. For deployed rules π and h, with regrets defined against the respective information-specific optima,

    E[U_π−U_h] = V − Regret(π) + Regret(h).

A positive measured difference alone cannot establish positive Bayes information value if the blind rule is suboptimal. A negative difference cannot disprove it. The archive oracle maximizes realized utility after seeing the endpoint. Its expected value bounds the informed optimum from above, never from below.

## Why a residual model?

Let d be the vector U_a−U_KEEP. Write b=E[d|X] and r=E[d|X,F]−b. Under finite second moments,

    E||d−b||² − E||d−b−r||² = E||r||².

Expand the square and condition the cross term on X,F. This is a regression identity, not a guarantee about decisions. If the best action stays the same the residual can still have positive norm. The implementation learns a shrinkable correction to the blind predictor using three patient folds for nuisance predictions, then chooses its multiplier on verify and tests a single choice on confirm. Smooth L1 is a robust surrogate, not an exact conditional mean estimator. The reader is itself cross-fitted on training subjects. Overlapping nuisance folds need not provide independence. We make no double robustness claim.

## Exact relocation diagnostic

In an exact X stratum of size n, fix all outcomes and all policy choices. Let M_ij be the utility of subject i under subject j's vector of decisions, averaging the corresponding seeds together. Under a uniform permutation π, the stratum total T=Σ_i M_iπ(i) has mean Σ_ij M_ij/n. Subtract row means and column means and add the grand mean, obtaining H. Row and column centering changes T by a constant. Then

    Var(T) = Σ_ij H_ij² / (n−1),   n > 1.

Proof. Each diagonal term of E[(Σ_i H_iπ(i))²] contributes its row sum of squares divided by n. Distinct rows sample distinct columns. Their ordered cross terms sum to Σ_ij H_ij² / [n(n−1)] because the row and column sums vanish. Adding terms proves the formula. A singleton has zero variance and no observable assignment contrast. Independent permutation draws across strata add their variances. This is a conditional randomization reference, not a causal p-value or a sampling interval. A null of exchangeable assignment is stronger than zero expected gain. In particular, real choices are deterministic given F and center folds overlap in training. The implementation reports the full permutation expectation including fixed points, with 2,000 draws only for a variance check and reference tail area. A separate 64-draw primary placebo forbids fixed points within coarser age bins where possible.

Under an i.i.d. population interpretation with an independent conditional donor, the expected alignment contrast equals the sum over actions of the conditional covariances of the choice indicators and their utilities, averaged over X. This follows by subtracting the product of conditional marginals. It measures personalization at fixed action frequencies. It need not equal V. The empirical best common choice in a stratum is fitted to its own outcomes and is explicitly optimistic, especially when many strata are singletons. No policies are selected from this diagnostic.
