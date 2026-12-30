# Amendment 51x · 2026-12-29 UTC · Can the numerical stopping point decide the test?

## Timing and scope

The H48 results, H51 weights, and training cost are available. Regeneration ahead of H51 evaluation forecasts is underway. No H51 weather score has been computed for the 126 days. This additional diagnostic introduces no new models or architecture changes. Do not reoptimize profiles, compute alternative forecasts, select subsets, or retest on reserved data. Calculate with evaluation losses only after both verdicts are recorded and the planned analyses are complete.

## Question

Could the exact optimum **of the already fixed training problem** achieve a 0.50% reduction in CRPS relative to H48 with nominal delay if the 512 iterations fall short? Conversely, if the reduction on the test exceeds 0.50%, would the margin guarantee that condition at every admissible optimum? Consider only the CRPS magnitude condition. The candidate, the 40-item rule, and the ban on refitting remain in force. Keep all other reasons for rejection separate.

## Proposed bound

Use the same shifts at the 19 internal boundaries as in [51n](optimizer.md). Let A denote the fitted profiles, B the training optimum, and d = A − B in this representation. Let T be the penalized training loss and E the mean of the city-level ratios of model CRPS to reference CRPS. Denote their gradients at the current point by g and h and their quadratic parts by Q and R, respectively. Q includes the original penalty and R excludes it. Retain all leads and cities, the same mask, and the same CRPS definition. The improvement in percentage points over the stopped estimator is 100 times the difference E(A) − E(B).

Optimality and the recorded training gap imply 2 dᵀ Q d ≤ gᵀd ≤ δ. For each sign s in {+1, −1}, positive λ, and nonnegative μ, add the slacks λ(gᵀd − 2 dᵀQd) and μ(δ − gᵀd) to s(E(A) − E(B)). Thus, if M = 2λQ + sR is positive definite, then

    s (E(A) − E(B)) ≤ μδ + [s h + (λ − μ) g]ᵀ M⁻¹ [s h + (λ − μ) g] / 4.

Use λ in {2ᵏ, integer k from −6 to 8}. Discard a sign and λ pair when the factorization fails the numerical positivity check. For M = LLᵀ, u = L⁻¹(s h + λg), v = L⁻¹g, choose μ = max(0, (uᵀv − 2δ)/(vᵀv)), or zero if v is zero. Take the smallest valid upper bound in each direction. These simultaneous inequalities concern the same optimum and use no targets to choose forecasts. The form incorporates all evaluation correlations. Summing widths case by case would allow each hour to use a different training optimum.

## Verification and falsification

- Prove the conditional bound in Lean, including equality, the minimum over nonnegative μ, and the conclusion about the threshold. Make no claim of certified rounding in linear algebra. The Rust calculation must use only the standard library. Check the aggregate calculation with a second implementation in Python using independent matrix operations and previously audited derivative oracles. Use synthetic data, including indefinite curvature, zero gradients, and a one-dimensional problem with a known optimum. Reject incompatible data or materially nonfinite values.
- Verify that the training gradient, gap, and current gain match the recorded results and that the two programs' bounds agree within 10⁻⁶ percentage points. For numerical judgment, widen the interval by 10⁻⁶ percentage points on each side. A larger difference or the absence of a valid bound in either direction requires investigation of the implementation and preservation of the failure.
- Under these assumptions, an upper endpoint below +0.50% rules out passing the condition by completing training. A lower endpoint of at least +0.50% guarantees the numerical condition. An interval straddling the threshold is inconclusive. Always show both bounds. Also report Brazil and the three leads separately, testing for strictly positive gains in each case. Preserve the original verdict and never use one of these subsets to promote the model.
- The band deterministically bounds the effect of optimization on the same sample. It measures neither sampling uncertainty, generalization, future input updates, nor the effect of changing the loss or algorithm. Its assumptions rely on the curvature and oracle checks in [51n](optimizer.md) and [51](flux.md).
