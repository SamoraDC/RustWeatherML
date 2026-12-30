# Note III · 2026-12-29 UTC · Anticipating the cost of overconfidence

## Question

What would a warning have to predict to justify widening an interval without shifting its center? Under the working Gaussian distribution of the delayed reference forecast, derive a bound that can rule out an excessive intervention before the observation arrives. The question concerns the CRPS cost for a single case. Make no claims of improvement in MAE, event probability, the historically calibrated interval, or out-of-sample coverage.

## Mathematical setup

Keep the median m fixed and compare positive standard deviations s and t, where t ≥ s. Write e = y − m and

    U(e,s) = 1/√π − 2 exp(−(e/s)²/2)/√(2π).

For the Gaussian CRPS S, the gain G = S(e,s) − S(e,t) satisfies the two supporting inequalities in NormalRisk. The mathematical hypothesis is

    (t − s) U(e,t) ≤ G ≤ (t − s) U(e,s).

U is unobservable at issuance. It is a bounded training label that can be computed after the reading arrives. The maximum loss (√2 − 1)(t − s)/√π is independent of the reading. The bound is attained at y = m. Widening the interval alone leaves the center and MAE unchanged. This tests probabilistic robustness. Reducing MAE would require a different mechanism and a different question.

## Verification on synthetic cases only

1. Use Lean and the local result on supporting planes. Verify the Gaussian constant, the threshold for a change of sign, and the bound on deterioration. Verify the weighted mean with fixed weights and identify which terms depend on future information. Never use a target's own U value to guide its forecast.
2. Implement the analytic calculation in Rust with the standard library. Test standardized residuals of both signs, zero, the threshold, small deviations around it, and tails out to 50 standard deviations. Cross spreads of 0.2, 0.5, 1, 2, and 10 degrees with relative increases of 0, 1%, 10%, 25%, 100%, and 300%. Include tests for nonfinite values, nonpositive scales, narrowing outside the contract, insufficient cost tolerance, and the adverse case at the center.
3. In Python, compare the score with the closed form using erf and check it by directly integrating the score difference numerically on a synthetic subgrid. Allow a maximum error of 10⁻⁸ °C. In the example implementation, use a conservative rational constant of 0.234 to enforce the cost limit. The proof over the reals does not certify every machine rounding operation.
4. Freeze the records and preserve failures. The results of 51y stand. Do not train, take additional measurements, draw samples, or search for parameters using any weather dates. Neither deployment of the intervention nor access to the confirmation set has been approved.
