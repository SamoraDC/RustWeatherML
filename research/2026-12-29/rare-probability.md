# Amendment 51r — 2026-12-29 UTC. How much is lost when subtracting nearly equal probabilities?

This investigation concerns only the library's numerical behavior. Reading `Forecast::probability` in version 0.3.0 suggests that an extreme heat interval may receive zero probability when both CDF values round to one, even when the interval probability is representable. For very narrow intervals, the two values may also coincide near the center. This record predates the comparison grid. All weather distributions, forecasts, evaluations, thresholds, and scientific executables frozen in this round remain unchanged.

## Question and calculation

In the model over the reals, every open interval of positive width has strictly positive probability. How much remains representable in floating point? What can direct calculation of exceedance probability and interval mass recover? For the logistic pilot G with scale a and l < h,

    G(h) − G(l) = G(h) · G̅(l) · [1 − exp(−(h−l)/a)].

G̅ is the logistic survival function evaluated using the opposite argument. The identity avoids subtracting nearly equal probabilities. For a composite distribution function, each linear segment multiplies the mass by its slope. In adjacent cells, split the mass across the boundary while preserving the total. Multiple boundaries imply at least one full cell of initial probability. An upper tail can also be computed by reflecting the pilot and profiles. Serialized weights remain unchanged. Interval mass respects the slope bounds of the transformation. Prove the identity, bounds, and relevant rounding error conditions in Lean over the reals. Make no claim of a proof of the floating-point program.

## Falsification with synthetic data

1. Save the previous version. Use the same pilot and distributions, including at least the identity, opposing profiles with maximum shifts, and two alternating patterns near the limit. Check probabilities externally using the actual stored nodes and binary scale. An independent program computes the transformation in high-precision decimal arithmetic. Never use the same factorization as Rust for the oracle.
2. Cover both signs out to 700 logistic scale units and widths from 0.00000001 to 10 scale units. Require absolute probability error ≤ 10⁻¹³ and relative error ≤ 10⁻¹¹ for probabilities between 10⁻³⁰⁰ and 10⁻¹² in the tails with |z| ≥ 4. Include intervals between adjacent machine numbers and tests at nodes as separate stresses. Near nodes, enforce the absolute tolerance and require the mass to lie between 0.1 and 1.9 times the initial mass, with a multiplicative margin of 10⁻¹⁰ for accepted profiles and an additional 10⁻¹¹ for calculations when the mass is a normal floating-point number. Record relative errors, zeros, and underflows separately. Make no promise of uniform relative error at boundaries or at the limit of representation.
3. Check the upper quantile by exceedance probability down to 10⁻³⁰⁰, requiring round-trip relative error ≤ 10⁻¹¹ on the unit pilot, including the modified distributions. Reject invalid arguments. Preserve monotonicity within tolerance, coverage of extreme finite cases, symmetry, additivity, and weight compatibility with the saved version. Diagnose and record every failure. For comparison, use the original public call for interval mass and the complement of its CDF for exceedance.
4. External validation serves numerical engineering. A nonzero probability may still be meteorologically incorrect. This trial cannot turn a local forecast into a real warning.
