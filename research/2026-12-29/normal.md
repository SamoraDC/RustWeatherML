# Amendment 51o — 2026-12-29 UTC. Stability of Gaussian loss in the tails

## Failure hypothesis

The memory network uses Gaussian CRPS loss. During training, the cumulative distribution function is computed in single precision as 1/2 plus a series times an approximate density. In the negative tail, the two terms can nearly cancel. An approximation accurate enough in the body of the distribution may produce negative, greater-than-one, or nonmonotonic probabilities in the tails. If a probability leaves its valid range, the derivative with respect to the center may fall outside [−1,1]. Such a failure would reflect a numerical error with no meteorological meaning.

## Procedure without weather data

1. Use the Rust module as it stands before the change and an independent program using the complementary error function. Compare over −39 to 39 in steps of 0.0005, including origins, branch boundaries, symmetry, and extreme values. Count points outside [0,1] and neighboring pairs that reverse order. Measure maximum probability and derivative errors. Preserve the result even if there are no violations.
2. If a failure occurs, change only the calculation used in future network training. Use a series of positive terms for the body of the distribution and compute the far-tail probability directly with Laplace's continued fraction. See [Lee, 1992](https://www.ism.ac.jp/editsec/aism/pdf/044_1_0107.pdf). Use 64-bit arithmetic, the Rust standard library, and local routines. Verify interval propagation and the derivative bound in Lean. Isolate the training version to prevent a state saved under the previous formula from being reused as if it belonged to the new one.
3. Require zero reversals on the grid, zero invalid probabilities, symmetry within 10⁻¹⁵, and a maximum absolute probability error of 5 × 10⁻¹⁵. Up to 37 standard deviations in absolute value, require relative density error of at most 2 × 10⁻¹³. In the left tail between −37 and −2, also require positive probabilities and relative error of at most 5 × 10⁻¹³. Repeat the gradient comparison and incompatible-recipe tests. This control covers the declared grid. It cannot guarantee correctness for every representable input.

The H35, H48, and H51 training functions and weights remain frozen. The probability flux model has a logistic baseline. The Gaussian tail comparison leaves its learning rule unchanged, measures no practical effect on forecasts, and provides no grounds for revisiting the design.
