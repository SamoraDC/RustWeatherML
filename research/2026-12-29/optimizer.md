# Amendment 51n — 2026-12-29 UTC. Numerical margin in distributional forecasts

This question concerns the same model as 51, with no further iterations, parameter changes, or access to evaluation targets. The only difference under study is between the weights at which the algorithm stopped and those that would exactly minimize the same training loss. The weather comparisons in 51 remain unchanged. Any practical use of this diagnostic requires distinguishing an exact solution of the fitting problem from an accurate forecast of the world.

## Question and condition for a claim

For a forecast already computed, could completing the optimization reverse the direction of the median adjustment relative to the initial center? For what fraction of forecasts is the direction mathematically determined despite the remaining optimization error? A bound containing the center is inconclusive. Never interpret its width as a probability or remove inconclusive forecasts from evaluation.

## Proposed method to verify

Work on the J−1 internal boundaries of 51, with J=20. A zero-sum change in the mass profiles is represented exactly by the change Z in cumulative boundary shifts. The first and last exterior values are zero. Changes in the original profiles are J times the successive differences. The quadratic part of the change in penalized loss is

    Q(Z) = tr(G Z H Zᵀ) + 0.001 J tr(Z L Zᵀ).

G is the mean of xxᵀ weighted by the fitting weights and logistic scale, using the same divisor as the loss in 51. H is the matrix of integrals of products of the piecewise linear functions. L is tridiagonal with 2 on the diagonal and −1 on the adjacent diagonals. The term involving L makes the quadratic part strictly positive for nonzero Z, even with duplicate features.

If Δ is the change between the stopped solution and the optimum, and δ is the final linear oracle gap, then 2 Q(Δ) ≤ δ. Use the derivative at the exact solution in the direction back toward the current solution. The difference between the derivatives at the current solution and the optimum is exactly twice the curvature along the segment. The current point must be feasible, the oracle must yield the best linear direction, and the reference must solve the same training problem.

To avoid a dense system of order 19 K, choose a feature basis R using Jacobi rotations. Recompute A=Rᵀ G R and D=Rᵀ R from the original data. In each matrix, subtract the sum of the absolute off-diagonal entries from the diagonal in each row to obtain α and β. This gives a lower bound even when the rotations fail to diagonalize the matrix perfectly. Require positive β. For Δ=R W, the quadratic form dominates

    Σᵢ Wᵢᵀ Tᵢ Wᵢ,   Tᵢ = αᵢ H + 0.001 J βᵢ L.

Require positive pivots. Eliminate the coordinates to the left and right of each j in Tᵢ. Let vᵢⱼ be the reciprocal of the remaining curvature. For x, the absolute error in cumulative probability at node j is at most

    √[(δ/2) Σᵢ (Rᵀx)ᵢ² vᵢⱼ].

Anchor 0 and 1. Tighten the bounds using the slope interval [0.1, 1.9] in both directions along the grid. Interpolate linearly, invert the two increasing functions, and convert rank to temperature using the logistic transformation of the same initial forecast. The upper curve bounds the quantile from below. Avoid claiming that either endpoint is an attainable optimum. These intervals serve a different purpose from the inputs that witness the extremes under an input revision in Amendment 51g.

## Falsification and reporting

1. Prove the central algebraic steps in Lean and document the scope of the floating-point calculation. Reject any nonfinite numerical solution or nonpositive pivot. Keep weights and forecasts byte-for-byte identical. Make the new library function optional.
2. Check examples with a known solution, nearly singular curvature, identical features, zero inputs, new examples outside the training region, a change in scale, and a deliberately invalid control. Compare cases with and without identifying signals. A vacuous certificate that always returns the structural bounds leaves the question unanswered.
3. In Python, perform an independent calculation using symmetric diagonalization of G and dense inversion of the matrices of order 19. Check the joint system on a sample. Measure discrepancies in radii and median bounds. Require absolute or relative differences of at most 10⁻⁷ at the scale of the quantity and containment violations of at most 10⁻⁹. Report the errors. If the check fails, preserve the failure, investigate the implementation, and never cite the calculation as numerical proof.
4. Check the simulated H51 data. For the full arm of the real H51 run, freeze the forecast files first, reproduce the fit solely from training material, and reject any change in parameters or forecasts. Compute the diagnostic before joining evaluation targets. Include every issuance on the grid, separating the two delays and three leads. Report the fraction with a determined direction and the median, 95th percentile, and maximum widths of the median bounds. Include unfavorable results. Make no new architecture choices, never use the diagnostic as a forecast filter, and leave the original hypothesis closed.
