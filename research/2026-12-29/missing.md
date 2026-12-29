# Amendment 51q · 2026-12-29 UTC · Hours without temperature readings

## Why examine this now?

The schedule fixed before any results from the native runs contains 127,008 positions. All three input checks agree. There are [2,037 missing temperatures per lead](missing-count.md), 2,001 of them in one city. There are 679 missing readings, each shared across three leads. In São José dos Campos, this affects 667 of 3,024 hours. An analysis of observed cases drops these readings on both sides, leaving performance on that portion of the schedule unidentified.

**Question.** What range of error differences would be possible on the full schedule if missing temperatures could take any real value? This sensitivity analysis uses forecasts already fixed. The hypothetical temperatures never enter memory or training. A scenario in which the data arrived in time to change subsequent forecasts raises a different question.

The motivation comes from the treatment of incomplete information in [Horowitz and Manski](https://eml.berkeley.edu/symposia/nsf99/papers/horowitz.pdf). The original work studies randomized experiments. Here the quantity of interest is the paired advantage on a finite forecast schedule. The concentration of missing values in the archive prompted this exploratory analysis. All rules for promotion, rejection, and candidate selection remain unchanged.

## Point temperature forecasts

For forecasts aᵢ and bᵢ at the three leads and temperature z, compute

    D(z) = (1/3) Σᵢ [ |aᵢ − z| − |bᵢ − z| ].

A positive sign favors b. For a missing reading, the difference is constant to the left and right of the six points and affine between them. Its exact extremes on the real line are the minimum and maximum at the six points themselves. Each extreme is attainable. Use one temperature per station and hour, identical across leads. Allow free choices across different stations and hours. Also check the coarse bound ±mean |aᵢ − bᵢ| and require the interval with a shared reading to lie within it.

For observed hours, use the reported value. As a separate stress test, allow the joint perturbation of up to 0.5 °C from Amendment 46, using the endpoints and forecasts within the interval. For each comparison, report results by city, for Brazil, and as a mean across the 14 cities, with the same schedule at all leads. Calculate the mean absolute gain in °C over observed cases and the bounds on the mean over all hours, with and without the joint stress test. Report the implicit weight of missing observations. If any fixed forecast is missing, stop and document the obstacle without inventing a substitute.

Apply this to the 126 open days already specified. Compare H35 and H48 against V3 and J1, H48 against H35, and full H51 against delayed H48, V3, J1, and the pilot center. Use exactly the files specified in the calendar test. Also show the full 52 weeks of the historical J1 versus V3 comparison as a post hoc example. All original percentage metrics remain unchanged. Verify a Rust implementation against a second implementation in Python using slope changes or the six points, to within 10⁻⁹ °C. Check symmetry, the case with no missing data, and a case in which ignoring the shared reading artificially widens the interval. Prove in Lean why the tails require no extrapolated temperature ceiling.

## H51 distribution

For the primary H51 comparison with the usual delay, also study the absolute CRPS advantage over the full schedule. Use the delayed H48 Gaussian reference and the full H51 distribution. Sum the differences at observed hours as measured. For a missing hour, bound the mean difference across the three leads at the same z. Leave the ±0.5 °C stress test out of this calculation.

For a CRPS score S, S′(z) = 2F(z) − 1. Monotonicity of the two individual terms bounds the derivative of the difference. If the derivative of the difference over [l,r] lies in [m,M], the absolute deviation of the advantage from its linear interpolation is at most (r−l)(M−m)/4. If the derivative interval has a single sign, the extremes are at the endpoints. Otherwise, subdivide and discard only segments that cannot improve on the best attained values by more than 0.00001 °C. Use simultaneous bounds over all three leads. Retain an attainable witness on each side and an outer margin. For a tail beyond 16 Gaussian or logistic standard deviations from its respective center, bound the remaining variation in the advantage by twice the sum of the tail areas. The Gaussian contributes at most σ φ(16) to each area. For a pilot with logistic scale a and standard deviation s, density multipliers bounded by 1.9 give the bound 1.9 a exp(−16 s/a). Report numerical precision separately. There is no assumption that actual weather tails follow these laws.

First check the synthetic demonstration data using the Gaussian reference with the pilot's center and standard deviation. Select one of every 24 hours in chronological order, regardless of outcomes, and treat its reading as missing. For the weather trial, run the calculation only after verifying the original forecasts. Compare the witnesses with a second Python implementation based on integrating distribution segments or direct quadrature. Test points inside and outside the grid. Require agreement within 10⁻⁸ °C at those points and no violations of the bounds at that tolerance. Mathematical guarantees over the reals provide no formal proof of rounding behavior. If the calculation fails to meet these tolerances, record the discrepancy and withhold the diagnostic as support for the model.
