# Amendment 49a — 2026-12-29 UTC. Equations and audit locked before spatial training

No outcomes from the field candidate have been seen. The 2024 metadata contained 565 stations. A fixed 51 sites form the union of 16, 27, 22 and 23 sites in the four target circles. No site in the selected set was moved or lacked an annual file. 391,322 finite readings out of 446,760 possible, after the same one-way filter on two independent parses. The input SHA-256 is ae98e0f24f5a353830938faf06d0bb60e5204eefde8b594ec0f17c949579c53c. The metadata hash is 4ea6dc5bcda0e91bf11fae15e900b15c07ae7ebe8949f7644310c11a5d4464b7. Only past coverage and the fixed calendar are prerequisites. Using nearby thermometers for the test requires a real-time receipt audit later.

## Features and controls

For each direction from target toward source and each speed, a link has nearest integer delay d = round(along/speed), d ≤ 16, d ≥ h+lag. The transverse and radial weights are in Amendment 49. For the aligned time u and the available standardized changes q from at least two sources, use

    A(u) = Σ w q(u−d) / (1+Σ w)
    M(u) = Σ w / (1+Σ w)

Otherwise that path is absent. The weighted histories use local report t−1−i and A(t−1−i), i=0..11, at issue t. Weight b_i = 2^(−i/4). Omit unavailable pairs. The same links must obey the horizon-specific cutoff for future and past. Let

    g = clip[−.5,.5] Σ b_i A_i (2 q_local,i − A_i) / (1 + Σ b_i)
    u = exp(6g),  A = A(t+h),  M = M(t+h)
    D = (A−A(t−1))/2,  E = (A−M q_local,0)/2

Take D or E equal to zero if its comparison is unavailable. Use paths with A available. Average across directions for each speed using u with additional unit mass at zero. For the location use [min(A,0), max(A,0), D, E, A(h−1)/5, A max(0,2g)]. For the scale use [|A|, directional standard deviation of A, |D|, |E|]. Take the standard deviation after mixing, with the same zero mass. Concatenate speeds 12, 24, 48 to obtain x of width 18 and z of width 12. The position and scale outputs are a + b·x and s(1 + c·z) with the budgets and loss in Amendment 49.

The radial control repeats the same distance-based path in all directions so the same zero prior is used. For the scrambled geometry sort the source IDs 1000 + inventory index by the low 64 bits of multiplication by 0x9e3779b97f4a7c15, assigning the next angle in that cycle at the same physical distance. For the calendar control use t−336 in every peer query, both on the future-aligned signal and on historical alignment. In the stress remove each station without recomputing the geometry or re-estimating coefficients. A loss of the second active station can remove the entire signal. The Lean bound on a single weight applies only when both sides meet the count requirement.

## Fit and evidence

For each training block the H41 base is estimated on only earlier targets with a seven-day gap. Every station × horizon group averages its own examples before combining equally. Use linear minimizers on the nonnegative location simplex and the signed scale ball, starting at zero. Stop at 128 accepted steps or a computed gap ≤ 10⁻⁷. Trial step 4/(step+4), halve at most 48 times until the loss decreases by at least one quarter of step times gap. Keep the last iterate. A smaller gap certifies proximity in the training objective under exact gradients and support inequalities. Compare with the independent numerical calculation. No score is a generalization certificate.

For the two primary comparisons report the 95% Student interval on the 13 weekly influence values and a 4096-draw pairs bootstrap from the existing study (seed 20261229). Require positive lower limits for both, including the bootstrap. Report all weekly sign reversals descriptively under the extra symmetry assumption. For secondary absolute summaries give each station equal weight. Use the same H41 point as the common threshold for correction Brier scores. Check 100% of reported training and evaluation features using vectorized time alignment from a separate implementation, all coefficients and outputs, and the deletion keys plus a systematic sample of deletion feature scenarios. A single calendar, observation mask, fixed base and station design must be shared. The training traces support a synthetic causality test. The exact historical publication clock remains unknown.
