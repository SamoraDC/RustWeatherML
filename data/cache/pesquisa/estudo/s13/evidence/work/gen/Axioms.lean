import Draft.EvidenceLimits
#print axioms Evidence.lowerBound_valid
#print axioms Evidence.promotion_rarely_wrong
#print axioms Evidence.false_promotion
#print axioms Evidence.days_chosen_in_advance
#print axioms Evidence.lowerBoundIssued_zero
#print axioms Evidence.lowerBound_valid_issued
#print axioms Exact.solve_correct
#print axioms Exact.le_levelPrice
#print axioms Exact.certifiedGain_le
#print axioms Exact.certifiedGainIssued_le
#print axioms Exact.certifiedGain_valid
#print axioms Exact.certifiedGainIssued_valid
#print axioms EvidenceLimits.at_issue_reading_is_false
#print axioms EvidenceLimits.start_chosen_afterwards
#print axioms EvidenceLimits.large_losses_are_hidden
#print axioms EvidenceLimits.sign_can_flip
#check @Evidence.lowerBound_valid_issued
#check @Exact.certifiedGainIssued_valid
-- the statements of the second auditor follow from the new ones as they are
open MeasureTheory Finset in
example {Ω : Type*} {m0 : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ] (ℱ : Filtration ℕ m0) {X : ℕ → Ω → ℝ} (d : ℕ)
    (hX : ∀ i, StronglyMeasurable[ℱ (i + 1)] (X i)) (hb : ∀ i ω, |X i ω| ≤ 1) {l : ℝ} (hl0 : 0 < l) (hl1 : l < 1) {α : ℝ} (hα : 0 < α) :
    μ {ω : Ω | ∃ t, ∑ i ∈ range t, (μ[X i | ℱ (i - d)]) ω ≤
      ∑ i ∈ range t, X i ω - ((d + 1) * Real.log ((d + 1) / α) + Evidence.price l * ∑ i ∈ range t, X i ω ^ 2) / l} ≤ ENNReal.ofReal α :=
  Evidence.lowerBound_valid_issued ℱ d hX hb hl0 hl1 hα
-- the day counts written in the comments: a model that wins one full unit every day
open Exact in
def perfect (n : ℕ) : List (List CaseZ) := List.replicate n [⟨0, 100, 100⟩]
#eval show IO Unit from do
  IO.println s!"certifiedGain after 9 and 10 perfect days: {Exact.certifiedGain 100 (perfect 9)} {Exact.certifiedGain 100 (perfect 10)}"
  for (d, n) in ([(0, 10), (1, 25), (2, 41), (3, 58)] : List (Fin 4 × ℕ)) do
    IO.println s!"d = {d}: {decide (Exact.certifiedGainIssued d 100 (perfect (n - 1)) < 0)} {decide (0 < Exact.certifiedGainIssued d 100 (perfect n))}"
