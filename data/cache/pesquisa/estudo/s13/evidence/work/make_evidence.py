"""Builds the new Evidence.lean from the saved original: every change is written here, so the diff can be checked."""
src=open('../before/Evidence.lean',encoding='utf-8').read()
def sub(a,b,n=1):
    global src
    assert src.count(a)==n,(src.count(a),a[:80])
    src=src.replace(a,b)
sub('''Two models forecast the same cases every day. This file turns the daily scores into a guaranteed lower bound for the
true advantage of the new model. Nothing is assumed about the weather, about independence between days or cities, or
about how many times the scoreboard is looked at: the bound holds at all times at once.

"True advantage of day `i`" means the gain expected from everything known before the observations of that day
(`μ[X i | ℱ i]`): it is what remains after removing luck.
-/''','''Two models forecast the same cases every day. The score of a day (`gain`) says how much smaller the error of the new
model was. This file turns the daily scores into a lower bound for the total true advantage of the new model, with a
chance of error `α`. Nothing is assumed about the weather, about independence between days or cities, or about how many
times the scoreboard is looked at: the bound holds at all times at once.

**True advantage.** The true advantage of day `i` is the gain expected on the eve of that day, from everything known
before its observations (`μ[X i | ℱ i]`). When the forecasts were issued `d` days before, it includes news that came
after they were issued. For the gain expected when they were issued (`μ[X i | ℱ (i - d)]`) there is a smaller bound, the
one of `lowerBound_valid_issued`.

**Fixed in advance.** Before the first observation one must fix the first day, the two systems, the rule that says which
cases count, `c`, the bet `l` and the level `α`. Another comparison, or a new start, needs its own share of `α`. Whether
a day counts may still be decided on its eve (`days_chosen_in_advance`).

The bound speaks about the days already scored. It does not say that the advantage will last. `EvidenceLimits.lean`
proves with examples that some tempting readings of the bound are false.
-/''')
sub('''/-- Mean disagreement between the two models on one day. It is known before the observations. -/''',
'''/-- Mean disagreement between the two models on one day. When cases without a reading are left out of the list, it is
not known before the observations. No theorem in this file needs it to be known. -/''')
sub('''/-- Mean reduction of the absolute error on one day, in units of `c` degrees
(of the disagreement itself on the rare days when the two models disagree by more than `c`). -/''',
'''/-- Mean reduction of the absolute error on one day. One unit is `c` degrees, or the mean disagreement itself on a day
when that is more than `c`. A day without cases scores 0. -/''')
sub('''/-- Guaranteed total advantage after `t` days, at error level `α`. -/''',
'''/-- Lower bound for the total true advantage after `t` days, at error level `α`. -/''')
sub('''/-- **Guaranteed advantage.** With probability at least `1 - α`, the true total advantage is above the bound at every
time `t` simultaneously. -/''',
'''/-- **Guaranteed advantage.** With probability at least `1 - α`, the total true advantage is above the bound at every
time `t` simultaneously. The score `X i` must be final before the observations of day `i + 1`: use the same 24 hours for
every city, not local days. -/''')
sub('''/-- **False promotion is rare.** If the new model were never truly better so far, the bound would become positive, now
or on any later day, with probability at most `α`. -/''',
'''/-- **A promotion is rarely wrong.** The chance that the bound is ever zero or more at a moment when the total true
advantage is zero or less is at most `α`. Nothing is assumed about the new model: it may have been better at first and
worse later. This is about the total so far, not about today. -/
theorem promotion_rarely_wrong [IsProbabilityMeasure μ] (ℱ : Filtration ℕ m0) {X : ℕ → Ω → ℝ}
    (hX : ∀ i, StronglyMeasurable[ℱ (i + 1)] (X i)) (hb : ∀ i ω, |X i ω| ≤ 1)
    {l : ℝ} (hl0 : 0 < l) (hl1 : l < 1) {α : ℝ} (hα : 0 < α) :
    μ {ω | ∃ t, ∑ i ∈ range t, (μ[X i | ℱ i]) ω ≤ 0 ∧ 0 ≤ lowerBound l α (fun i => X i ω) t} ≤ ENNReal.ofReal α := by
  refine (measure_mono ?_).trans (lowerBound_valid ℱ hX hb hl0 hl1 hα)
  rintro ω ⟨t, hadv, hbound⟩
  exact ⟨t, hadv.trans hbound⟩

/-- **False promotion is rare.** If the total true advantage is never above zero, the bound ever reaches zero with
probability at most `α`. A model that was better for a while is outside this theorem: see `promotion_rarely_wrong`. -/''')
sub('''  filter_upwards [ae_all_iff.2 hnull] with ω hω ⟨t, ht⟩
  exact ⟨t, (hω t).trans ht⟩

end Evidence
''','''  filter_upwards [ae_all_iff.2 hnull] with ω hω ⟨t, ht⟩
  exact ⟨t, (hω t).trans ht⟩

/-- A day may be left out if that is decided on its eve: `A i` is the event that day `i` counts. The bound then speaks
about the days that count. -/
theorem days_chosen_in_advance [IsProbabilityMeasure μ] (ℱ : Filtration ℕ m0) {X : ℕ → Ω → ℝ}
    (hX : ∀ i, StronglyMeasurable[ℱ (i + 1)] (X i)) (hb : ∀ i ω, |X i ω| ≤ 1)
    {A : ℕ → Set Ω} (hA : ∀ i, MeasurableSet[ℱ i] (A i))
    {l : ℝ} (hl0 : 0 < l) (hl1 : l < 1) {α : ℝ} (hα : 0 < α) :
    μ {ω | ∃ t, ∑ i ∈ range t, (A i).indicator (μ[X i | ℱ i]) ω ≤
      lowerBound l α (fun i => (A i).indicator (X i) ω) t} ≤ ENNReal.ofReal α := by
  have hint : ∀ i, Integrable (X i) μ := fun i =>
    .of_bound ((hX i).mono (ℱ.le _)).aestronglyMeasurable 1 (ae_of_all _ (hb i))
  refine (measure_mono_ae ?_).trans (lowerBound_valid ℱ (X := fun i => (A i).indicator (X i))
    (fun i => (hX i).indicator (ℱ.mono i.le_succ _ (hA i))) (fun i ω => ?_) hl0 hl1 hα)
  · filter_upwards [ae_all_iff.2 fun i => condExp_indicator (hint i) (hA i)] with ω hω ⟨t, ht⟩
    exact ⟨t, by simpa only [hω] using ht⟩
  · by_cases h : ω ∈ A i <;> simp [h, hb i ω]

/-- The same bound for forecasts issued up to `d` days before the day they are judged on: the level `α` costs more. -/
noncomputable def lowerBoundIssued (d : ℕ) (l α : ℝ) (x : ℕ → ℝ) (t : ℕ) : ℝ :=
  ∑ i ∈ range t, x i - ((d + 1) * Real.log ((d + 1) / α) + price l * ∑ i ∈ range t, x i ^ 2) / l

/-- With `d = 0` it is `lowerBound`. -/
lemma lowerBoundIssued_zero : lowerBoundIssued 0 = lowerBound := by
  ext
  simp [lowerBoundIssued, lowerBound]

/-- Auxiliary: the days before `t` split into `d + 1` groups. Group `j` has the days `j`, `j + (d + 1)`,
`j + 2 * (d + 1)`, ... -/
lemma sum_groups (d t : ℕ) (f : ℕ → ℝ) :
    ∑ j ∈ range (d + 1), ∑ k ∈ range ((t + d - j) / (d + 1)), f ((d + 1) * k + j) = ∑ i ∈ range t, f i := by
  have hlt : ∀ j k, j < d + 1 → (k < (t + d - j) / (d + 1) ↔ (d + 1) * k + j < t) := fun j k hj => by
    rw [← Nat.add_one_le_iff, Nat.le_div_iff_mul_le d.add_one_pos, mul_comm, mul_add_one]
    omega
  rw [sum_sigma']
  refine sum_nbij' (fun x => (d + 1) * x.2 + x.1) (fun i => ⟨i % (d + 1), i / (d + 1)⟩) ?_ ?_ ?_ ?_ fun _ _ => rfl
  · rintro ⟨j, k⟩ h
    simp only [mem_sigma, mem_range] at h ⊢
    exact (hlt j k h.1).1 h.2
  · intro i hi
    have hj := Nat.mod_lt i d.add_one_pos
    simp only [mem_sigma, mem_range] at hi ⊢
    exact ⟨hj, (hlt _ _ hj).2 (by rwa [Nat.div_add_mod])⟩
  · rintro ⟨j, k⟩ h
    simp only [mem_sigma, mem_range] at h
    simp [Nat.mul_add_div, Nat.mod_eq_of_lt h.1, Nat.div_eq_of_lt h.1]
  · exact fun i _ => Nat.div_add_mod i (d + 1)

/-- **Guaranteed advantage at the time of issue.** The score `X i` judges forecasts issued up to `d` days before day
`i`, and here `ℱ n` is what is known when forecasts are issued on day `n`. With probability at least `1 - α`, the total
of the gains expected when the oldest of them were issued (`μ[X i | ℱ (i - d)]`) is above `lowerBoundIssued` at every
time `t` simultaneously. Days are counted from the first issue. -/
theorem lowerBound_valid_issued [IsProbabilityMeasure μ] (ℱ : Filtration ℕ m0) (d : ℕ) {X : ℕ → Ω → ℝ}
    (hX : ∀ i, StronglyMeasurable[ℱ (i + 1)] (X i)) (hb : ∀ i ω, |X i ω| ≤ 1)
    {l : ℝ} (hl0 : 0 < l) (hl1 : l < 1) {α : ℝ} (hα : 0 < α) :
    μ {ω | ∃ t, ∑ i ∈ range t, (μ[X i | ℱ (i - d)]) ω ≤ lowerBoundIssued d l α (fun i => X i ω) t} ≤
      ENNReal.ofReal α := by
  have hd : (0 : ℝ) < d + 1 := by positivity
  -- each group of `sum_groups` is an ordinary scoreboard: a score is known before the next forecast is issued
  let 𝒢 (j : ℕ) : Filtration ℕ m0 :=
    ⟨fun k => ℱ ((d + 1) * k + j - d), fun a b h => ℱ.mono (by gcongr), fun k => ℱ.le _⟩
  let wrong (j : ℕ) : Set Ω := {ω | ∃ n, ∑ k ∈ range n, (μ[X ((d + 1) * k + j) | ℱ ((d + 1) * k + j - d)]) ω ≤
    lowerBound l (α / (d + 1)) (fun k => X ((d + 1) * k + j) ω) n}
  have hwrong (j : ℕ) : μ (wrong j) ≤ ENNReal.ofReal (α / (d + 1)) :=
    lowerBound_valid (𝒢 j) (X := fun k => X ((d + 1) * k + j))
      (fun k => (hX _).mono (ℱ.mono (by rw [mul_add]; omega))) (fun k => hb _) hl0 hl1 (by positivity)
  calc _ ≤ μ (⋃ j ∈ range (d + 1), wrong j) := measure_mono ?_
    _ ≤ ∑ j ∈ range (d + 1), μ (wrong j) := measure_biUnion_finset_le _ _
    _ ≤ ∑ _j ∈ range (d + 1), ENNReal.ofReal (α / (d + 1)) := sum_le_sum fun j _ => hwrong j
    _ = ENNReal.ofReal α := by
      rw [← ENNReal.ofReal_sum_of_nonneg fun _ _ => by positivity, sum_const, card_range, nsmul_eq_mul]
      push_cast
      rw [mul_div_cancel₀ _ hd.ne']
  -- if no group is wrong, the total is above the sum of their bounds, which is `lowerBoundIssued`
  rintro ω ⟨t, ht⟩
  by_contra hω
  simp only [wrong, Set.mem_iUnion, Set.mem_ofPred_eq, not_exists, not_le] at hω
  have h := sum_lt_sum_of_nonempty nonempty_range_add_one fun j hj => hω j hj ((t + d - j) / (d + 1))
  simp only [lowerBound, sum_sub_distrib, ← sum_div, sum_add_distrib, ← mul_sum, sum_const, card_range, nsmul_eq_mul,
    one_div_div, sum_groups d t fun i => X i ω, sum_groups d t fun i => X i ω ^ 2,
    sum_groups d t fun i => (μ[X i | ℱ (i - d)]) ω] at h
  push_cast at h
  exact ht.not_gt h

end Evidence
''')
open('Evidence.lean','w',encoding='utf-8').write(src)
print('lines',src.count('\n'),'too long:',[(i,len(l)) for i,l in enumerate(src.split('\n'),1) if len(l)>120])
