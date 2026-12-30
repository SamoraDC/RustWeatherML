"""Builds the new Exact.lean from the saved original: every change is written here, so the diff can be checked."""
src=open('../before/Exact.lean',encoding='utf-8').read()
def sub(a,b,n=1):
    global src
    assert src.count(a)==n,(src.count(a),a[:80])
    src=src.replace(a,b)
sub('''The other files speak about real numbers. These definitions are programs over rational numbers: no rounding anywhere.
They are used in two ways. `solve` is the reference against which the Rust code is tested with random histories.
`certifiedGain` reads real forecasts and observations in hundredths of a degree and returns the guaranteed advantage of
the new model. The theorems say that the programs compute what the mathematics means.
-/''','''The other files speak about real numbers. These definitions are programs over rational numbers: no rounding anywhere.
They are used in two ways. `solve` is the reference against which the Rust code is tested with random histories; the
Rust code itself is not proved. `certifiedGain` and `certifiedGainIssued` read forecasts and observations in hundredths
of a degree and return a lower bound for the total true advantage of the new model. `Evidence.lean` says what that means
and what must be fixed in advance. The theorems say that the programs compute what the mathematics means.
-/''')
sub('''/-- **What the program returns is exactly the correction of the theory.** -/''',
'''/-- **What the program returns is exactly the correction of the theory.** That it never returns `none` for such a
history is tested, not proved. -/''')
sub('''/-- Guaranteed total advantage at the 5 % level with bets of size 1/2, in units of `c`. The two constants are
rational upper bounds of `log 20` and of `price (1/2) = log 2 - 1/2`. -/''',
'''/-- Lower bound for the total true advantage, at the 5 % level with bets of size 1/2. One unit is `c`, except on a day
when the mean disagreement is more than `c`: then it is the disagreement, and a loss of any size costs at most one unit.
A result below 0 does not say that the new model is not better: even one that wins everything needs 10 days to get
above 0. The two constants are rational upper bounds of `log 20` and of `price (1/2) = log 2 - 1/2`. -/''')
sub('''  (days.map (gainQ c)).sum - 2 * (3 + 1931471808 / 10000000000 * (days.map fun d => gainQ c d ^ 2).sum)

''','''  (days.map (gainQ c)).sum - 2 * (3 + 1931471808 / 10000000000 * (days.map fun d => gainQ c d ^ 2).sum)

/-- Number of days when the mean disagreement is more than `c`, so that the unit is not `c`. It should be printed next
to the lower bound. -/
def daysAbove (c : ℚ) (days : List (List CaseZ)) : ℕ :=
  days.countP fun day => c < ((day.map fun k => |k.old - k.new|).sum : ℤ) / day.length

/-- Price of the 5 % level when forecasts are issued up to `d` = 0, 1, 2 or 3 days before the day they are judged on:
rational upper bounds of `(d + 1) * log ((d + 1) / 0.05)`. -/
def levelPrice : Fin 4 → ℚ
  | 0 => 3
  | 1 => 738 / 100
  | 2 => 1229 / 100
  | 3 => 1753 / 100

/-- The lower bound for forecasts issued up to `d` days before the day they are judged on: `d` is 3 when forecasts for
one, two and three days ahead are judged together. A new model that wins everything then needs 58 days to get above
0. -/
def certifiedGainIssued (d : Fin 4) (c : ℚ) (days : List (List CaseZ)) : ℚ :=
  (days.map (gainQ c)).sum -
    2 * (levelPrice d + 1931471808 / 10000000000 * (days.map fun day => gainQ c day ^ 2).sum)

/-- With `d = 0` it is the same program. -/
lemma certifiedGainIssued_zero : certifiedGainIssued 0 = certifiedGain := rfl

''')
sub('''/-- Auxiliary: the second constant of `certifiedGain` is an upper bound of `price (1/2)`. -/''',
'''/-- Auxiliary: the constants of `levelPrice` are upper bounds of the logarithms they replace. -/
lemma le_levelPrice (d : Fin 4) : (d + 1) * Real.log ((d + 1) / (1 / 20)) ≤ levelPrice d := by
  have h40 : Real.log 40 = 3 * Real.log 2 + Real.log 5 := by norm_num [← Real.log_rpow, ← Real.log_mul]
  have h60 : Real.log 60 = 2 * Real.log 2 + Real.log 3 + Real.log 5 := by
    norm_num [← Real.log_rpow, ← Real.log_mul]
  have h80 : Real.log 80 = 4 * Real.log 2 + Real.log 5 := by norm_num [← Real.log_rpow, ← Real.log_mul]
  fin_cases d <;> norm_num [levelPrice] <;>
    linarith [log_twenty_le, Real.log_two_lt_d9, Real.log_three_lt_d9, Real.log_five_lt_d9]

/-- Auxiliary: the second constant of both programs is an upper bound of `price (1/2)`. -/''')
sub('''/-- The rational program never promises more than the theorem allows. -/
theorem certifiedGain_le (c : ℚ) (day : ℕ → List CaseZ) (t : ℕ) :
    (certifiedGain c ((List.range t).map day) : ℝ) ≤
      Evidence.lowerBound (1 / 2) (1 / 20) (fun i => (gainQ c (day i) : ℝ)) t := by
  have hsq''','''/-- The rational program never promises more than the theorem allows. -/
theorem certifiedGainIssued_le (d : Fin 4) (c : ℚ) (day : ℕ → List CaseZ) (t : ℕ) :
    (certifiedGainIssued d c ((List.range t).map day) : ℝ) ≤
      Evidence.lowerBoundIssued d (1 / 2) (1 / 20) (fun i => (gainQ c (day i) : ℝ)) t := by
  have hsq''')
sub('''  have hlog : Real.log (1 / (1 / 20)) ≤ 3 := by simpa using log_twenty_le
  simp only [certifiedGain, Evidence.lowerBound]
''','''  have hlevel := le_levelPrice d
  simp only [certifiedGainIssued, Evidence.lowerBoundIssued]
''')
sub('''  simp only [List.map_map, Function.comp_def, Rat.cast_pow, hsum]
  linarith

''','''  simp only [List.map_map, Function.comp_def, Rat.cast_pow, hsum]
  linarith

/-- The same for `certifiedGain`, which is the case `d = 0`. -/
theorem certifiedGain_le (c : ℚ) (day : ℕ → List CaseZ) (t : ℕ) :
    (certifiedGain c ((List.range t).map day) : ℝ) ≤
      Evidence.lowerBound (1 / 2) (1 / 20) (fun i => (gainQ c (day i) : ℝ)) t := by
  rw [← Evidence.lowerBoundIssued_zero]
  exact certifiedGainIssued_le 0 c day t

''')
sub('''/-- **The number printed by the scoreboard is a guarantee.** With probability at least 95 %, at every time at once, the
true total advantage of the new model is larger than what the program prints. -/''',
'''/-- **What the printed number guarantees.** With probability at least 95 %, at every time at once, the total true
advantage of the new model (the sum of the gains expected on the eve of each day) is larger than the printed number. The
first day, `c` and the two systems are fixed in advance, and the score of a day is final before the next one. -/''')
sub('''  · rw [gainQ_correct]
    exact Evidence.gain_bounded (by exact_mod_cast hc) _

end Exact
''','''  · rw [gainQ_correct]
    exact Evidence.gain_bounded (by exact_mod_cast hc) _

/-- **The guarantee at the time of issue.** The same for forecasts issued up to `d` days before (at most three), about
the sum of the gains expected when the oldest forecasts of each day were issued. Days are counted from the first
issue. -/
theorem certifiedGainIssued_valid [IsProbabilityMeasure μ] (ℱ : Filtration ℕ m0) (d : Fin 4) {c : ℚ} (hc : 0 < c)
    (day : ℕ → Ω → List CaseZ) (hm : ∀ i, StronglyMeasurable[ℱ (i + 1)] fun ω => (gainQ c (day i ω) : ℝ)) :
    μ {ω | ∃ t, ∑ i ∈ range t, (μ[fun ω => (gainQ c (day i ω) : ℝ) | ℱ (i - d)]) ω ≤
      (certifiedGainIssued d c ((List.range t).map fun i => day i ω) : ℝ)} ≤ ENNReal.ofReal (1 / 20) := by
  refine (measure_mono ?_).trans
    (Evidence.lowerBound_valid_issued ℱ d hm (fun i ω => ?_) one_half_pos one_half_lt_one (by norm_num))
  · rintro ω ⟨t, ht⟩
    exact ⟨t, ht.trans (certifiedGainIssued_le d c (fun i => day i ω) t)⟩
  · rw [gainQ_correct]
    exact Evidence.gain_bounded (by exact_mod_cast hc) _

end Exact
''')
open('Exact.lean','w',encoding='utf-8').write(src)
print('lines',src.count('\n'),'too long:',[(i,len(l)) for i,l in enumerate(src.split('\n'),1) if len(l)>120])
