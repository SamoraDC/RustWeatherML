import Mathlib.Probability.BorelCantelli
import Mathlib.Probability.Independence.InfinitePi
import Mathlib.Probability.UniformOn
import Draft.Exact
set_option autoImplicit false

/-!
# What the lower bound does not say

Four proved examples against tempting readings of `Evidence.lean` and `Exact.lean`. The text around the scoreboard must
not promise any of these readings.
-/

open MeasureTheory ProbabilityTheory Finset Evidence

namespace EvidenceLimits

/-! ## A world with two equally good models -/

/-- Fair coins, tossed one after the other. -/
noncomputable def coins : Measure (ℕ → Bool) := Measure.infinitePi fun _ => uniformOn Set.univ

instance : IsProbabilityMeasure coins := by unfold coins; infer_instance

/-- Coin `k` decides which of two equally good models wins everything: 1 is the new one, -1 the old one. -/
def toss (k : ℕ) (ω : ℕ → Bool) : ℝ := if ω k then 1 else -1

lemma stronglyMeasurable_toss (k : ℕ) : StronglyMeasurable (toss k) :=
  ((measurable_of_finite fun b : Bool => if b then (1 : ℝ) else -1).comp (measurable_pi_apply k)).stronglyMeasurable

lemma uniform_true : uniformOn (Set.univ : Set Bool) {true} = 1 / 2 := by
  rw [uniformOn_univ]
  simp

/-- Auxiliary: the expected result of a coin is 0, whatever the coins before it were. -/
lemma condExp_toss {j k : ℕ} (h : j < k) :
    coins[toss k | Filtration.natural toss stronglyMeasurable_toss j] =ᵐ[coins] 0 := by
  have hind : iIndepFun toss coins :=
    iIndepFun_infinitePi (X := fun _ (b : Bool) => if b then (1 : ℝ) else -1) fun _ => measurable_of_finite _
  have hmean : ∫ ω, toss k ω ∂coins = 0 := by
    have hk := measurePreserving_eval_infinitePi (fun _ : ℕ => uniformOn (Set.univ : Set Bool)) k
    have hb : ∫ ω, toss k ω ∂coins = ∫ b : Bool, (if b then (1 : ℝ) else -1) ∂uniformOn Set.univ := by
      rw [← hk.map_eq, integral_map hk.measurable.aemeasurable (measurable_of_finite _).aestronglyMeasurable]
      rfl
    rw [hb, integral_fintype .of_finite, Fintype.sum_bool]
    simp only [measureReal_def, uniformOn_univ, Measure.count_singleton]
    simp
  filter_upwards [hind.condExp_natural_ae_eq_of_lt stronglyMeasurable_toss h] with ω hω
  exact hω.trans hmean

/-- Auxiliary: the new model wins all the coins of `T` with probability `(1 / 2) ^ T.card`. -/
lemma coins_all_won (T : Finset ℕ) : coins (Set.pi (T : Set ℕ) fun _ => {true}) = (1 / 2) ^ T.card := by
  rw [coins, Measure.infinitePi_pi _ fun _ _ => measurableSet_singleton _]
  simp only [uniform_true, prod_const]

/-- Daily scores when luck lasts `m` days: coin `k` decides the `m` days from `m * k` on. The first `m` days are
ties. -/
def score (m i : ℕ) (ω : ℕ → Bool) : ℝ := if i < m then 0 else toss (i / m) ω

/-- What is known on the eve of a day: the coins of the days before it. -/
noncomputable def eve (m : ℕ) : Filtration ℕ (inferInstance : MeasurableSpace (ℕ → Bool)) :=
  ⟨fun i => Filtration.natural toss stronglyMeasurable_toss ((i - 1) / m),
    fun _ _ h => Filtration.mono _ (Nat.div_le_div_right (Nat.sub_le_sub_right h 1)), fun _ => Filtration.le _ _⟩

lemma stronglyMeasurable_score (m i : ℕ) : StronglyMeasurable[eve m (i + 1)] (score m i) := by
  by_cases h : i < m
  · rw [show score m i = 0 from funext fun ω => ite_eq_left h]
    exact stronglyMeasurable_zero
  · rw [show score m i = toss (i / m) from funext fun ω => ite_eq_right h]
    exact Filtration.stronglyAdapted_natural stronglyMeasurable_toss _

lemma abs_score_le (m i : ℕ) (ω : ℕ → Bool) : |score m i ω| ≤ 1 := by
  unfold score toss
  split_ifs <;> simp

/-- Auxiliary: `m - 1` days before its eve, the expected score of a day is still 0. -/
lemma condExp_score {m : ℕ} (hm : 0 < m) (i : ℕ) : coins[score m i | eve m (i - (m - 1))] =ᵐ[coins] 0 := by
  by_cases h : i < m
  · rw [show score m i = 0 from funext fun ω => ite_eq_left h, condExp_zero]
  · rw [show score m i = toss (i / m) from funext fun ω => ite_eq_right h]
    refine condExp_toss ?_
    obtain ⟨r, rfl⟩ := Nat.exists_eq_add_of_le (not_lt.1 h)
    rw [show m + r - (m - 1) - 1 = r by omega, Nat.add_div_left r hm]
    exact Nat.lt_succ_self _

/-- Auxiliary: with ten perfect days or more, and only ties besides them, the 5 % bound is 0 or more. -/
lemma lowerBound_nonneg_of_wins {x : ℕ → ℝ} {t : ℕ} {n : ℝ} (hn : 10 ≤ n) (h1 : ∑ i ∈ range t, x i = n)
    (h2 : ∑ i ∈ range t, x i ^ 2 = n) : 0 ≤ lowerBound (1 / 2) (1 / 20) x t := by
  have hlog : Real.log (1 / (1 / 20)) ≤ 3 := by simpa using Exact.log_twenty_le
  have hprice := mul_le_mul_of_nonneg_right Exact.price_half_le (by linarith : 0 ≤ n)
  rw [lowerBound, h1, h2]
  linarith

/-! ## The four examples -/

/-- The 5 % bound of `lowerBound_valid` does not hold for the gain expected when forecasts were issued two days before:
here that gain is 0 on every day, and the chance that the bound ever reaches the total is more than 5 %. -/
theorem at_issue_reading_is_false : ∃ (Ω : Type) (m0 : MeasurableSpace Ω) (μ : Measure Ω) (_ : IsProbabilityMeasure μ)
    (ℱ : Filtration ℕ m0) (X : ℕ → Ω → ℝ),
    (∀ i, StronglyMeasurable[ℱ (i + 1)] (X i)) ∧ (∀ i ω, |X i ω| ≤ 1) ∧ (∀ i, μ[X i | ℱ (i - 2)] =ᵐ[μ] 0) ∧
    ENNReal.ofReal (1 / 20) <
      μ {ω | ∃ t, ∑ i ∈ range t, (μ[X i | ℱ (i - 2)]) ω ≤ lowerBound (1 / 2) (1 / 20) (fun i => X i ω) t} := by
  have hzero : ∀ i, coins[score 3 i | eve 3 (i - 2)] =ᵐ[coins] 0 := condExp_score three_pos
  refine ⟨ℕ → Bool, inferInstance, coins, inferInstance, eve 3, score 3, stronglyMeasurable_score 3, abs_score_le 3,
    hzero, ?_⟩
  -- the new model wins the coins 1 to 4 with probability 1 / 16; each of them decides three days
  calc ENNReal.ofReal (1 / 20) < ENNReal.ofReal (1 / 16) := by
        rw [ENNReal.ofReal_lt_ofReal_iff (by norm_num)]
        norm_num
    _ = (1 / 2) ^ #(Ico 1 5) := by
        rw [Nat.card_Ico, show (1 / 16 : ℝ) = (1 / 2) ^ 4 by norm_num, ENNReal.ofReal_pow (by norm_num)]
        simp
    _ = coins (Set.pi (Ico 1 5 : Finset ℕ) fun _ => {true}) := (coins_all_won _).symm
    _ ≤ _ := measure_mono_ae ?_
  filter_upwards [ae_all_iff.2 hzero] with ω h0 hω
  have hwon : ∀ k ∈ Ico 1 5, toss k ω = 1 := fun k hk => ite_eq_left (hω k (mem_coe.2 hk))
  refine ⟨15, (sum_eq_zero fun i _ => h0 i).trans_le (lowerBound_nonneg_of_wins (n := 12) (by norm_num) ?_ ?_)⟩ <;>
    norm_num [sum_range_succ, score, hwon]

/-- The first day must not be chosen after seeing the scores: with two equally good models there is, with probability 1,
some first day from which the 5 % bound reaches the true advantage after ten days. -/
theorem start_chosen_afterwards : ∃ (Ω : Type) (m0 : MeasurableSpace Ω) (μ : Measure Ω) (_ : IsProbabilityMeasure μ)
    (ℱ : Filtration ℕ m0) (X : ℕ → Ω → ℝ),
    (∀ i, StronglyMeasurable[ℱ (i + 1)] (X i)) ∧ (∀ i ω, |X i ω| ≤ 1) ∧ (∀ i, μ[X i | ℱ i] =ᵐ[μ] 0) ∧
    ∀ᵐ ω ∂μ, ∃ s, ∑ i ∈ range 10, (μ[X (s + i) | ℱ (s + i)]) ω ≤
      lowerBound (1 / 2) (1 / 20) (fun i => X (s + i) ω) 10 := by
  have hzero : ∀ i, coins[score 1 i | eve 1 i] =ᵐ[coins] 0 := condExp_score one_pos
  refine ⟨ℕ → Bool, inferInstance, coins, inferInstance, eve 1, score 1, stronglyMeasurable_score 1, abs_score_le 1,
    hzero, ?_⟩
  -- blocks of ten coins are independent and each is won with the same probability, so some block is won
  let block (b : ℕ) : Finset ℕ := Ico (10 * b + 1) (10 * b + 11)
  let won (b : ℕ) : Set (ℕ → Bool) := Set.pi (block b) fun _ => {true}
  have hcard (b : ℕ) : #(block b) = 10 := by simp [block]
  have hmeas (b : ℕ) : MeasurableSet (won b) := .pi (block b).countable_toSet fun _ _ => measurableSet_singleton _
  have hind : iIndepSet won coins := (iIndepSet_iff_meas_biInter hmeas).2 fun T => by
    have hall : ⋂ b ∈ T, won b = Set.pi (T.biUnion block : Finset ℕ) fun _ => {true} := by
      ext ω
      simp only [won, Set.mem_iInter, Set.mem_pi, mem_coe, mem_biUnion]
      exact ⟨fun h i ⟨b, hb, hi⟩ => h b hb i hi, fun h b hb i hi => h i ⟨b, hb, hi⟩⟩
    have hdisj : (T.biUnion block).card = ∑ b ∈ T, #(block b) := card_biUnion fun a _ b _ hab =>
      disjoint_left.2 fun i ha hb => by
        simp only [block, mem_Ico] at ha hb
        omega
    rw [hall, coins_all_won, hdisj, ← prod_pow_eq_pow_sum]
    exact prod_congr rfl fun b _ => (coins_all_won _).symm
  have hsum : ∑' b, coins (won b) = ⊤ := by
    simp only [won, coins_all_won, hcard]
    exact ENNReal.tsum_const_eq_top_of_ne_zero (by simp)
  have hlim : ∀ᵐ ω ∂coins, ω ∈ Filter.limsup won Filter.atTop :=
    (mem_ae_iff_prob_eq_one (.measurableSet_limsup hmeas)).2 (measure_limsup_eq_one hmeas hind hsum)
  filter_upwards [ae_all_iff.2 hzero, hlim] with ω h0 hω
  obtain ⟨b, hb⟩ := (Filter.mem_limsup_iff_frequently_mem.1 hω).exists
  have hx : ∀ i ∈ range 10, score 1 (10 * b + 1 + i) ω = 1 := fun i hi => by
    have hi' : ω (10 * b + 1 + i) = true := hb _ (by simp only [block, coe_Ico, Set.mem_Ico]; grind)
    simp [score, toss, hi']
  refine ⟨10 * b + 1, (sum_eq_zero fun i _ => h0 _).trans_le (lowerBound_nonneg_of_wins (n := 10) le_rfl ?_ ?_)⟩
  · rw [sum_congr rfl hx]; simp
  · rw [sum_congr rfl fun i hi => by rw [hx i hi]]; simp

/-- Reduction of the absolute error, in hundredths of a degree, added over the cases of a day. -/
def reduction (day : List Exact.CaseZ) : ℤ := (day.map fun k => |k.old - k.obs| - |k.new - k.obs|).sum

/-- When the two models disagree by more than `c`, a loss of any size costs at most one unit: here `c` is 1 degree and
the program prints more than 6 units for a new model whose errors add up to 273 degrees more. -/
theorem large_losses_are_hidden :
    ∃ days : List (List Exact.CaseZ), 6 < Exact.certifiedGain 100 days ∧ (days.map reduction).sum = -27300 := by
  refine ⟨List.replicate 27 [⟨0, 100, 100⟩] ++ List.replicate 3 [⟨0, 10000, 0⟩], ?_, ?_⟩
  · norm_num [Exact.certifiedGain, Exact.gainQ, List.replicate]
  · simp [reduction, List.replicate]

/-- When the readings that arrive decide which cases count, the expected score and the expected reduction of the error
can have opposite signs: here one of two cases arrives, each with the same chance, the mean score is positive and the
mean error grows by 4 degrees. -/
theorem sign_can_flip : ∃ a b : List Exact.CaseZ,
    0 < (Exact.gainQ 100 a + Exact.gainQ 100 b) / 2 ∧ ((reduction a + reduction b : ℤ) : ℚ) / 2 = -400 := by
  refine ⟨[⟨0, 100, 100⟩], [⟨0, 1000, 50⟩], ?_, ?_⟩ <;> norm_num [Exact.gainQ, reduction]

end EvidenceLimits

run_cmd do
  let env ← Lean.getEnv
  if (← Lean.MonadLog.hasErrors) then throwError "not saved"
  Lean.writeModule (env.setMainModule `Draft.EvidenceLimits) "/home/samoradc/SamoraDC/RustWeatherML/data/cache/pesquisa/estudo/s13/evidence/work/lib/Draft/EvidenceLimits.olean"
