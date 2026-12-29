"""Builds the new Coverage.lean and Aggregation.lean from the frozen originals: comments, one import, one unused variable, one new theorem."""
import sys
d = sys.argv[1]

def load(name): return open(f'{d}/original/{name}.lean').read()
def swap(src, old, new):
    assert src.count(old) == 1, (src.count(old), old[:90])
    return src.replace(old, new)

s = load('Coverage')
s = swap(s, 'import Mathlib.Data.Real.Basic\n', 'import Mathlib.Basic.Real.Basic\n')
s = swap(s, '''# Prediction intervals that keep their promise in any climate

The interval is `forecast ± q t * scale`. After each outcome the size `q` grows a little on a miss and shrinks a
little on a hit. No assumption is made about the weather: `score` is an arbitrary sequence in `[0, B]`
(`score t = |observed - forecast| / scale`). The share of misses converges to the promised `α` at rate `1/T`.
-/''', '''# An interval rule that controls the long-run share of misses

**Not in use.** The ranges published today are fixed quantiles (10 % and 90 %) of past errors, and no program of the
project runs the rule below. The theorems describe a possible replacement.

The interval is `forecast ± q t * scale`. After each outcome the size `q` grows a little on a miss and shrinks a little
on a hit. The scores `|observed - forecast| / scale` may be any sequence between 0 and a bound `B` known in advance.
The share of misses then tends to the promised `α` at rate `1 / T`.

What the theorems do not say:
* that the intervals are narrow, or that they are right for each city, hour or kind of weather. Only the share of misses
  over all rounds is controlled (`Limits.all_misses_on_hard_rounds`);
* anything about missing outcomes, delays that vary, or a size cut at zero by the program;
* much after a short time. With `B = 18.5` (the largest standardised error in the saved forecasts), `η = 0.05` and one
  forecast a day, the margin of `coverage` after a year is 1.02: larger than any share, so it says nothing.
-/''')
s = swap(s, '''/-- Without delay the size stays in a fixed band. -/''',
'''/-- Without delay the size stays in a fixed band.
Does not say: that the band is narrow. It is wider than `B`. -/''')
s = swap(s, '''/-- **Coverage without assumptions.** After `T` rounds the observed miss rate differs from the promised `α` by at
most `(B + η) / (η T)`, for every sequence of outcomes, even if the climate or the models change. -/''',
'''/-- **Long-run share of misses.** After `T` rounds it differs from the promised `α` by at most `(B + η) / (η T)`, for
every sequence of scores in `[0, B]`, even if the climate or the models change. It needs `B` in advance, a fixed step
`η`, and every outcome before the next round.
Does not say: that the promise holds for each kind of case, or that the margin is small. -/''')
s = swap(s, '''/-- The same promise when each outcome becomes known only `delay` rounds later, as in production. -/''',
'''/-- The same promise, with a slightly larger margin, when every outcome becomes known exactly `delay` rounds later.
Does not say: anything about outcomes that never arrive, or whose delay varies. -/''')
open(f'{d}/Coverage.lean', 'w').write(s)

s = load('Aggregation')
s = swap(s, '''# The combined forecast is never far behind the best model

`K` models forecast every round; `x t k` is the forecast of model `k` and `y t` is what happened. Nothing is assumed
about `y`. The blend weights each model by `exp (-η * past total error)`. Its total absolute error exceeds that of the
best model by at most `log K / η + η / 8 * Σ spread²`, where `spread` is the disagreement between the models, which is
known when the forecast is issued.
-/''', '''# Combining the forecasts of several models

**In use: only the average with equal weights** (`average_le` and `average_two`, at the end). The baseline is the plain
mean of the weather models. The new model is meant to be averaged half and half with the current production model.

**Not in use: the blend with exponential weights** (all the rest). `K` models forecast every round; `x t k` is the
forecast of model `k` and `y t` is what happened, any sequence at all. The blend weights each model by
`exp (-η * past total error)`. Its total absolute error exceeds that of the best model by at most
`log K / η + η / 8 * Σ spread²`, where `spread` is the disagreement between the models, known when the forecast is
issued. Production could not run it as it is, because it needs the outcome of the previous round, which is not known
yet. Six other online weightings were tried on past data. Against the plain average of two models their gain was
between -0.8 % and +0.5 %, and none is used.

No theorem here says that a combination beats the best model.
-/''')
s = swap(s, '''noncomputable def weight (η''', '''/-- Weight of model `k` at round `t`: it falls with the past error of the model. -/
noncomputable def weight (η''')
s = swap(s, '''/-- The blend looks only at the past. -/
theorem blend_causal''', '''omit [NeZero K] in
/-- The blend looks only at the past. True by construction.
Does not say: that production knows that past in time. The outcome of round `t - 1` arrives later. -/
theorem blend_causal''')
s = swap(s, '''/-- **Guarantee against every model, in any weather.** -/''',
'''/-- **The blend is never far behind any model**, whatever the outcomes.
Does not say: that the blend beats the best model, or the average with equal weights. -/''')
s = swap(s, '''/-- With the learning rate matched to the horizon, the mean absolute error of the blend exceeds that of the best model
by at most `B * √(log K / (2 T))`, which vanishes as `T` grows. -/''',
'''/-- With the learning rate matched to the horizon, the mean absolute error of the blend exceeds that of the best model
by at most `B * √(log K / (2 T))`. The number of rounds `T` and a bound `B` on the spread must be known in advance,
because the learning rate depends on both.
Does not say: that one blend, run for ever, closes the gap; nor that the margin is small. With 7 models, a spread of
5 degrees and 365 rounds it is 0.26 degrees. -/''')
s = swap(s, '''/-- A plain average is never worse than the average error of its members. -/''',
'''/-- **The average with equal weights** is never worse, at any hour, than the average error of its members. This is the
triangle inequality.
Does not say: that it beats the best member, or even a given one (`Limits.average_can_lose`). -/''')
s = swap(s, '''
end Aggregation''', '''
/-- What the average of two forecasts gains over their average error, exactly: the smaller of the two errors when the
observation falls between the forecasts, and nothing otherwise.
Does not say: how often that happens. That is measured. -/
theorem average_two (a b y : ℝ) : (|a - y| + |b - y|) / 2 - |(a + b) / 2 - y| =
    if (a - y) * (b - y) < 0 then min |a - y| |b - y| else 0 := by
  rw [show (a + b) / 2 - y = ((a - y) + (b - y)) / 2 by ring, abs_div, abs_two]
  generalize a - y = u
  generalize b - y = v
  split_ifs with huv
  · rcases mul_neg_iff.1 huv with ⟨hu, hv⟩ | ⟨hu, hv⟩ <;> rcases le_total 0 (u + v) with h | h
    · rw [abs_of_pos hu, abs_of_neg hv, abs_of_nonneg h, min_eq_right (by linarith)]
      ring
    · rw [abs_of_pos hu, abs_of_neg hv, abs_of_nonpos h, min_eq_left (by linarith)]
      ring
    · rw [abs_of_neg hu, abs_of_pos hv, abs_of_nonneg h, min_eq_left (by linarith)]
      ring
    · rw [abs_of_neg hu, abs_of_pos hv, abs_of_nonpos h, min_eq_right (by linarith)]
      ring
  · rcases mul_nonneg_iff.1 (not_lt.1 huv) with ⟨hu, hv⟩ | ⟨hu, hv⟩
    · rw [abs_of_nonneg hu, abs_of_nonneg hv, abs_of_nonneg (add_nonneg hu hv), sub_self]
    · rw [abs_of_nonpos hu, abs_of_nonpos hv, abs_of_nonpos (add_nonpos hu hv)]
      ring

end Aggregation''')
open(f'{d}/Aggregation.lean', 'w').write(s)
