# The system behind winning models

A blueprint for building competitive, reliable machine learning models, drawn from Kaggle Grandmasters and put to the test.

Second edition of *How Kaggle Grandmasters Think and Win*, audited and expanded with 319 winners’ accounts, 289 measured competitions and nine experiments, including one on 26 real datasets.

December 2026

<!-- page 4 -->
# The blueprint on one page

Each phase has a question, an action, and a condition for moving on. Two common paths lead back to earlier phases.

| Phase | Question | Action | When to move on |
|---|---|---|---|
| 0. Read the problem | What does the metric reward, and what does an error cost? | Reimplement the metric. Define a row and record when each column becomes available. | Verify the metric and write down five answers. |
| 1. Audit the data | How was this file made? | Check duplicates, time, entities, individual columns, training vs. test data, and label errors. | List concerns and differences between training and test data. |
| 2. Design validation | What separates training from testing? | Reproduce that separation in the folds. Measure how much the score varies on its own. | Freeze the folds and quantify the noise. |
| 3. Set up experiments and baselines | What does it cost to test an idea? | Use one script, a log, and three baselines, one naive, one linear, and one boosted. | One command reproduces the score. |
| 4. Represent the data | What can the model still miss? | Try entity aggregates, within-fold encoding, embeddings, and a reformulated target. | The feature block clears the threshold and survives a time split. |
| 5. Model | Which families make different errors? | Try trees, neural networks, and linear models with several seeds and little tuning. | Three families have similar scores and you have compared their errors. |
| 6. Expand the data | Do the new data resemble the test set? | Try external data, per-fold pseudo-labels, synthetic data, and distillation. | Measure the gain on original rows only. |
| 7. Combine | Is error correlation below s₁/s₂? | Use Caruana's method with few rows per model and a regularized linear layer with many. | The ensemble beats the best model by more than the threshold. |
| 8. Optimize for the metric | What decision is optimal for this score? | Consider thresholds, calibration, prevalence, and entity-level means. | Make an out-of-fold choice you can explain. |
| 9. Challenge the result | How could this score be wrong? | Test shuffled targets, single columns, groups, time, training vs. test data, and seeds. | All six tests pass, or you understand why they failed. |
| 10. Decide and deliver | Would the two choices fail for different reasons? | Document the choice, retrain on all data, and rehearse inference with room to spare. | The package runs from scratch within time and memory limits. |
| 11. Learn and monitor | What can I take to the next project? | Read the top ten solutions and reproduce one idea. In production, monitor inputs, predictions, and outcomes. | Add a function to the library and turn on the alert. |

**When to go back.** If nothing clears the threshold in Phase 5, return to Phase 2. If Phase 9 reveals leakage, a shift, or sensitivity to the seed, return to Phase 0.

**The threshold.** Accept a change when the gain exceeds both 2σ and σ√(2 ln K), where σ is the standard error of the difference and K is the number of ideas tested so far.

**Data hygiene.** Perform every calculation that uses the target inside the fold. Shuffling the target should bring the score down to chance.

**Where to invest.** The best competitors distinguish themselves by understanding the problem at hand. Knowing the model family is the price of entry.

<!-- page 5 -->
# 1 What this document covers and how much to trust it

The report you sent me asks a good question. Some people win machine learning competitions repeatedly, often in fields they knew little about, against thousands of teams, with final scores measured on data nobody has seen. If there is a method behind those wins, we should be able to describe a process someone else can follow.

The original report had the essentials right. It needed two things. First, someone had to check each claim against its source because some did not hold up. Second, the collection of tips needed a sequence, stopping criteria, and a way to respond when something goes wrong. This document keeps the strengths of the report, corrects its mistakes, and fills in the gaps.

## 1.1 Where the claims come from

I took two complementary approaches. First, I listened to the winners themselves. Kaggle publishes a dataset called Meta Kaggle that includes competitions, teams, submissions, and forum posts. [1] I downloaded the December 22, 2026 release and built a collection of first-place solution write-ups from 319 medal-eligible competitions held from 2011 through 2026. For the accounts cited here, I read the full text or the relevant passages. For the rest, I counted techniques automatically and checked the accuracy of those counts by hand.

Second, I took measurements. Whenever a rule was testable, I designed an experiment with a known answer or looked for the answer in actual rankings. That is where figures such as the noise in a validation score and the damage caused by faulty encoding come from.

Each important claim carries a tag indicating the kind of evidence behind it.

| Tag | Evidence |
|---|---|
| **M** | Measured for this document in a controlled simulation, on public datasets, or in the Meta Kaggle rankings. Appendix D describes the method. |
| **R** | A winner's own account, with a link to the original text. |
| **L** | Scientific literature or a published technical report. |
| **P** | Common practice among competitors. I have neither measured it nor found direct proof. Use it as a starting point and test it on your problem. |

## 1.2 What no method can deliver

A sound process greatly improves the chances of building a model that works outside the lab. The platform's own numbers show why it cannot guarantee victory. In their first competition, 0.6% of participants earn gold. For people with 26 to 50 competitions under their belts, the rate rises to 4.3%. **M** That is a sevenfold increase. Even experienced competitors still miss gold in more than ninety out of every hundred attempts.

<!-- page 6 -->
Selection accounts for some of that increase. People who do poorly often quit before reaching their twenty-sixth competition.

A second caution concerns what we can learn from winners. Their accounts tell us what they did, but others may have done the same thing and lost. To find out what distinguishes the groups, I compared write-ups from the top three teams with those from teams finishing 11th through 200th in the same competition. Chapter 3 presents those differences.

## 1.3 How to use this guide

The page after the table of contents gives the full blueprint. Chapter 5 explains each phase and the criterion for advancing. Chapter 6 adapts the phases to tabular data, time series, images, text, audio, and other problems. If you are midway through a project and something unexpected happens, go straight to Chapter 7, which starts from a symptom and leads to an action. Chapters 8 and 9 address the two situations you highlighted, poor representativeness and regime change. Both can bring down models that looked ready.

<!-- page 7 -->
# 2 Auditing the original report

## 2.1 What it gets right

I kept the central argument. Winners stand out for the discipline with which they formulate, validate, and combine hypotheses. No secret algorithm explains their success. I also retained Stanislav Semenov's nine techniques, Chris Deotte's approach to features, Bo Liu's pseudo-labeling protocol, the out-of-fold stacking architecture, the metrics table, and the comparison between Kaggle and production. Each reappears in later chapters at the point where it is useful.

The report also rightly warns that thresholds optimized on small samples can mislead, coding agents cannot replace judgment, and the week after a competition ends offers the greatest opportunity to learn.

## 2.2 What was wrong or incomplete

I found twelve points that change either practice or attribution. The first two are the most costly. Anyone following those instructions as written will miss the result.

| The report says | The source shows | What changes for you |
|---|---|---|
| In IEEE-CIS, `card1 + addr1 + D1` identifies a customer. | The key uses `D1n`, the transaction day minus `D1`. The latter counts days since the card started and grows with each purchase, so the raw key keeps changing. Subtraction recovers the fixed card start date. The pair also kept the UID out of the model, using it to aggregate other columns and for postprocessing. [2] **R** | Find the invariant form of the key before grouping. Use the entity as an aggregation key because new customers in the test set are absent from training. |
| Always trust local validation over the leaderboard. | Guanshuo Xu won six competitions solo. In one he ignored the leaderboard, and in another he relied on it exclusively. He explained both decisions. [3,4] **R** Across 289 competitions, the public leader earned gold 82% of the time. **M** | Ask which estimator has less bias and noise. The decision tree on page 19 can help. |
| The AIMO-2 winner replaced majority voting with GenSelect. | The team's paper says GenSelect played no part in the submission, either in training or inference. An intermediate version of the 14-billion-parameter model won. [5] **L** | Distinguish what the team developed from what it could submit within the time limit. |
| Semenov won LSHTC4 with stacking. | The winning solution came from Antti Puurula, Jesse Read, and Albert Bifet. [6] The rankings confirm all three names. Semenov was outside the top three. **L M** | Correct the attribution. The technique is unaffected. |
| Eduardo Rocha filtered patches through five checks, with a 500-character limit and minimum confidence of 0.9, using pytest. | His account describes no such checks. He combined independent test scripts with the repository's existing unit tests. On the private test, he had 9 correct answers, 2 errors, and 109 abstentions across 120 problems. [7] **R** | The actual lesson is stronger. He abstained in 91% of cases and won from 366th place on the public leaderboard. **M** |

<!-- page 8 -->
| The report says | The source shows | What changes for you |
|---|---|---|
| Deotte won NeuroGolf 2026. | A five-person team won. Its members also included Giba and Eduardo Rocha. [8] **R M** | The report overlooked two Brazilians on the winning team. |
| Three diverse, weak models (80%, 70%, and 60%) achieve 90% by voting. | The example comes from a 2015 guide and uses ten cases with negatively correlated errors. With truly independent errors, the same calculation gives 78.8%, below the best individual model. **M** | Diversity can offset only so much weakness. Phase 7 gives the exact rule. |
| Adversarial validation is the first line of investigation. | Only 6 of 286 winning write-ups with enough text mention this technique, or 2% of the total. **M** | Use it like a smoke detector. It signals a difference but cannot tell you whether the difference matters. |
| In PetFinder, Giba's SVR cut RMSE from 18.0 to 17.8. | Those numbers come from an NVIDIA article about another pipeline. [9] In Giba's account, SVR on embeddings scored 16.92 on validation, image networks scored 17.02, and their combination scored 16.82, matching the final score. [10] **R** | The gain came from combining two families with different errors. Validation predicted the final score accurately. |
| The Santander matrix had 4,911 obfuscated columns. | It had 4,991 anonymous features and 4,993 columns including the identifier and target. **R** | This was a typo. |
| TabPFN-3.5 beat the winning Otto stack in one minute. | The company reported this result. An independent evaluation of 142 datasets found that tabular foundation models excel on datasets with up to 100,000 rows. Conventional trees and networks still dominate on grouped or large datasets. [11] The weights have a noncommercial license. [12] **L** | A strong ensemble member. Check the license before using it in a product. |
| yuanzhe zhou leads the 2026 rankings. | On December 22, the order was tascj, Jeroen Cottaar, yuanzhe zhou, and Christof Henkel. Giba had 67 gold medals and Eduardo Rocha ranked 7th. **M** | Rankings capture one day. Medals last. |

The file also has presentation issues that make it harder to study. Formulas appear as code, stray markup interrupts the text, none of the 92 references connects to the sentence it should support, and there are no figures.

## 2.3 What was missing

The report describes what champions do when everything goes well. It offers little guidance when a dataset has few positives, a test class never appeared in training, or behavior changes midway through the project. It also leaves out how to measure whether a gain is real, handle label noise, challenge your own result, or recognize when a rule stops applying. Its examples all draw from a similar style of competition, emphasizing trees, stacking, and postprocessing. Chapter 10 introduces the missing competitors, people whose paths to victory barely overlap.

<!-- page 9 -->
# 3 What 289 competitions and 319 wins reveal

Before discussing the process, it helps to understand the setting. These numbers come from actual rankings and submissions recorded on the platform. I used 289 medal-eligible competitions with at least 250 teams and a standard public/private test split, totaling 511,000 entries.

## 3.1 The public leaderboard tells us more than its reputation suggests

Kaggle folklore paints the public leaderboard as a trap. The data tell a more nuanced story. In a typical competition, the public and final rankings have a correlation of 0.97. The public leader won 46% of the time and earned gold 82% of the time. **M** A 2019 academic study of more than a hundred competitions had already reached a similar conclusion, finding little evidence of severe leaderboard overfitting. [13]

The problem lies in the tail. In one in ten competitions, the public leader finished below 73rd place. Among the top 10% of teams, the typical correlation falls to 0.82. In one in ten competitions, it falls below 0.20. The leaderboard has also grown less reliable over time. From 2015 through 2018, the public leader won 57% of the time. Since 2019, the figure has been around 40%.

![Figure 3.1](figures/figure-3.1.svg)

**Figure 3.1.** The public leader usually stays near the top, but a fall can be steep. Each curve shows the share of competitions in which the public leader finished at or above the rank shown. The sample covers 289 competitions from 2010 through 2026.

Dismissing the leaderboard would be the wrong lesson. The numbers suggest finding out early what kind of competition you are in.
<!-- page 10 -->
## 3.2 The leaderboard is less reliable for your own submission history

Teams differ substantially, making them relatively easy to compare. Your own submissions tend to resemble one another, which makes choosing among them harder. For teams with ten or more submissions, the best public submission was also the best private submission in 45% of cases. **M** The probability falls as you keep trying. Among teams in the top tenth with one hundred to two hundred submissions, it falls to 28%.

Across the ten best submissions of a strong team, the median correlation between public and private scores is 0.66. For one in six teams, it is negative. Within this narrow range, the leaderboard offers little help breaking ties.

![Figure 3.2](figures/figure-3.2.svg)

**Figure 3.2.** The more submissions a team makes, the less often its best public score matches its best private score. The chart groups teams finishing in the top tenth by their submission count. The final choice is the best of the submissions the team selected.

## 3.3 The second submission is an almost free option

Most competitions allow teams to select two submissions and count the better one. Among the 62,752 entries where one selection was the best public submission, the other determined the final result 30% of the time, with a median gain of 59 places. **M** Selecting two nearly identical versions wastes that option.

## 3.4 What distinguishes the top three

This finding changed my reading of the report more than any other. I selected 281 competitions with write-ups from both the top three teams and teams finishing 11th through 200th. The first group contributed 706 write-ups and the second 2,450. For each technique, I calculated the difference in the probability of a mention, always comparing teams within the same competition and adjusting for text length because winners write more.

Postprocessing, breaking the problem into stages, pseudo-labeling, external data, analysis of the relationship between validation and leaderboard scores, and weight averaging appear more often among the top three. Trees, transformers, stacking, and simply mentioning validation appear equally often in both groups. **M**

<!-- page 11 -->
![Figure 3.3](figures/figure-3.3.svg)

**Figure 3.3.** Six techniques distinguish the top three, and none is a model family. The chart shows adjusted differences in percentage points with 95% intervals. Filled dots survive the correction for multiple comparisons.

These familiar methods are the price of entry. Nearly everyone who comes close to winning already uses them. The differentiating techniques depend on understanding the particular problem.

Two caveats matter. Mentioning a technique does not establish that it led to a win, and keyword searches make mistakes. I read ninety randomly selected passages. In 69, the mention described actual use. Because errors affect both groups, they are more likely to narrow differences than to create them.

<!-- page 12 -->
## 3.5 What changed in fifteen years

| Share of first-place write-ups mentioning the technique (%) | 2011–15 | 2016–18 | 2019–21 | 2022–24 | 2025–26 |
|---|---:|---:|---:|---:|---:|
| Ensembling | 59 | 77 | 81 | 71 | 60 |
| Robustness, stability, or overfitting | 23 | 39 | 50 | 57 | 70 |
| Boosted trees | 23 | 59 | 20 | 28 | 15 |
| Postprocessing | 5 | 14 | 39 | 30 | 34 |
| Multiple stages | 9 | 11 | 27 | 28 | 26 |
| Language models | 0 | 0 | 0 | 16 | 45 |
| Distillation or soft labels | 0 | 7 | 5 | 10 | 28 |
| Synthetic data | 0 | 0 | 4 | 11 | 21 |
| Domain knowledge or physics | 0 | 5 | 4 | 7 | 30 |
| Pseudo-labeling | 0 | 11 | 23 | 19 | 13 |
| **Write-ups with enough text** | **22** | **44** | **84** | **89** | **47** |

Ensembling remains central, but it now shares the spotlight. Competitors increasingly focus on robustness, use synthetic data, and distill large models into smaller ones that meet time limits. The decline in tree mentions reflects fewer medal-eligible tabular competitions. Trees remain strong on tabular data.

## 3.6 Effort and experience

The median winner made 97 submissions. For teams between the gold cutoff and the top 5%, the median was 43. For teams between 5% and 10%, it was 25. **M** Submissions have no inherent merit. Their count is a proxy for the number of ideas tested. Experience matters even more.

![Figure 3.4](figures/figure-3.4.svg)

**Figure 3.4.** The chance of earning gold increases sevenfold from a participant's first competition to competitions 26 through 50. The sample covers entries in medal-eligible competitions with at least 250 teams. Selection explains part of the increase because people who do poorly tend to stop.

There is also good news for solo competitors. From 2023 through 2026, individuals took about 59% of first places. Nearly two-thirds of winning teams had no member who had won before. **M**

<!-- page 13 -->
# 4 Think of every score as an estimate

One sentence captures what Grandmasters know. A validation score is a measurement, and every measurement has bias and error. Treating a score as fact sends you chasing illusions. Treating it as an estimate leads you to ask where the difference between the score and the eventual outcome comes from.

That difference breaks down into four components.

**Validation score − final score = V (leakage) + O (optimism) + M (shift) + R (noise)**

Leakage gives the model information in training that it will lack at prediction time. Optimism arises from selecting the best of many results. Even the winner of a tournament of random draws looks talented. Shift occurs when the test data come from a different population than the training data. Noise is the cost of evaluating on a finite number of rows.

I devised this breakdown to organize what follows and measured the size of the components. **M**

| Component | Observed magnitude (AUC) | How to reduce it | Phases |
|---|---|---|---|
| Leakage | Encoding computed before splitting into folds gave 0.949 on validation and 0.594 on test. | Repeat all preprocessing inside the fold and shuffle the target as a check. | 1, 2, and 9 |
| Shift | A rule reversed at the end of the period, producing 0.713 on validation and 0.587 on test. | Use a time split, retrain, or select a recent window. | 1, 2, and 9 |
| Optimism | The best of 200 useless variants on 5,000 rows showed a spurious gain of 0.0074. | Try fewer variants, raise the threshold, and keep a holdout set. | 2, 7, and 10 |
| Noise | The standard error of the score itself was 0.008 with 5,000 rows and 0.004 with 20,000. | Use more validation rows and average across seeds. | 2 and 3 |

The orders of magnitude tell you what to prioritize. A leak can destroy more than a thousand small refinements can build. That is why the blueprint devotes its first phases to looking for V and M before allowing optimization.

## 4.1 How large must a gain be to count as real?

Consider two similar models whose predictions have a correlation of 0.95 and whose AUCs are around 0.80. If the second model truly improves AUC by 0.001, validation on 5,000 rows identifies the better one 65% of the time. That is only a little better than a coin toss. Accuracy rises to 79% with 20,000 rows and 95% with 100,000 rows. **M**

The other side of the problem is the number of attempts. If you test K useless ideas, the best one will still look good. A familiar calculation approximates the size of this illusion.

**Spurious gain ≈ σ√(2 ln K)**

<!-- page 14 -->
![Figure 4.1](figures/figure-4.1.svg)

**Figure 4.1.** On small datasets, differences of a few thousandths are indistinguishable from chance. The left panel shows the probability of validation identifying the truly better model. The right panel shows the apparent gain when none of the tested variants offers any gain. The simulation used 20% positives.

Here σ is the standard error of the difference between two models. The approximation errs somewhat on the high side, which is conservative. This leads to a rule of thumb that I use throughout the rest of the document. Accept a change when the gain exceeds both 2σ and σ√(2 ln K).

| Validation rows | 1,000 | 5,000 | 20,000 | 100,000 |
|---|---:|---:|---:|---:|
| Standard error of the difference between similar models | 0.0060 | 0.0027 | 0.0013 | 0.0006 |
| Minimum gain for the first idea tested | 0.012 | 0.0053 | 0.0027 | 0.0013 |
| Minimum gain after 200 ideas | 0.019 | 0.0086 | 0.0043 | 0.0020 |

These values apply to an AUC near 0.80 with 20% positives. Repeat the calculation on your own problem using the `ganho_pareado` function in Appendix B.

## 4.2 A misleading statistical test

Many people repeat validation with ten seeds and apply a t-test to the ten differences. That sounds rigorous, but the reasoning is flawed. Repeating validation on the same rows measures variation from drawing folds and ignores the fact that the rows themselves are a sample. I simulated two equivalent models 400 times. The test on the ten repetitions declared a difference in 41% of cases, far above the expected 5% error rate. Applied to all fifty folds, it erred in 31% of cases. **M**

The correction Nadeau and Bengio proposed in 2003 multiplies the variance by 1/J + 1/(k−1), with J differences and k folds. [14] It gave no false positives in the same 400 simulations. The price is sensitivity. With a thousand rows, it detected a 0.5% RMSE improvement 13% of the time, a 1% improvement 47% of the time, and a 1.9% improvement 90% of the time. The limitation comes from the dataset size. No number of repetitions can remove it.

Ilya Novoselskiy, the ISIC 2024 winner, used a paired test over ten repetitions to guide every decision. He reports that near the end he relaxed the requirement and started following the public leaderboard. His public score rose and his private score worsened. [15] **R** The discipline was sound even though the test was optimistic.

<!-- page 15 -->
# 5 The blueprint, phase by phase

The process has twelve phases in four stages. First understand the problem, then build, combine, and finally defend the result against your own criticism. Sequence matters more than speed. A validation error contaminates everything that follows and may only surface at the end.

Each phase ends with a gate, an objective criterion for moving forward. Its value lies in being inconvenient. When the urge to skip it is strong, it usually means there is something you would prefer to overlook.

## 5.1 Who does what

In a team, the phases become roles. Working alone, you switch roles and can now delegate some of them to coding agents. Based on recent accounts, the following division of work makes sense to me.

| Role | Responsibilities | Phases | Who handles it |
|---|---|---|---|
| Problem owner | Metric, cost of errors, final choices | 0 and 10 | You |
| Validation lead | Folds, noise floor, holdout set | 2 | You |
| Integrator | Experiment setup, ensemble, decision | 3, 7, and 8 | Agents with review |
| Adversarial reviewer | Leakage, shift, stress tests | 1 and 9 | You |
| Representation | Features, embeddings, target | 4 | Can go to agents |
| Modeling | Model families, tuning, speed | 5 | Can go to agents |
| Additional data | External data, synthetic data, pseudo-labels | 6 | Can go to agents |

**Figure 5.1.** Division of work. Separate the roles of designing validation and challenging results from the role of building the model. Even a solo competitor can switch roles on different days. The problem owner oversees validation, integration, and review. The integrator coordinates representation, modeling, and additional data.

There is a practical reason to separate building from auditing. Isaiah Pressman won Orbit Wars in 2026 without writing a line of code. An agent did all the coding. Yet he says the agent's creative suggestions fell short and he still had to do the thinking. [16] The NeuroGolf winners found that rewriting the architecture yielded an average of 0.5 points per task, while polishing the existing solution yielded 0.05. [8] **R** Left to itself, an agent tends to polish. Your job is to push it toward new hypotheses.

## 5.2 Phase 0. Read the problem before the data

The original report credits its best question to Jean-François Puget, also known as CPMP. If the prediction were perfect, how would the business use it? It sounds philosophical, but the answer defines a row, a correct prediction, and the cost of an error.
<!-- page 16 -->
Write down answers to five questions before opening the first file.

1. What is a row, and what real-world entity does it represent?
2. When does each column become known?
3. How was the test set separated from training data, by random draw, time, group, or location?
4. What kind of prediction does the metric reward?
5. What does an error in either direction cost, including the option to abstain?

The fourth question has a technical answer. Each metric has an optimal prediction. Training for something else leaves points on the table.

| Metric | What it rewards | How to train |
|---|---|---|
| RMSE | Conditional mean | Use squared error. Watch extremes and the global mean. |
| MAE | Conditional median | Use absolute loss or the 0.5 quantile. |
| RMSLE | Mean on the log scale | Train on log(1 + y) with squared error. |
| Log loss, Brier | Calibrated probability | Use cross-entropy, then check calibration. |
| AUC | Ordering alone | Strictly increasing transformations are neutral. Combine on the rank or logit scale. |
| MAP@k, NDCG, PR-AUC | Ordering at the top | Use ranking loss, hard negatives, and two stages. |
| F1, Dice, Jaccard | A decision | Learn probabilities and decide later, in Phase 8. |
| Quadratic weighted kappa | Ordinal position | Use continuous regression with cutoffs tuned out of fold. |
| CRPS, pinball loss, likelihood | The full distribution | Use quantiles, softmax over bins, or a Bayesian model. |
| Correlation, Sharpe | Relative signal | Neutralize mean and scale within each date. |
| Correct answers minus an error penalty | Knowing when to abstain | Answer only if p > c/(1 + c), where c is the cost of an error in units of correct answers. |

> **Gate 0**
>
> You have reimplemented the metric and matched an official example. The five answers fit on one page. You have read the external data rules and model licenses.

## 5.3 Phase 1. Audit the data like an investigator

The difference between looking at data and investigating them lies in the question. A beginner asks how the columns are distributed. An investigator asks how the file was made, because the process leaves traces.

Consider what nyanp did in the Optiver volatility competition. Prices were normalized and timestamps shuffled. He realized that the smallest price step revealed the tick size, which in turn revealed the actual price. He reduced the price matrix to one dimension and recovered the time order. Then he checked it against real quotes. [17] In another competition, Jun Koda, who thinks like a physicist, noticed that mirroring the images hurt model performance. The symmetry of the problem should have ruled that out. He discovered that all the labels were offset by half a pixel. [18] **R** Neither needed a special algorithm to make the discovery. Both questioned what they saw.

The following checks start with problems that invalidate everything and end with opportunities for improvement.

<!-- page 17 -->
1. **Keys and duplicates.** Look for identical or nearly identical rows within the training set and across training and test sets.
2. **Time.** Look for dates, increasing identifiers, or file order, and check how the target evolves.
3. **Entity.** Ask what generated the row. It might be a customer, patient, tube, or game. Look for a key that stays fixed over time, such as the card start date in IEEE-CIS. [2]
4. **Single columns.** Train a small model on each column. Treat a column that delivers nearly the entire result on its own as suspect until proven otherwise.
5. **Temporal consistency.** Apply Deotte and Yakovlev's test. For each column, train on the first month and predict the last. They found that 5% of columns had training AUC near 0.60 and validation AUC near 0.40. The patterns had reversed. [2] **R**
6. **Training vs. test data.** Run adversarial validation and examine each column.
7. **Labels.** How much do annotators disagree? Are there systematic errors?
8. **Missing values.** The pattern of missing data often reveals where a record came from.

| Finding | Action |
|---|---|
| One column provides more than 80% of the full model's gain | Find out when the column is populated. Remove it if that happens after the event. When in doubt, report results with and without it. |
| Near duplicates across training and test sets | Keep each family of duplicates together in the folds. Avoid crediting memorization as skill. |
| High adversarial AUC driven by date or identifier | Remove those columns and rerun the check. What matters is what remains. |
| High adversarial AUC in content variables | Read Chapter 9 before dropping anything. A useful column may only need to become a within-date rank, as nyanp found. |
| Column with temporal AUC below 0.5 | Remove or transform it. It learned a rule that no longer holds. |
| Annotators disagree | Train on the mean vote instead of the majority label. Koda used this soft target in the competition he won. |
| Values are missing in blocks | Encode the combination of missing values and use it as a grouping key. |

> **Gate 1**
>
> A data sheet records the entity, time, availability of each column, suspect columns, and differences between training and test sets. Someone who has never seen the data can understand the problem by reading the sheet.

## 5.4 Phase 2. Design validation that mirrors the test

Shubin Dai, known as bestfitting, says good validation is half the battle and he refuses to proceed until he can evaluate the model reliably. [19] **R** The principle is simple. Separate validation from training in the same way the test set was separated from training. Everything else follows.

The number of folds depends on dataset size. Five usually suffice. Ten can help on small datasets because each model trains on more rows. No number of folds solves selection optimism. If you compare two hundred configurations on the same validation set, the winning score becomes biased.

<!-- page 18 -->
| Ask each question in order | If yes |
|---|---|
| Does the test period follow training? | Use a rolling time split with the same gap and horizon as the test. Set the embargo equal to the target window. |
| Does the test contain entities absent from training? | Use grouped folds. If time also matters, group within the time split. |
| Are there near duplicates or spatial neighbors? | Group by duplicate family or region. Simple random splits overestimate performance. |
| Is the target rare or imbalanced? | Stratify by target and, when appropriate, by group. |
| Is the dataset small, with fewer than 5,000 rows? | Repeat folds with several seeds and compare using the corrected test. Repetition only removes split noise. It adds no information. |
| Did you answer no to every question? | Five randomly assigned folds suffice. |

**Figure 5.2.** Choosing a validation design. Requirements accumulate. After each yes, continue to the next question and combine the applicable requirements.

Reserve 10% to 15% of the rows as a holdout that you open only at the end, or use nested validation, which makes the selection within the training portion of each fold. **P**

Four habits of champions complete the design.

**First, validate on the part of the training set that most closely resembles the test.** In the NFL competition, The Zoo split folds by game and trained on 2017 and 2018, but scored only 2018 because the 2017 measurements differed and the test would cover 2019. Correlation with the leaderboard was so strong that they spent a long stretch improving without submitting. [20] **R**

**Second, use more than one design and investigate disagreements.** In IEEE-CIS, the winning pair trained on four months and predicted the last one after skipping a month. They also trained on two months and predicted two, and separated known customers from new ones. [2] The M5 winner chose the final model by examining the mean and variability across three windows and the public leaderboard, giving more weight to variability. [21] **R**

**Third, measure noise before optimizing.** In the 2025 MAP challenge, tascj ran five folds with five seeds just to see how much the score moved on its own. A single seed proved useless for comparisons, while combining three seeds was enough. The smoother loss also proved a better guide than the more irregular official metric. [22] **R**

**Fourth, write down the acceptance rule before testing.** When Puget and his partner won the student performance prediction competition, a feature entered the boosting model only if the mean over ten repetitions of five folds improved by more than the measured noise. In their neural network, they kept a feature only if it improved at least four of the five folds. [23] **R**

A caution about estimating noise. When rows came in groups, such as multiple records for one customer, the row-by-row standard error in my experiment was half the true value. **M**

<!-- page 19 -->
Resample entire groups. The `ganho_pareado` function in Appendix B already does this.

### Which score to trust when validation and the leaderboard disagree

Guanshuo Xu has six solo first-place finishes. He is an ideal teacher on this point because he has taken both approaches. In the toxic comment severity challenge, the public leaderboard used 5% of the test set and looked misleading. Xu relied exclusively on validation and limited himself to linear combinations to avoid overusing it. He ranked 1,853rd on the public leaderboard and won. [3] Three years later, in the community rules competition, the test set included new rules that no local validation design could reproduce. The host said the split was random, and the public portion covered 30% of a large test set. Xu concluded that the leaderboard was the best available estimator and used it for validation. He won again. [4] **R M**

| Does local validation reproduce the training/test difference? | Ask next | If yes | If no |
|---|---|---|---|
| Yes | Is the public sample drawn randomly from the same test set, with more rows than local validation? | Use both, weighted by row count. | Use local validation. Treat the leaderboard as a warning only. |
| No | Is the public sample drawn randomly from the same test set and large enough to be useful? | Use the public leaderboard, with few attempts and coarse adjustments. | Trust neither. Choose a simple model, several windows, and two choices that hedge against different risks. |

**Figure 5.3.** Local validation or the public leaderboard? Compare the bias and variance of the two estimators to decide which deserves more weight.

The intermediate case has a simple, time-tested formula used by Giba. When both estimators are reliable, weight each score by the number of rows that produced it. [24] **R**

**Combined score = (n_train × CV + n_public × LB) / (n_train + n_public)**

> **Gate 2**
>
> You have frozen the folds in a file. You know the standard error of the difference between two models. An uninformative change, such as switching the seed, produces a difference within that error. You can explain the gap between validation and the leaderboard for the first model.

## 5.5 Phase 3. Experiment setup and baselines

Your time is the scarce resource in a competition, an observation the original report credits to CPMP. Cutting an experiment from thirty minutes to one changes the nature of the work. You can test one idea per minute instead of two per hour. That is why the experiment setup comes before the models.

The setup has four components. A file stores the folds and nobody changes it. A script trains any model from a configuration and always writes the same two files, one for out-of-fold predictions and one for test predictions.

<!-- page 20 -->
Each row of an experiment log records the hypothesis, result, and decision. A list of dead ends keeps you from visiting the same one twice. Use notebooks for exploration. Turn what works into a module.

Once the setup works, establish three baselines on the first day. Start with a naive forecast, such as the median or last season's value. Add a linear model and a boosting model with standard parameters. The first tells you whether there is a signal, the second tells you how much of it is simple, and the third gives you a starting point. If boosting fails to beat the median by a comfortable margin, return to Phase 1. Either something is wrong or there is nothing to learn.

> **Gate 3**
>
> One command reproduces the score to four decimal places. Testing a typical idea takes minutes. The log contains all three baselines, and the first submission confirmed the expected gap between validation and the leaderboard.

## 5.6 Phase 4. Represent the problem well

Most tabular competitions are won here for a simple reason. A model can only combine what it can see. There are four ways to show it more, each with a master practitioner. First comes preprocessing, which depends on the model family.

### Preparing data for each family

Trees and neural networks require different treatment. Using the same approach for both wastes the potential of one of them. **P**

| Situation | Trees | Neural networks and linear models | Caution |
|---|---|---|---|
| Missing value | Leave it missing. Boosting learns which way to send it. | Use the median and add a missing-value indicator. | Estimate the median on the training portion of the fold. |
| Scale and extremes | No adjustment needed. | Use RankGauss or clip at 1% and 99%, then standardize. | First check whether the extreme is an error or the phenomenon itself. |
| Low-cardinality category | Use integer codes or native handling. | Use one column per level. | Decide how to handle previously unseen test levels. |
| High-cardinality category | Use counts and nested target encoding. | Use an embedding. | Computing the encoding outside the fold leaks information. |
| Date | Use day of week, month, and days since an event. | Use the same features, with sine and cosine for cyclical ones. | Raw dates do not extrapolate. |
| Skewed target | Use a log, a root, or a custom loss. | Use a log and standardization. | Correct the mean when reversing the log transform. |

One rule applies to the entire table. Learn every data-dependent quantity, from the median to the encoding, on the training portion of each fold. Apply it unchanged to validation and test data.

### Designing the representation by hand

This is the tradition of Deotte, Onodera, and Giba. The highest-return operation is to aggregate one column by groups defined by another and attach the resulting statistic to each row. The original report describes the available techniques well. I summarize them here with the necessary corrections.

<!-- page 21 -->

| Operation | When it pays off and where it can go wrong |
|---|---|
| Group aggregates (mean, standard deviation, count, distinct count, skewness) | Use these when you have an entity or category. Also calculate each row's difference from and ratio to its group statistic. |
| Group quantiles and histograms | Use when the mean conceals two populations. |
| Nested, smoothed target encoding | Use for high-cardinality categories. Always compute it inside the fold. When I computed it outside the fold, I measured an AUC of 0.949 on validation and 0.594 on the test set. **M** |
| Category pairs | Use when a few categories have plausible interactions. |
| Ratios of aggregates | Measure normalized density and spread, such as standard deviation divided by count. |
| Rounding and digits | Useful for synthetic data and prices. Usually noise in real data. |
| Code for the pattern of missing values | Use when missingness identifies the source. |
| Lags and rolling windows | Use for time series. The minimum lag is the forecast horizon. |
| Nearest-neighbor aggregates | Use when you can define a similar day or a similar asset. See nyanp in Chapter 10. |
| Reference data | For synthetic data, join in averages from the original dataset. |

Semenov's nine techniques are worth keeping handy. He chose them after taking the method into financial markets. [25]

| Technique | Application |
|---|---|
| Winsorization at 1% and 99% | Contains extremes and stabilizes networks and linear models. Learn the cutoffs on the training portion of the fold. |
| Transform the target and predict several versions | Predicting the log, square root, and square together in one network acts as regularization. |
| Push probabilities outward with one parameter | Corrects overly cautious models. This is calibration, so fit it on out-of-fold predictions. |
| L1 regression for feature selection | For millions of sparse columns, narrow the set to about a thousand before fitting trees. |
| External bagging | Works with any model family, including trees. |
| Sample every kth row | Useful for high-frequency streams where neighbors are nearly identical. Repeat with different starting offsets and average the results. |
| Nonlinearity for a linear model | Add terms such as ∣x − a∣, taking a from a tree's split points. Useful when latency rules out a tree. |
| Compression distance | Measures similarity between objects with no obvious representation. |
| Isotonic regression on the output | Use when physics or business requirements impose monotonicity. |

### Let the model learn the representation

Michael Jahrer won Porto Seguro with almost no hand-built features. He trained an autoencoder to reconstruct the original row after replacing 15% of its values with those from another row. The internal activations became inputs to the next networks. [26] The 2021 Jane Street winner did something similar, with a precaution many people forget. He trained the supervised autoencoder inside each fold because training it before the split would have leaked the target. [27] **R** The same logic applies to frozen image or text embeddings that feed a conventional model. Giba used this approach in PetFinder, fitting an SVR on top of pretrained networks. [10]

### Build the structure of the problem into the architecture

When the order of elements is irrelevant, the model should have no way of detecting it.

<!-- page 22 -->

The Zoo represented an American football play as a matrix of defenders by offensive players, with relative positions and velocities, and applied convolutions followed by aggregation. Ten numbers per pair of players were enough. According to the original report, the two competitors barely knew the sport. [20] SeungKee Jeon realized that to predict a student's last response, only the last position needs to attend to the others. The cost of attention fell from quadratic to linear, making room for 1,728 steps of history with just five input variables. [28] **R** Both solutions reduced manual feature engineering by respecting the structure of the problem.

### Bring in the physics

When the mechanism is known, a model of the phenomenon is worth a thousand features. Jun Koda won the search for continuous gravitational waves without machine learning by summing signal power along thousands of trajectories predicted by theory. [29] Jeroen Cottaar modeled an exoplanet transit with a Bayesian model using Gaussian processes and obtained an uncertainty estimate as part of the fit. [30] **R**

### Reformulate the target

Sometimes the best transformation lies on the other side of the equation. The 2016 Santander recommendation winner recast the problem as 17 classes. The last combined customers who bought nothing with those who bought something rare, multiplying the number of training examples. [31] hyd predicted the difference from the value two days earlier, divided by installed capacity, and also predicted the direct ratio. The two versions made different errors and combined well. [32] **R** Always test at least three formulations. Predict the value itself, the difference from a reference, and the ratio to a quantity that captures scale.

> **Gate 4**
>
> Each feature block was added on its own, cleared the Phase 2 gain threshold, and retained the direction of its effect on the time split. Every calculation involving the target takes place inside the fold, and the permuted-target test returns 0.50.

## 5.7 Phase 5. Choose and tune models

Model choice matters less than it seems, and variety matters more. In Chapter 3, no family distinguished podium finishers from the rest. For tabular problems, the choice depends mainly on the size and shape of the data. Chapter 6 covers starting points for images, text, sound, time series, and other data types.

| Table | Start with | Add later |
|---|---|---|
| Up to 1,000 rows | Regularized linear model, Gaussian process, TabPFN | Average across many seeds. Avoid long parameter searches. |
| 1,000 to 100,000 rows | LightGBM, XGBoost, and CatBoost | Network with RankGauss, TabM or RealMLP, tabular foundation model |
| Large tables or tables with groups and time | Boosting | Networks. An independent evaluation puts trees and conventional networks ahead of foundation models here. [11] **L** |
| Millions of sparse columns | Linear model with L1 for filtering, then boosting | Factorization and networks with embeddings |

<!-- page 23 -->

The report on the 2025 competitions confirms the broad picture. Boosting remains the main tool for tables, transformers have overtaken convolutional networks in computer vision, and the Qwen family dominates language tasks. [33] **L** Treat this as a trend. Small encoders still win under tight time limits. James Day won the 2025 polymers competition with one at the center of his solution. [34] **R**

### The order of tuning

Beginners spend the most time on parameter search and get the least in return. The M5 winner used LightGBM with Tweedie loss, no early stopping, and no tricks. [21] hyd says he spent no time tuning his boosting models. [32] The ISIC 2024 winner kept the parameters from a public notebook for two of his three models. [15] **R** When the time comes to tune, follow this order, which reflects a consensus among practitioners. **P**

1. Set a comfortable learning rate between 0.03 and 0.1. Let early stopping find the number of trees.
2. Start with controls on overfitting, such as the minimum number of rows per leaf and the fraction of columns per tree. These parameters vary the most from one problem to another.
3. Next, adjust complexity through the number of leaves or depth.
4. Tune L1 and L2 regularization and the row fraction last.
5. At the end, halve the learning rate and increase the number of trees proportionally.

Set a fixed budget of about thirty to fifty search rounds and apply the gain threshold to the result. The best of fifty draws always looks good.

> **Gate 5**
>
> At least three model families have similar scores. Each was evaluated with more than one seed. You have measured the correlations between their errors. No decision rested on a gain below the threshold.

## 5.8 Phase 6. Get more data without fooling yourself

External data and pseudo-labels appear five percentage points more often among podium finishers than among mid-ranking teams. **M** They are also the most common source of self-deception because new data rarely come from the same place as the test set.

One short rule protects you. Outside data may enter training but must stay out of validation. Always measure the score on the original rows.

| Source | How winners used it | Watch out for |
|---|---|---|
| Labeled external dataset | Train jointly with a lower weight, or pretrain on it and fine-tune on the original dataset. | The label definition often differs. Rescale first. |
| Pseudo-labels | Use soft labels from the best ensemble over two or three rounds. | The teacher for fold k must never have seen fold k. |
| Synthetic data | Raja Biswas used language models to generate 10,000 questions to supplement the competition's 1,800, with automated curation. [35] | Without quality filtering, performance suffers. |

<!-- page 24 -->

| Source | How winners used it | Watch out for |
|---|---|---|
| Simulation | Inject a signal into training that exists only in the test set. [36] | Adjust the amount until validation performance holds steady. |
| Augmentation | Deliberately destroy the easy clue to force the model to find another. [37] | Preserve the label. |
| Distillation | A large model labels the data, and a small one learns. | The student inherits the teacher's biases. |

Bo Liu's pseudo-labeling protocol, described in the original report, is worth following. In the second round, the model for fold k receives only labels generated by the first-round model for fold k, which never saw the answers for that fold. Finish with one last fit using only the original data. [38]

### Clean third-party labels

James Day used half a dozen public chemistry datasets, each messy in its own way, and left a procedure that works in any field. [34] **R** First, train an ensemble on the original data alone. Use it to predict the external dataset and fit an isotonic regression that maps external labels onto the original scale. Drop rows where the error remains far greater than usual. Assign each dataset a weight chosen on validation. Finally, when a dataset is too messy to clean, leave the label out. Train a model to predict it and use the prediction as a feature.

> **Gate 6**
>
> The gain appears in validation using only original rows and survives the time split. You can explain in one sentence why the new data resemble the test set.

## 5.9 Phase 7. Combine models

Ensembling is the technique winners mention most often. It appears in 72% of their accounts. **M** The reason is statistical. Each model makes errors partly because the data are difficult and partly by individual chance. Averaging preserves the first component and dilutes the second.

### When a weaker model helps

The advice to combine diverse models is sound but incomplete. Diversity comes at a price, and you can calculate it exactly. Let s₁ be the error magnitude of the best model, s₂ that of the candidate, and ρ the correlation between their errors. The candidate merits a positive weight only if

    ρ < s₁ / s₂.

A model with 5% worse RMSE needs an error correlation below 0.952. At 10% worse, it needs a correlation below 0.909. The figure shows the gain in each case.

What matters is the correlation between errors. Two predictions may look very similar because both are accurate. The `vale_somar` function in Appendix B does the calculation.

<!-- page 25 -->

![Figure 5.4](figures/figure-5.4.svg)

**Figure 5.4.** Maximum reduction in RMSE from adding a second model, by error correlation and how much worse the second model is. When the second model falls below the required performance threshold, no weight helps.

### Which ensemble method to use

I tested ensemble methods in two simulated worlds. In the first, all the models share a bias to varying degrees, and negative weights can cancel it. In the second, there is no common bias to cancel. No method wins in both worlds. **M**

| Test gain over a simple average (%) | Shared bias, 300 models, 500 rows | Shared bias, 300 models, 3,000 rows | No shared bias, 200 models, 500 rows | No shared bias, 200 models, 3,000 rows |
|---|---:|---:|---:|---:|
| Caruana with bagging | 1.4 | 1.9 | −0.3 | −0.2 |
| Standard hill climbing | 1.4 | 1.9 | −0.6 | −0.3 |
| Hill climbing with negative weights | 3.9 | 6.6 | −10.9 | −2.3 |
| Ridge regression | 3.6 | 8.9 | −14.4 | −1.3 |
| Unconstrained linear regression | −38.5 | 5.4 | −26.2 | −2.3 |

This explains why Deotte recommends negative weights on large datasets and rules them out on small ones. It also shows which size matters. Count validation rows per model. Below a hundred, use Caruana. It never lost more than 0.3% and gained whenever there was a gain to capture. Above a hundred, try a regularized linear second level and accept it only if the gain appears in a fold that played no part in selection.

Caruana's method is hill climbing with three safeguards. It replaces the selected model in the pool so that the same model can enter several times. It starts with several of the best models. And it repeats the process over random samples of the library and averages the results. [39] The third safeguard helps only with large libraries. With eight to fifteen models, sampling half of them each round cost 2.5 to 3.7 percentage points of gain because half the draws excluded the best model. **M** At that size, use the entire library.

Expect to discard nearly everything. In a 2025 Playground competition, Deotte's hill climbing started with hundreds of models and kept seven. [40] **R**

<!-- page 26 -->

### When to stack more layers

Giba and Semenov's three-level stack in Otto became legendary. [41] Two years later, on similarly anonymous tabular data, Jahrer reported that all his attempts at nonlinear stacking failed and that he won with every weight set to one. [26] **R** The difference was noise. In Otto, the classes separated well, giving the second level something to learn. In Porto Seguro, the signal was weak and the second level learned chance patterns. The noisier the task, the simpler the ensemble method should be.

| Stage | Training path | Test path |
|---|---|---|
| Frozen folds | `folds.npy` | Use the same fitted fold models. |
| Base learners | Boosting, networks, linear models, nearest neighbors, foundation models | Generate test predictions from each learner. |
| Prediction matrices | Out-of-fold (OOF) matrix. Each row is predicted by a model that never saw it. | Test matrix. Average across folds. |
| Combiner | Learn on the OOF matrix. | Apply to the test matrix. |
| Final adjustment | Choose the metric adjustment out of fold. | Produce two different submissions. |

**Figure 5.5.** An architecture that prevents leakage. The training and test paths stay separate until they reach the combiner.

### Putting the method to the test on 26 real datasets

Simulations carry little weight with someone about to use the method on real data. So I repeated Phase 7 on 26 public OpenML datasets, fifteen for classification and eleven for regression. I trained eight common models without tuning a single parameter, saved their out-of-fold predictions, and compared five ways to use them against default LightGBM. I always evaluated them on the 40% of rows that no model had seen. **M**

| How to use the eight models | Error reduction, classification | Error reduction, regression | Worst dataset | Beats LightGBM |
|---|---:|---:|---:|---:|
| Simple average of all eight | 7.3% | −6.2% | −70.7% | 13 of 26 |
| Best validation model alone | 8.7% | 2.0% | −0.2% | 23 of 26 |
| Average of the top three | 9.2% | 3.1% | −0.7% | 23 of 26 |
| Caruana with the entire library | 11.9% | 4.3% | 0.6% | 26 of 26 |
| Regularized linear second level | 11.8% | 4.9% | 1.2% | 26 of 26 |

Median reduction in log loss (15 datasets) and RMSE (11 datasets) relative to default LightGBM. Three draws per dataset.

The protocol beat the default model on every dataset without a parameter search. Much of the gain came simply from measuring and choosing, because the best model varies across datasets. CatBoost won 21 of 78 draws, ExtraTrees 19, the neural network 12, and the linear model 9.

The simple average is the trap in this table. In regression, it trailed LightGBM on nine of eleven datasets because the errors of the linear and nearest-neighbor models were too large to satisfy the s₁/s₂ condition.

<!-- page 27 -->

The linear second level beat Caruana on 19 of the 21 datasets with more than a hundred validation rows per model. On the five smallest datasets the two were evenly matched, with three wins for Caruana.

These datasets have up to 8,000 rows and random test splits. Where time or groups matter, getting the folds right is worth more than any of this.

> **Gate 7**
>
> The ensemble beats the best model by more than the gain threshold. The weights change little when you resample rows. Each member earns its place because removing it hurts performance.

## 5.10 Phase 8. Adapt the output to the metric

Postprocessing distinguishes podium finishers more than any other technique, with a gap of six percentage points. **M** That makes sense. It takes an understanding of the metric and the process that generated the test set. Neither can be copied from a public notebook.

| Metric | What to do | Real example |
|---|---|---|
| AUC | Replace the row prediction with the entity mean. Convert to ranks or logits before adding. | An extra 0.001 in IEEE-CIS [2] |
| Row-wise AUC with unequal class frequencies | Multiply the odds for each class by its test frequency. | Deotte in rainforest audio, from 0.926 to 0.963 on the final score [42] |
| Mean AUC by group | Normalize ranks within each group. | Guanshuo Xu went from 0.929 to 0.931 on the public leaderboard. [4] |
| Log loss | Calibrate and clip extremes. Label smoothing during training has a similar effect. | Seferbekov avoided clipping by smoothing at 0.01. [37] |
| MAE for an asset relative to an index | Subtract the weighted mean for the date. | hyd used the index's own weights. [43] |
| RMSE with a shifted test set | Correct the mean if there is strong evidence. | James Day's final score went from 0.089 to 0.075. [34] |
| F1 per basket or document | Choose the number of items that maximizes each basket's expected F1. | Faron published an exact algorithm in Instacart. [44] |
| Quadratic weighted kappa | Use regression with tuned cutoffs. | Moving a cutoff from 0.5 to 0.7 gave Xu the last few thousandths. [45] |
| Ranking with many distractors | Penalize items that resemble out-of-catalog entries. | Henkel and Singer in landmark recognition [46] |
| Penalized errors | Abstain. | 109 abstentions out of 120 in Konwinski [7] |

The original report suggested a Monte Carlo simulation with 9,999 draws for basket-level F1. It works, but an exact calculation assumes independent items and runs in quadratic time. [47] I compared the two on 400 simulated baskets. Their F1 scores were almost identical, and the exact method ran thirteen times faster. On 2,500 baskets, deciding separately for each basket gained 0.004 F1 over the best single threshold and 0.20 over the naive threshold of 0.5. **M** Notice the relative magnitudes. Almost all the gain came from moving away from 0.5.

<!-- page 28 -->

### Thresholds can overfit too

The original report included an instructive experiment worth keeping. An F1 threshold tuned on a hundred rows appeared to deliver 0.50 but yielded 0.32 on new data. To protect yourself, choose each fold's threshold without looking at the fold being evaluated. Average the thresholds and never report the score measured on the rows used to select them.

> **A flaw in the metric**
>
> In the prompt recovery competition, Khoi Nguyen discovered that appending a meaningless sequence to the answers raised measured similarity by up to 0.05 because of how the evaluator handled a special token. He won with it. [48] **R** In a game, that move is allowed. In your product, it illustrates what happens when you optimize a flawed indicator. Before celebrating a sudden large gain, read twenty predictions yourself.

> **Gate 8**
>
> You can explain the reason for the adjustment. You chose it out of fold, and it improves results in almost every fold. You have read examples where it changed the answer.

## 5.11 Phase 9. Try to break your own result

So far, you have defended your ideas. Now switch sides. The goal of this phase is to find out why the score might be wrong before the test set does it for you.

To find out which tests deserve your time, I planted known flaws in simulated datasets and ran the same battery against each one. The figure shows which tests catch each flaw.

| Planted flaw | Permuted target | Single column | Group folds | Time split | Train vs. test | Promised | Delivered |
|---|---:|---:|---:|---:|---:|---:|---:|
| None, clean data | 0.50 | 0.63 | 0.75 | 0.74 | 0.51 | 0.75 | 0.75 |
| Column contains the target | 0.50 | **0.89** | 0.92 | 0.92 | 0.52 | 0.92 | 0.59 |
| Encoding outside the fold | **0.91** | **0.92** | 0.95 | 0.94 | 0.51 | 0.95 | 0.59 |
| Customers repeated across folds | 0.50 | 0.59 | **0.67** | 0.70 | **0.63** | 0.70 | 0.68 |
| Shifted inputs | 0.50 | 0.63 | 0.75 | 0.74 | **0.97** | 0.75 | 0.70 |
| Reversed rule | 0.49 | 0.60 | 0.71 | **0.42** | 0.51 | 0.71 | 0.59 |

![Figure 5.6](figures/figure-5.6.svg)

**Figure 5.6.** Different tests detect different flaws. Ordinary validation misses them all. AUC values are averages across three datasets with 12,000 rows. Highlighted cells flag alarms. The last two columns compare the score promised by shuffled validation with the actual test score.

The table teaches three lessons. First, no single test is enough. Second, encoding leakage, the most destructive flaw of all, is invisible to group folds, time splits, and adversarial validation. Only the permuted target exposes it clearly. Third, adversarial validation misses a change in the rule. When the relationship between inputs and the target changes, training and test data still look alike and the model collapses.

Three datasets per flaw offer little reason to trust an alarm. So I repeated the battery in hundreds of randomly generated worlds, varying the number of columns, signal strength, positive rate, and severity of the damage.

<!-- page 29 -->

The right test triggered in 97 of 100 flawed worlds with 8,000 rows and 94 of 100 with 2,500. Every false alarm came from the single-column test. There was one in forty clean datasets of those two sizes and three in twenty with a thousand rows, because a genuinely good column can also trigger this test. **M** When that warning appears, investigate where the column came from before discarding it.

The minimum battery consists of six tests and fits in one function in Appendix B.

1. **Permuted target.** Shuffle the target and run the entire pipeline from encoding through ensembling. The result must match chance.
2. **Single column.** No single column should account for almost all the performance.
3. **Group folds.** If the score drops, the model recognizes individuals.
4. **Time split.** If the score drops, the rule ages.
5. **Training versus test.** Identify parts of the test set that the model has seen little of.
6. **Seeds.** Change only the random draw and measure how far the score moves.

Passed all six? If the decision is costly, try four more attacks. Score each slice, such as a region, value range, or rare class, and inspect the worst one alongside the average. Perturb the inputs by replacing 5% of values with values from other rows or removing one column at a time to find fragile dependencies. Simulate the leaderboard by splitting your out-of-fold predictions into public and private subsets a thousand times to see how often the models change order. Finally, run a premortem. Imagine a terrible final result and write down the most likely cause. The first one you write down is often the one you have yet to test.

> **Gate 9**
>
> All six tests passed, or you know exactly why a test failed and how you addressed it. The worst slice is acceptable. The order of the finalists holds up under the simulated leaderboard.

## 5.12 Phase 10. Decide and deliver

The final decision calls for a cool head and rules written days in advance. Freeze the candidates two days before the deadline. Anything that appears on the last night has missed Phase 9.

Choose two submissions that fail for different reasons. Selim Seferbekov did this in the deepfake detection challenge. One entry used an averaging heuristic tuned to the public leaderboard. The other was conservative and trained with heavy augmentation that destroyed the easy clues. The first finished tenth on the private leaderboard. The second came third, which became first place in the final standings. [37] **R** **M** James Day submitted one version with the shift correction and one without it in case the private test was already correct. [34]

| Situation | First choice | Second choice |
|---|---|---|
| Validation and leaderboard agree | Best ensemble by combined score | Same ensemble without the boldest adjustment |
| They disagree and validation is convincing | Best by validation | Simple model that is stable across windows |
| They disagree and the leaderboard is convincing | Best by leaderboard, with few attempts | Best by validation |
| Neither is convincing | Conservative model, many seeds | Opposite hypothesis about the shift |

<!-- page 30 -->

Once everything is locked, retrain on 100% of the data. With more rows, increase the tree count by a factor of k/(k − 1), which gives 25% more trees with five folds. **P** Run several seeds and average the results. For time series, retraining through the last available date usually matters more than any other adjustment.

Rehearse inference on a dataset larger than the public one, with time to spare. The best submission from hyd exceeded the time limit on the last update. He avoided losing everything only because his code skipped retraining after a certain time. [43] **R** Put that safeguard in your code too.

> **Gate 10**
>
> Both choices are documented, including the hypothesis each represents. The package runs from scratch in a clean environment within the time and memory limits and reproduces the same result.

## 5.13 Phase 11. After the deadline

The week after the competition ends is the most valuable and the most often wasted. Read the top ten teams' accounts. For every idea you missed, identify the phase where it should have emerged. Reimplement one. Keep anything general in your library.

If the model goes into production, work starts again under a different set of rules. Chapter 12 covers them.

## 5.14 How much time to give each phase

A typical competition lasts two to three months. The schedule below is a starting point for eight weeks. **P** Its most unusual feature is the time reserved for auditing, which nearly everyone sacrifices.

![Figure 5.7](figures/figure-5.7.svg)

**Figure 5.7.** An eight-week schedule. Run the stress tests early and again at each milestone. Avoid leaving them until the end.

<!-- page 31 -->

# 6 The same blueprint for every type of problem

All twelve phases apply to any kind of data. The challenge lies in a different place each time. In tables, it is usually in the features. In images, it is in pretraining and augmentation. In reasoning problems, it is in the process for generating examples. Before choosing tools, look at what the winners themselves say they used in each field.

| Technique | Tables (34) | Time series and finance (12) | Images and video (79) | Text (34) | Audio (10) | Signals (17) | Molecules and proteins (11) | Reasoning and agents (26) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Boosted trees | 58 | 82 | 8 | 14 | 3 | 21 | 30 | 1 |
| Transformer | 23 | 19 | 26 | 71 | 10 | 15 | 39 | 24 |
| Language model | 1 | 0 | 3 | 40 | 7 | 10 | 12 | 53 |
| Model ensembling | 64 | 78 | 84 | 78 | 90 | 69 | 76 | 22 |
| Multiple stages | 15 | 14 | 31 | 26 | 32 | 21 | 24 | 17 |
| External data | 15 | 7 | 20 | 21 | 47 | 8 | 24 | 8 |
| Synthetic data | 3 | 0 | 7 | 15 | 3 | 18 | 6 | 14 |
| Pseudo-labels | 5 | 0 | 23 | 22 | 58 | 17 | 21 | 0 |
| Distillation or soft labels | 2 | 0 | 7 | 25 | 30 | 6 | 6 | 24 |
| Custom pretraining | 1 | 3 | 3 | 22 | 17 | 0 | 12 | 3 |
| Augmentation | 12 | 28 | 66 | 24 | 90 | 42 | 39 | 21 |
| Weighting and resampling | 7 | 12 | 24 | 7 | 55 | 4 | 15 | 3 |
| Group or time folds | 20 | 33 | 5 | 12 | 0 | 13 | 0 | 3 |
| Target transformation | 7 | 22 | 1 | 0 | 0 | 4 | 6 | 0 |
| Domain knowledge | 15 | 0 | 4 | 4 | 5 | 19 | 30 | 12 |
| Test-time training | 0 | 17 | 1 | 2 | 0 | 0 | 0 | 1 |
| Test-time augmentation averaging | 2 | 3 | 32 | 11 | 35 | 10 | 9 | 1 |
| Postprocessing | 28 | 25 | 39 | 39 | 67 | 33 | 24 | 3 |

![Figure 6.1](figures/figure-6.1.svg)

**Figure 6.1.** The tools change with the task. Each cell shows the percentage of podium finishers' accounts mentioning the technique from 2019 to 2026. Each competition carries equal weight. Parentheses give the number of competitions.

Three patterns stand out. **M** Trees dominate tables and time series, appear occasionally in molecules and signals, and nearly disappear in images, audio, and agents. Ensembling is routine everywhere except in reasoning and agents, where the effort goes into generating examples and verifying answers. And audio is home to pseudo-labels because recorded sound is plentiful and skilled annotators are scarce.

The table below shows where I would start in each case. It summarizes the accounts cited in this document and the original report's table by modality. **P**

<!-- page 32 -->

| Type | How to split folds | First version | What often makes the difference | Common mistake |
|---|---|---|---|---|
| Tables | Entity or time split | Boosting with standard parameters | Entity-level features, reformulated target, network combined with trees | Encoding outside the fold |
| Time series and finance | Rolling windows with an embargo | Seasonal repetition, then global boosting | Recent window, retraining, stability across windows | Validating only in a quiet period |
| Images and video | Patient, location, scene, or device | Pretrained network at low resolution | Cropping the region of interest, resolution, augmentation | Same person on both sides |
| Text | Author, topic, or prompt | Fine-tuned small encoder | Large teacher training a small student | Training on data already in the test set |
| Audio | Location and recorder | Spectrogram through an image network | Noisy pseudo-labels, dedicated model for rare classes | Validating on clean audio and predicting in the field |
| Signals and sensors | Person or equipment | Window statistics with boosting | Model of the phenomenon, simulation, sensor correction | Ignoring collection defects |
| Molecules and proteins | Chemical or structural family | Pretrained representation with boosting | Clean external data, search for known structures | Random split placing related examples on both sides |
| Recommendation | Hold out the last week | Popular items and user history | Diverse candidates, then reranking | Measuring only the second stage |
| Reasoning and agents | Task category | Open model with a good prompt | Programmatically verified examples, code execution | Looking only at the average across categories |
| Games and optimization | Vary opponents and instances | Simple rule or greedy search | Self-play, symmetry, accelerated search | Training against one opponent |

## 6.1 Tables

In tabular problems, gains come from features and target design. The 2024 Home Credit winner, yuuniee, compared the two most common approaches and left a useful number. Validation gains from parameter tuning had little relationship to the leaderboard. Gains from features tracked it closely. Differences up to 0.005 also failed to hold up, while those above 0.01 did. [49] **R** That is the Phase 2 gain threshold, learned the hard way. He points out that winning also took a trick involving the metric, described separately.

In the 2025 post-transplant survival challenge, minerppdy split the problem in two. A classifier estimated whether the event would occur. A regressor ranked times using only cases in which it occurred. A simple function combined the two. He also noticed that the best tree depth was 2, something he had rarely seen, and inferred that there were few interactions to discover. That explained why networks tied with trees. [50] **R** Read optimal parameters as a diagnostic. They tell you what kind of structure the data contain.

## 6.2 Time series

A review of six forecasting competitions found that the winners made 27% to 74% less error than the naive baseline. Every winner used a global model trained on all series at once.

<!-- page 33 -->

The Favorita winner left out years of history and trained on one, three, or five months. [51] **L** Chapter 9 shows why this works. When older data follow a different rule, more data can mean less information.

The same review puts another popular recommendation in perspective. Some advise training one model for each step of the forecast horizon. The Favorita winner did that, but several other high finishers used a different approach. Start with a single model and include the step as a feature. Split the models later if errors by horizon warrant it.

## 6.3 Images and video

The most common approach goes from coarse to fine. In the 2025 aneurysm challenge, tomoon33 first ran a lightweight model over the entire scan at low resolution just to locate the relevant region. He then segmented the vessels with two detailed models, one balanced and the other trained to miss as little as possible. The final classifier received the crop with the vessel map already included. Before any of this, he had removed about sixty scans with orientation or file defects. [52] **R**

In their work locating particles in tomographic scans, Christof Henkel and Eugene Khvedchenya split the folds by experiment and tuned each fold's threshold on the predictions from the other six. They also had two network families whose outputs used incompatible scales. They replaced each value from the second family with the value of the same rank in the first, then averaged. [53] **R** It takes three lines of code and works for any ensemble with conflicting scales.

## 6.4 Audio

A spectrogram turns sound into an image, so nearly the entire previous recipe applies. The challenge is that training data feature one animal per recording, usually with clean audio, while the test set contains the whole forest. Nikita Babych won both the 2025 and 2026 editions of BirdCLEF by addressing that gap.

In 2025, simply adding pseudo-labeled field recordings to the training data failed. What worked was mixing equal parts clean and field audio in the same clip and randomly switching off blocks of the network. His explanation is compelling. A student given the teacher's exact input learns only to repeat the teacher, errors included. A harder input forces the student to find what remains stable in the signal. [54] In 2026 he built two validation sets, one for unseen locations and another covering as many species as possible. He tuned postprocessing on these sets without probing the leaderboard. [55] **R**

## 6.5 Text

Since 2024, the most common design has paired a large teacher with a small student. The LMSYS winner trained models with 70 billion parameters across five folds, saved their out-of-fold probabilities, and taught a 9-billion-parameter model that fit within the time limit to imitate them. He then averaged the LoRA weights across the five folds, yielding a single model that cost one-fifth as much to run. [56]

<!-- page 34 -->

Six months later, the pair who won WSDM repeated the idea with one extra precaution. They reread examples where the teacher disagreed most strongly with the annotator, because that was where the incorrect labels were. [57] **R**

## 6.6 Reasoning and coding agents

The 2026 Nemotron challenge prohibited running programs at test time. The three members of NullSira, each winning gold for the first time, began by deciding what the model should memorize and what it should calculate. They generated 220,000 problems programmatically, with a solver writing out the steps, and represented bits in hexadecimal to fit the reasoning within the text limit. [58] **R** NVIDIA, the organizer, reached similar conclusions after studying the top teams. Verified reasoning mattered more than volume, and the average score concealed categories where results worsened. [59] **L**

When the competition allows code execution, use it. In the 2026 ARC-AGI-2, Yi-Chia Chen used two agents that independently solved the same task and a third that opened both solutions, ran the programs, and decided. [60] **R** This puts the separation of building and auditing inside the machine.

One caution applies when learning from these competitions. The AIMO-3 winner ranked 1,527th on the public leaderboard. [61] **M** When the test is short and the model samples part of its answer randomly, luck plays a large role. The winner's technique may fall short of the best available one.

## 6.7 Recommendation

The catalog is too large to rank in full. Select candidates first and rank them afterward. In OTTO, mrkmakr fed roughly 1,200 candidates per session to a boosted ranking model, drawing on user history, items viewed together, and a network. He published the effects of removing each component. The full solution scored 0.588. Without the network, it fell to 0.583. The network alone scored 0.515. [62] **R** To test ideas quickly, he trained on 5% of the data and evaluated on another 10%.

In H&M, senkin13 and his partner trained on six weeks and validated on the last one. They spent the early part of the competition solely on increasing the number of hits among each person's hundred candidates. [63] **R** The logic is unforgiving. No later model can recover an item that never made the candidate list.

## 6.8 Signals, sensors, and molecules

Anyone measuring the physical world should question the instrument. In the 2025 wrist-sensor gesture competition, the winning team removed participants who wore the device incorrectly from training and mirrored left-handed participants' data to resemble right-handed data. [64] **R**

In that year's RNA structure challenge, john earned his first win without a graphics card for training. He studied the metric, which rewarded overall shape and tolerated local errors. He studied the field's history, which showed the benefit of copying the geometry of similar known structures. He chose that approach on day one.

<!-- page 35 -->

He spent ninety days improving the search and left sequences beyond the copying method's reach to an open model. [65] **R** The domain literature came before the architecture.

## 6.9 Games and optimization

In games, you generate data by playing. Flat Neurons won Lux AI 2025 with reinforcement learning through self-play and an auxiliary task of predicting the positions of unseen enemies. [66] Pure optimization calls for search. Jeroen Cottaar won Santa 2025 with a genetic algorithm and a GPU relaxation step. His insight was to impose half-turn symmetry when the number of pieces was even, cutting the search in half. He spent about $250 on rented computing power. [67] **R**

## 6.10 What keeps recurring

Read the cases in sequence and the same actions emerge across different techniques. Someone looked at the raw data, spared the model from learning what could be supplied directly, and measured results with the right split. If your problem fits none of the rows in the table, start with those three questions and return to Phase 0.

<!-- page 36 -->

# 7 What to do when something goes wrong

Use this chapter as a reference. Start with the symptom, identify the most likely cause, and confirm it before acting. The confirmation column matters most. In machine learning projects, much of the wasted time comes from treating a symptom based on the wrong diagnosis.

### The scores disagree

| Symptom | Likely cause | How to confirm | What to do |
|---|---|---|---|
| Excellent validation score right away | Leakage | Permuted target and single-column tests | Redo preprocessing inside the fold. Remove the suspect column and measure again. |
| High validation score, much lower leaderboard score | Folds fail to mimic the test set | Group folds, time split, training versus test | Rebuild folds using Figure 5.2. If the test set really differs, see Chapter 9. |
| Validation improves, leaderboard stays flat | Gain smaller than the noise | Compare with the Phase 2 threshold and change the seed. | Revert. Look for ideas with larger effects. |
| Validation falls, leaderboard rises | Small public set or a poorly represented test slice | Count public rows and score each slice. | Require a hypothesis before pursuing it. Keep it as a second choice. |
| Leaderboard fluctuates unpredictably | Jagged metric or tiny public set | Submit the same model with another seed. | Base the decision on loss and validation. |
| Score varies widely across seeds | Small dataset or noisy labels | Five seeds by five folds | Compare averages across three seeds. Average model weights. |
| One fold stands out | Different period, group, or batch | Read the rows in that fold. | Treat it as a preview of what could happen on the test set. |

### The model stalls

| Symptom | Likely cause | How to confirm | What to do |
|---|---|---|---|
| Keeps missing the same type of case | Inadequate representation | Read fifty errors. | Build the missing feature or a separate stage for that case. |
| Thousands of features, flat score | Too much noise | Remove blocks and compare the effect with the threshold. | Prune by block, checking consistency over time. |
| Boosting and a network tie | Good news | Check error correlation. | Combine them. |
| The ensemble adds nothing | Nearly identical errors | Run `vale_somar`. | Keep the algorithm and change the representation or target. |
| Stacking helps validation and hurts the leaderboard | The second level learned noise | Fewer than twenty validation rows per model | Return to Caruana or average only the best models. |
| Out of ideas | Fine-tuning minor details | The log shows only gains below the threshold. | Read about similar competitions, reformulate the target, or ask an agent for new architecture hypotheses. |

### Rare or unusual data

| Symptom | Likely cause | How to confirm | What to do |
|---|---|---|---|
| Few positives and terrible F1 | Threshold of 0.5 | Precision-recall curve | Tune the threshold out of fold. See Chapter 8. |
| Good ranking and poor probabilities | Resampling or strong regularization | Calibration curve | Correct for prevalence or use isotonic regression. |

<!-- page 37 -->

| Symptom | Likely cause | How to confirm | What to do |
|---|---|---|---|
| Test class absent from training | Open-world setting | Check the problem definition. | Use a novelty detector plus two models, or a similarity search. |
| Category with three rows | Unstable mean | Count rows per level. | Smooth toward the overall mean and group rare levels. |

### The world has changed

| Symptom | Likely cause | How to confirm | What to do |
|---|---|---|---|
| Test data more recent than training data | Drift | Time split | Use a recent window and retrain. See Chapter 9. |
| Adversarial validation near 1 | Date, identifier, or new region | Inspect one column at a time. | Remove identifiers. Convert to ranks within each date. |
| Nonzero mean residual near the end | Level shift | Mean residual by period | Predict the difference. Correct the mean cautiously. |

### Extra data and delivery

| Symptom | Likely cause | How to confirm | What to do |
|---|---|---|---|
| Pseudo-labels help validation and hurt the leaderboard | The teacher saw the fold | Audit who generated each label. | Use the per-fold protocol in Phase 6. |
| External dataset makes everything worse | Different label definition | Compare external labels with your predictions. | Rescale, filter, and assign weights. |
| Obvious augmentation makes things worse | The label fails to follow the transformation | Apply it to one example and inspect it. | Correct the label, as Koda did with the half pixel. |
| Inference exceeds the time limit | Heavy ensemble | Time each stage. | Distill, quantize, order by size, and impose a time cutoff. |

<!-- page 38 -->

# 8 When data are scarce

Poor representation can mean three different things. A class can be rare in a large dataset. The entire dataset can be small. Or the test set can contain something training never showed. Each calls for a different remedy, and confusing them accounts for much of the frustration.

| What is missing? | First steps | Next step or safeguard |
|---|---|---|
| Positives in a large dataset | Train without resampling. Evaluate with PR-AUC and loss. Tune the threshold out of fold. | If the data will not fit, downsample negatives to a 1-to-10 ratio and correct for prevalence. |
| Rows in a small dataset | Use a simple, regularized model. Repeat and average many times. Make few decisions. | Try pretraining, a clean external dataset, or a tabular foundation model. |
| Classes found only in the test set | Try a novelty detector, similarity search, or synthetic data for the class. | Validate by hiding entire classes from training. |

**Figure 8.1.** Three kinds of scarcity, three approaches.

## 8.1 A rare class in a large dataset

Almost everyone's first instinct is to balance the classes. I tested that approach with 60,000 rows and 1% positives, repeating the experiment across six datasets. **M**

![Figure 8.2](figures/figure-8.2.svg)

**Figure 8.2.** Balancing classes failed to improve ranking. Tuning the threshold fixed the F1 problem. Boosting on simulated data with 1% positives. The vertical line marks the untreated model. Bars show the standard deviation across six datasets. The middle panel compares raw and prevalence-corrected probabilities. The right panel compares a threshold of 0.5 with one selected on separate data.

<!-- page 39 -->

Without any treatment, the model achieved a PR-AUC of 0.176. Undersampling at one to ten yielded 0.175 and oversampling yielded 0.179. Both differences were smaller than the variation across datasets. Class weighting brought the score down to 0.165. SMOTE and aggressive one-to-one undersampling did substantially worse, at 0.135 and 0.110. F1 was 0.10 with a threshold of 0.5 and rose to 0.24 when the threshold was chosen on separate data. Imbalance barely affected the model. It affected the decision.

The result agrees with a 2022 study that included strong classifiers in the comparison. It concluded that balancing helps weak classifiers while leaving strong classifiers' predictive performance unimproved. [68] **L**

Resampling remains useful when the dataset exceeds available memory. Reducing the negatives to a one-to-ten ratio cost nothing in this experiment. In that case the predicted probabilities are inflated and need the following correction.

    p′ / (1 − p′) = [p / (1 − p)] · [π / (1 − π)] / [πₐ / (1 − πₐ)]

Here π is the true positive prevalence and πₐ is the prevalence in the training sample. After correction, log loss fell from 0.081 to 0.037, matching the model trained without downsampling.

Neural networks are a special case. With small batches, one positive in a thousand means entire batches with no positives. The ISIC 2024 winner had 393 malignant lesions among 401,000 images. He built evenly balanced batches for the networks and used a different recipe for boosting on top of their predictions. [15] **R** He also added noise to the out-of-fold predictions before passing them to boosting because early stopping made them too optimistic.

When the rare class lacks variation, augmentation has to respect what is known about the problem. In the Santander transaction challenge, the columns were almost independent. The winning pair shuffled each column's values among the positives. That produced sixteen new positives for every real one without inventing anything the data could not support. [69] **R**

## 8.2 Many classes, few with enough examples

In catalogs of products, species, or landmarks, most classes have only a handful of examples. SeungKee Jeon won the 2020 landmark retrieval competition with a sequence that became a reference. He trained first on clean data and then on the full noisy dataset with 203,000 classes. He gradually increased resolution and weighted the loss by the inverse logarithm of the count for each class. At the end, he doubled the weight on clean images. [70] **R** The logarithm is the crucial detail. Weighting by the inverse raw count would let classes with a single example dominate training.

For categorical columns in tables, the equivalent idea is smoothing. The target mean for a category with three rows carries little information and should be pulled toward the overall mean.

    ŷ_c = (n_c ȳ_c + m ȳ) / (n_c + m)

Choose m between 5 and 100 on validation. The smaller n_c is, the more the category borrows strength from the full dataset.

<!-- page 40 -->

## 8.3 When the entire dataset is small

The 2023 ICR competition had 617 training rows and 6,430 teams. The correlation between the public and final leaderboards was zero. **M** The winner, room722, used a single network architecture with feature selection and dropout as high as 0.75. He repeated each of the ten folds ten to thirty times, kept the two best models from each fold, and reweighted the probabilities. Engineering features made things worse. [71] **R** He says he got lucky, and he did. Every choice he made also reduced variance.

With fewer than a thousand rows, the arithmetic of Chapter 4 takes over. Almost no fine-tuning is distinguishable from chance. Make a few big decisions, bring in outside knowledge, and average many similar models. This is also where tabular foundation models deliver their biggest gains.

## 8.4 What never appeared in training

In the Bengali handwriting challenge, the test set contained characters missing from training. The winner built a three-part system. A detector decided whether a character was familiar. If it was, a conventional classifier supplied the answer. Otherwise, a generative network converted the handwritten character into something that looked like a printed font and passed it to a model trained exclusively on fonts. [72] **R**

Raja Biswas faced the text version of this problem in 2024, when the test set included previously unseen mathematical misconceptions. He turned classification into retrieval because a system that compares descriptions can pick a class it has never seen. He also generated synthetic examples of the missing classes. [35] **R**

The common lesson concerns validation. If the test set will contain new classes, hold out entire classes during validation. Otherwise, you measure memorization and call it generalization.

<!-- page 41 -->

# 9 When the world changes

You trained on 70% of the data and will be judged on the 30% you have never seen. If both portions come from the same random draw, validation does the job. The interesting case is the other one. Time has passed, the population has changed, or the rule has reversed. First find out which happened. Each calls for a different response.

**What changed between training and testing?**

| Question | The inputs | Target prevalence | The rule |
|---|---|---|---|
| What changed? | The rule is unchanged, but one kind of case appears more often. | Positive cases became more or less common. | The same input now means something different. |
| How can you tell? | Compare training and test data one column at a time. | Compare the mean test prediction with the training rate. | Split by time and check consistency by column. |
| What can you do? | Create training data that resemble the test set, weight rows, or rank within dates. | Correct for prevalence. If labels are unavailable, estimate it from predictions. | Use a recent window, retrain frequently, keep the model simple, and hedge with two choices. |

**Figure 9.1.** Diagnosing change. Only the change on the left shows up in adversarial validation.

## 9.1 When the inputs change

The best response I found in the archive came from Kyle Boone in the 2018 PLAsTiCC challenge. The training objects were nearby, bright, and well observed. The test objects were distant, with many gaps in the observations. Boone deliberately degraded the training data. He took each well-measured object and created up to forty poorer versions, adding distance, gaps, and instrument noise while keeping every version in the same fold. He ended up with 270,000 examples resembling the test set and won with a single LightGBM model. [73,74] **R**

Team Watercooled applied the same principle differently. Models with identical local scores had very different public scores. The team inspected the images where the models disagreed, one at a time, and found a type of S-shaped signal unique to the test set. They wrote a generator for that signal and injected it into 1% of the training data. [36] **R** Remember the method. It works across domains. Compare two models that validation rates equally and the leaderboard ranks differently, then study the cases where they disagree.

When the difference lies in just a few columns, the remedy can be simple. nyanp replaced volumes that grew over time with their ranks at the same instant. The level disappears and the relative information remains. [17]

<!-- page 42 -->

## 9.2 When target prevalence changes

If the fraud rate doubles and everything else stays the same, predictions still rank cases correctly but the probabilities are too low. If you know the new rate, use the correction formula from the previous chapter. Otherwise, estimate prevalence from the predictions themselves and the confusion matrix measured during validation. [75] **L**

James Day faced a version of this problem with a continuous target and left an example of an honest investigation. He suspected that the test labels had shifted. He submitted the same prediction with one-tenth of its standard deviation added and then subtracted. With no shift, both changes should have hurt equally. One improved the score. He modeled the curve, estimated the shift, and corrected it. His private score went from 0.089 to 0.075. [34] **R** Outside competitions, you can do this with a small sample of recent labels, which usually costs much less than you might expect.

## 9.3 When the rule changes

This is the dangerous case because you cannot detect it from the inputs alone. I simulated a hundred time blocks under three scenarios. The rule stayed fixed, drifted slowly, or broke abruptly ten blocks into the test period. **M**

![Figure 9.2](figures/figure-9.2.svg)

**Figure 9.2.** When the rule stays fixed, retraining changes nothing. When the rule moves, it changes everything. R² over the forty blocks following training. The light dots represent the four simulations and the dark dot represents the mean. The dashed line shows the score promised by shuffled validation.

Three findings stayed with me. When nothing changes, discarding the past or retraining costs very little, so insurance is cheap. When the rule drifts, retraining on a recent window took R² from 0.55 to 0.70. When the rule broke, the fixed model did worse than predicting the mean, scoring −0.21. Retraining on a window brought it back to 0.32.

The fourth finding is the most uncomfortable. When the rule broke, both shuffled validation and a time split had promised 0.56. No validation on the past can see a break that has yet to happen. The only protection is the ability to adapt afterward.

### Evidence from real competitions

hyd won two forecasting competitions with data arriving after the deadline, one from Optiver and the other in energy, and published the gain from each component. [32,43] **R**

<!-- page 43 -->

| Private test error | No retraining | Retrained once | Retrained several times |
|---|---:|---:|---:|
| Optiver, CatBoost alone | 5.4523 | 5.4291 | 5.4165 |
| Optiver, three-model ensemble | 5.4438 | 5.4157 | 5.4030 |
| Energy, XGBoost alone | 55.62 | 54.13 | 54.12 |
| Energy, XGBoost and GRU | 53.66 | 52.48 | 52.31 |

At Optiver, going from one model to three without retraining cut error by 0.009. Retraining the ensemble cut it by 0.041, more than four times as much. He understood the trade-off and acted on it. He stopped adding models to climb the public leaderboard and spent his runtime updating a few models many times.

## 9.4 A recipe for financial time series

A field in which change is the norm deserves its own discussion. The winning write-ups from Optiver, Jane Street, and Ubiquant reveal a consistent pattern. **R**

1. **Split folds by date, with an embargo.** The 2021 Jane Street winners used five time splits with a 31-day gap between training and validation. [27] The gap must cover the target window and the features' memory.
2. **Keep the history short.** That team dropped the first 85 days because the features had different variances. The Ubiquant winners trained only on the final segment of the dataset. [76]
3. **Make everything relative.** Use ranks and means within each date, subtract the market mean from the target, and constrain the weighted sum of outputs to zero.
4. **Use a few very different model families.** Apply boosting to features and a network to the sequence, with the same set of variables.
5. **Put stability first.** The Ubiquant winners left out models that helped on the leaderboard but fluctuated across folds.
6. **Build retraining into the code**, with a time limit.

There is a limit worth respecting. nyanp gained a great deal from nearest neighbors because recovering the time order let him use information from later instants. He cautions that this would be impossible in a live operation. [17] A finance competition rewards a good description of the test period. A trading desk must also account for costs, capacity, and execution, none of which appear in the metric.

## 9.5 The adaptation plan

For any system that must operate over time, make four decisions before release. Which training window will you use and why? How often will you update the model? What signal will trigger an unscheduled update? Which simple model will take over if the main one goes haywire? The fallback model is the easiest of the four to forget and the most reassuring when the alarm goes off.

<!-- page 44 -->

# 10 Grandmasters with very different techniques

The original report introduced ten people who, with a few exceptions, play variations of the same game. Here are twelve others, chosen because their routes to victory barely overlap. Each holds the Competitions Grandmaster title. Their records come from Meta Kaggle as of December 22, 2026. **M** The descriptions come from their own write-ups. **R**

### Guanshuo Xu

**wowfattie · 29 golds · 6 first-place finishes, all solo**

**Choose the estimator before the model.** Xu treats validation as a statistics problem. In each competition, he asks which available measure has the least bias and variance, and accepts that the answer can vary. When he had to rely on the leaderboard in 2019, he reduced his degrees of freedom. He evaluated models in pairs with different seeds and selected epoch counts in increments of five to avoid chasing noise. [45] In medical imaging, he uses two stages. One network summarizes each slice and another reads the sequence of summaries, always after cropping the region of interest. [77] Above all, borrow the question.

### Michael Jahrer

**mjahrer · 16 golds · 4 first-place finishes**

**Learn a representation without labels.** Jahrer dislikes engineering features and built a method to avoid it. He standardizes each column by rank and then transforms it into a Gaussian, a process he calls RankGauss. He corrupts a row by swapping 15% of its values with values from other rows, trains a wide network to undo the damage, and uses its hidden activations as inputs. He puts the test rows to use because the method needs no labels. He repeated the entire procedure without them as a check, and the private score barely changed. [26] Try this with a dense, anonymous numeric table and plenty of unlabeled data. Avoid it on small datasets.

### nyanp

**nyanpn · 6 golds · winner of Optiver Volatility**

**Use nearest neighbors to generate features.** After recovering the time order, nyanp realized that the useful information went beyond the next instant. He just needed to find similar situations. For each moment, he found the 2, 3, 5, 10, 20, and 40 nearest moments by price, volatility, or volume and computed means within those groups. He did the same across assets, then combined both dimensions. This produced 360 of the 600 features and cut error from 0.21 to 0.19. [17] Try it whenever there is a natural measure of similarity. Use only past neighbors in real applications.

<!-- page 45 -->

### hyd

**hydantess · 15 golds · 3 first-place finishes, all solo**

**Trade ensemble size for updates.** hyd's models are fairly conventional. What sets him apart is how he spends runtime. A boosting model examines a row, a recurrent network examines a sequence, and a transformer examines relationships among assets. All use the same 300 features. The remaining budget goes to retraining during the test. He loads one day of data at a time to fit in memory. [43] Try this whenever conditions change faster than the test period elapses.

### SeungKee Jeon

**keetar · 6 golds, all solo · 2 first-place finishes**

**Simplify the architecture to fit more data.** Jeon enters few competitions and enters to win. He cuts expensive components until there is room for more history or higher resolution. Single-query attention gave him access to 1,728 steps with five variables. [28] Staged training moved from clean to noisy data and from small to large images. [70] Borrow the order of his questions. Before enlarging the model, check what data it has to leave out.

### Dmitry Gordeev and Philipp Singer

**dott and Psi · 18 and 38 golds · 5 and 10 first-place finishes**

**Design the network around the geometry.** The Zoo duo began the NFL problem by describing the scene in sentences. Who runs, who pursues, and who blocks? Each sentence became an operation. Because player order is irrelevant, they used identical convolutions for everyone and aggregated at the end. They optimized the metric directly using a cumulative distribution. [20] Write out the scene before choosing the layer. Singer has the most first-place finishes on the platform, spanning remarkably different domains.

### Selim Seferbekov

**selimsef · 17 golds · 4 first-place finishes**

**Destroy the easy clue.** The risk in the fake video challenge was clear. The private test set would include forgery methods nobody had seen. Seferbekov used a simple frame classifier and focused his effort on aggressive augmentation. He erased half the face, the eyes, the nose, or the mouth so the model could never rely on a single cue. [37] Try this when the test environment is more varied than training. To find the right augmentation, ask which shortcut the model is taking.

### idle_speculation

**speculation · 9 golds · 4 first-place finishes, 3 solo**

**Solve the hidden equation.** The Expedia dataset gave distances between users and hotels without revealing their locations. He realized that enough distances determine positions. He scattered points at random on a sphere and adjusted their coordinates by gradient descent until the distances matched, with a mean error of 1.8 miles. Only then did he treat the rest as a ranking problem, expanding each booking into a hundred candidates. [78] Try this when a column is a function of something hidden. Inverting the function can be more valuable than asking the model to memorize it.

<!-- page 46 -->

### Jun Koda

**junkoda · 5 golds · 2 first-place finishes, both solo**

**Start with physics. Add a network later, if at all.** Koda won the continuous gravitational wave search by summing signal energy along 4,000 possible trajectories, each with thousands of frequencies and slopes, over five GPU days. He used no network at all. [29] In aircraft contrail segmentation he did the opposite, using a standard network. The win came from noticing broken symmetry and correcting the target. [18] Ask which symmetries the phenomenon respects, and question the data when they violate those symmetries.

### Jeroen Cottaar

**jeroencottaar · 7 golds in 14 competitions · 3 first-place finishes**

**Express what you know as a distribution.** The current runner-up in the rankings reached the top with a tool few others there use. He describes noise, sensor drift, and the phenomenon as probability distributions, learns a handful of parameters by maximum likelihood, and lets Bayes' rule handle inference. Only at the end does he allow a round of empirical adjustments to please the metric. He calls it what it is, a hack. [30] Try this when the mechanism is known, data are scarce, and you need well-quantified uncertainty.

### James Day

**jsday96 · 6 golds · 2 first-place finishes, both solo**

**Treat labels as dirty data.** Day works in fields where labels come from many laboratories. His cleaning method appears in Phase 6 and his investigation of a shift in Chapter 9. When data were scarce, he simulated the phenomenon. Skeptical of the simulation results, he trained 41 models to predict them and used the prediction as a feature. [34] Try this in chemistry, medicine, credit, or any field where the target is a measurement with a history.

### tascj

**tascj0 · 23 golds · 4 first-place finishes · ranking leader**

**Turn systems engineering into a statistical advantage.** tascj rewrites whatever it takes to train and serve models others cannot. In the MAP challenge he fine-tuned models with 32 billion parameters on a single GPU and ran them layer by layer on 16 GB cards, reading the next layer from disk while the current one ran. The same discipline shows in his measurements, where he repeats seeds before drawing any conclusions. [22] Treat hardware limits as design constraints and resist using them as excuses.

## 10.1 Five more competitors worth studying

Isaiah Pressman excels at agent challenges using reinforcement learning through self-play. In Orbit Wars he trained a 200-million-parameter transformer for 15 billion steps with a raw representation and no imitation. [16] Raja Biswas turns classification into retrieval followed by three progressively larger rerankers fed curated synthetic data. [35] Mathias Müller, known as Faron, published the exact expected F1 calculation for Instacart, an example of decision theory replacing trial and error. [44]

<!-- page 47 -->

Owen Zhang, a former number one, popularized encoding that excludes the row itself and adds noise. As early as 2015 he recommended submitting one model that favored the leaderboard and another that favored validation. [79,80] And c-number moves from satellites to quiz games with the same approach. He studies the data generator, estimates probabilities, and optimizes the move. [81,82] **R**

## 10.2 Winners without the title

Some of the most original ideas in the archive come from people with fewer than five golds. They deserve a separate list so we give the Grandmaster title only to those who hold it.

| Who | Where they won | Idea |
|---|---|---|
| Kyle Boone | PLAsTiCC, 2018 | Degrade training data until they resemble the test set. [73] |
| Arthur Suilin | Wikipedia Traffic, 2017 | Feed a recurrent network the value from one year ago and the value from one quarter ago, in place of an attention mechanism. [83] |
| icecuber | ARC, 2020 | Search exhaustively in a language of 142 transformations, without learning. [84] |
| YeonJun In | M5, 2020 | Choose a model by variation across windows as well as the mean. [21] |
| Ilya Novoselskiy | ISIC, 2024 | Use a paired test to decide which changes to accept. [15] |
| deoxy | Bengali.AI, 2020 | Combine novelty detection with translation between domains. [72] |

## 10.3 What they have in common

Side by side, the methods seem unrelated. One person sums energy along trajectories, another shuffles cells in a table, and a third erases noses. What recurs comes before the technique. Each starts with a question about how the data came to be, turns the answer into structure, and measures skeptically. That is the essence you asked for, and it applies to any field.

<!-- page 48 -->

# 11 Revisiting the Grandmasters in the original report

The report devoted considerable space to ten names, with good reason. Here I keep what held up and replace the biographies with a lesson from each case. Philipp Singer, the tenth, appeared alongside Dmitry Gordeev in the previous chapter. Gold medals and wins come from Meta Kaggle as of December 22, 2026. **M**

### Gilberto Titericz, Giba

**titericz · 67 golds · 8 first-place finishes**

**Stay consistent and build your own library.** An electronics engineer who worked at Siemens, Nokia, and Petrobras, Titericz began studying data on his own in 2008 to improve his stock market results. [24] He entered 286 medal competitions, more than anyone else in this document. At Otto, he and Semenov built three levels. The first held 33 models, always on the same folds. The second held three models. A weighted average came last. Local validation tracked the leaderboard so closely that they could discard useless models without submitting them. [41] In the 2018 Santander competition, he spotted the time series hidden in anonymous columns. [85] **R** Borrow his fifteen hours a week and his personal library, which he updates after every competition.

### Christof Henkel, Dieter

**christofhenkel · 55 golds · 9 first-place finishes**

**Carry ideas across domains.** His wins span landmarks, autonomous driving, forest sounds, radio signal searches, sign language, particle tomography, and mathematics. **M** When he won landmarks solo in 2021, he opened his write-up by crediting the source of each idea he reused, starting with the previous year's second- and third-place finishers. [86] **R** In AIMO-2 his team trained on 540,000 problems and 3.2 million long solutions. [5] **L** Read the top entries from the previous edition before joining, and give credit.

### Shubin Dai, bestfitting

**bestfitting · 42 golds · 5 first-place finishes, all solo**

**Choose models with a steadier measure than the official metric.** In the 2019 Human Protein Atlas competition, Dai noticed that F1 varied with the threshold, which depended on the distribution of each dataset. He began comparing models by loss and holding the predicted proportion of each class fixed. He also removed about six thousand duplicate images from the external dataset after identifying them by hash. [87] In an interview, he says he starts every competition with a document collecting similar competitions and papers. He wants strong individual models before considering combinations. [19] **R** Borrow his first-week document.

<!-- page 49 -->

### Marios Michailidis, KazAnova

**kazanova · 41 golds · 3 first-place finishes**

**Validate by holding out what will change.** In the 2014 repeat shopper challenge, the test offers differed from the training offers. The team trained on all but one offer and evaluated on the one left out. They tracked rankings within each offer and overall separately, and combined three different views of the problem. [88] **R** The original report also notes that he created StackNet, a tool for stacking models, and popularized selecting ensemble members by correlation. Borrow the question that determines the folds. What will be new at test time?

### Jean-François Puget, CPMP

**cpmpml · 31 golds · 2 first-place finishes**

**Accept only what clears the noise.** In 2023 he and a teammate won the student performance forecasting competition with a rule that sums up Phase 2. A feature went into the boosting model only if its mean improvement over ten repetitions of five folds exceeded the noise level they had measured. For the network, they retained only changes that improved at least four of the five folds. [23] Two years later he won the ARC Prize with Ivan Sorokin by training a compact model that adapts at test time. [89] **R** Borrow both rules. They fit on a sticky note on your screen.

### Stanislav Semenov

**stasg7 · 28 golds in 37 competitions · 3 first-place finishes**

**Put simple math in the right place.** Semenov has the highest success rate on the list. **M** At Grupo Bimbo in 2016, the biggest gain for the team came from sales over the preceding three weeks, summarized by product, customer, and combinations of both, with a second layer of models on top. [90] **R** The nine techniques he taught in Paris appear in Phase 4. After competitions, he moved into finance. Borrow his economy. Almost every one of those techniques fits in a single line of code and has a clear reason behind it.

### Chris Deotte

**cdeotte · 26 golds · 2 first-place finishes, excluding Playground**

**Find the entity, generate at scale, and correct the output.** The IEEE-CIS story appears in Phase 1. Two others deserve study. In the 2020 melanoma challenge, after removing 434 duplicates, he published folds that kept each patient together, equalized the proportion of malignant cases, and even balanced patients with two photos against those with a hundred. [91] In the 2021 forest sounds challenge, he saw that the metric compared species within each recording. He adjusted each species' probability to its frequency in the test set. Postprocessing alone took the final score from 0.926 to 0.963. [42] **R** Make a habit of publishing the component you built. Writing about it is how you find the mistake.

<!-- page 50 -->

### Eduardo Rocha de Andrade

**arc144 · 15 golds · 3 first-place finishes**

**Get proof before answering.** In the Konwinski competition, his agent submitted a fix only when a test that had failed before the change passed afterward. It abstained on 91% of the problems. [7] In 2023 he and two friends had already won a competition to predict program runtime. There, they removed everything in the graphs that stayed constant across configurations and trained the model to compare configurations directly. [92] **R** Practice reducing a problem to what varies.

### Kazuki Onodera

**onodera · 15 golds · six second-place finishes**

**Break the problem into smaller questions.** He has never finished first and has finished second six times across retail, credit, neuroimaging, RNA, and recommendation. **M** The original report describes his Instacart solution. One model estimated the chance of reordering each product, another estimated the chance of a basket with no repeat purchases, and the decision maximized F1 for each order. Borrow the separation between estimation and decision.

## 11.1 What agents changed

Deotte's recent experience with agents deserves a separate note. In March 2026 he used three language models to generate more than 600,000 lines of code, run 850 experiments, and build a four-level stack with 150 models. He won a Playground competition. [93] **R** The agents followed the classic sequence of exploration, baselines, features, and combination.

The feat shows what changes when execution becomes cheap. It also shows what stays the same. Playground competitions use synthetic data with test observations drawn from the same source. The hard parts of this document, finding leakage and designing folds, rarely come up there. Babych began coding with an agent halfway through BirdCLEF 2026 and won. He draws the same distinction. Machines can now write the code. Coming up with the idea that is missing from the internet is still your job. [55] **R**

<!-- page 51 -->

# 12 From Kaggle to production

Almost everything you have read transfers to a real system. What changes is the definition of success. A competition evaluates your model once, on a snapshot. A business evaluates it every day, through people who have never heard of AUC, on data nobody froze.

| Aspect | In competition | In production | How to adapt |
|---|---|---|---|
| Data | Ready-to-use static file | Sources run late, fail, and change formats | Turn the Phase 1 audit into an automated input test |
| Features | Thousands, at no cost | Each adds a dependency, latency, and a point of failure | Prune down to the ten to thirty that pay for themselves |
| Ensemble | Dozens of models | Justified where thousandths of a point are worth a lot of money | Distill the ensemble into a single model |
| Time | Batch job with a limit in hours | Milliseconds | Use quantization, ONNX, and batch serving |
| Explanation | Optional | Required in credit and health care | Use a compact model with SHAP and a decision log |
| Validation | Frozen | The world moves on | Turn the time split into continuous monitoring |
| Error | Costs rank | Costs money and trust | Set a cost-based threshold and allow abstention |

## 12.1 The release decision

Before deploying a model, answer four questions in writing. How much does it improve on the current system, measured on the most recent period with a confidence interval? What happens when each data source fails? How can you roll back to the previous version in minutes? Who gets notified when something goes wrong?

## 12.2 What to monitor

Monitoring has three layers, from fastest to slowest. The first examines inputs, including missing rates, new categories, and the same comparison of training with current data you used in Phase 1. The second examines predictions, including their mean, spread, and proportion above the threshold. The third examines outcomes once labels arrive. The first warns you within minutes and raises false alarms. The third never lies and arrives late. You need all three.

<!-- page 52 -->

| What to monitor | How to measure it | When the alarm sounds | What to do |
|---|---|---|---|
| Missing values and categories | Daily rate per column | Outside the range seen in training | Notify the source owner and switch to the fallback model |
| Inputs | AUC comparing training with the most recent week, one column at a time | Above 0.60 | Identify the columns that changed. Retrain if they carry weight in the model |
| Predictions | Mean and proportion above the threshold | More than three standard errors from the historical mean | Check prevalence and recalibrate |
| Outcome | Metric in the latest labeled window | Below the interval promised by validation | Retrain on a recent window and repeat the test suite |
| Worst slice | Metric by region, channel, or band | Drop greater than the acceptance threshold | Build a feature or model specifically for that slice |

The thresholds in the table are starting points. **P** Tune each one by running the monitoring procedure on historical data and counting how many false alarms it would have raised per month.

Remember the table of stress tests. Comparing inputs cannot detect a change in the rule. If labels take months to arrive, pay for a few. A sample of two hundred labeled cases per week detects a break long before the quarterly report.

## 12.3 When to update

Measure first. Train the model as if you were at various dates in the past, move forward in time, and see how quickly the score falls without updates. That curve determines the frequency. If it is flat, use a relaxed schedule. If it drops quickly, retrain on a recent window as in Chapter 9. Run every update through the same test suite as the first release because new data can leak too.

<!-- page 53 -->

# 13 The rules of the game in December 2026

This section summarizes what the original report said about the platform. I checked the medal cutoffs against actual medals awarded in 245 competitions since 2019. Within one place, the gold cutoff matched in 96% of competitions, silver in 80%, and bronze in 86%. I also checked the title requirements against people who had earned them since 2017. All 327 Grandmasters had five or more golds and 99% had a solo gold. **M** The Notebooks and Datasets rules come from the original report. Check them on the official page. [94]

Since July 2025, three tracks have been active. Discussions lost its medals. On the two remaining tracks that depend on votes, only votes by Experts or higher count.

| Track | Expert | Master | Grandmaster |
|---|---|---|---|
| Competitions | 2 bronzes | 1 gold and 2 silvers | 5 golds, at least one solo. The title can be earned repeatedly |
| Notebooks | 5 bronzes | 10 silvers | 15 golds |
| Datasets | 3 bronzes | 1 gold and 4 silvers | 5 golds and 5 silvers |

Higher medals count toward lower requirements. Repeat titles in Competitions explain the multipliers shown on profiles. Only medal competitions count, excluding Playground and community competitions.

| Competition size | Bronze | Silver | Gold |
|---|---:|---:|---:|
| Up to 99 teams | 40% | 20% | 10% |
| 100 to 249 | 40% | 20% | Top 10 |
| 250 to 999 | Top 100 | Top 50 | Top 10 plus 0.2% |
| 1,000 or more | 10% | 5% | Top 10 plus 0.2% |

Medals are permanent. Points decay. The points from a competition follow this formula.

**Points** = (100,000 / √N<sub>members</sub>) × rank<sup>−0.75</sup> × log₁₀(1 + log₁₀ N<sub>teams</sub>) × e<sup>−t/500</sup>

Here t is in days. I repeated the report's calculations and they check out. The half-life is 347 days. A solo first place among 2,500 teams earns 64,325 points. That falls to 28,767 per person on a team of five. **M**

On December 22 there were 415 Competitions Grandmasters. Median time from registration to the title was 1,697 days, a little over four and a half years, close to the 1,604 days the report cited using a smaller list. **M** Among those who list a country, five are from Brazil. Giba, Leustagos, Eduardo Rocha, Matheus, and Mario Filho have 122 golds between them.

<!-- page 54 -->

# 14 Study plan

Two plans fit together. The first builds the method into your routine in sixteen weeks and works for anyone who builds models. The second is the career path to the title, which the original report described well and which I summarize below.

## 14.1 Sixteen weeks to put the method into practice

Each block leaves you with something you can keep.

| Weeks | What to do | Evidence of completion |
|---|---|---|
| 1 and 2 | Build the Phase 3 workbench and repeat the Phase 9 test suite on a dataset where you plant your own defects | The suite finds every defect and you can explain any alarm it raises on the clean dataset |
| 3 and 4 | Reproduce three write-ups from this document, one on tabular data, one on time series, and one outside your comfort zone | A score close to the published one, with an explanation for the gap |
| 5 to 8 | Complete a Playground competition from start to finish, with decision gates | A complete log. Every accepted change cleared the threshold |
| 9 to 14 | Enter a medal competition chosen for its time structure, groups, or rare class | Two final choices with different hypotheses written down before the deadline |
| 15 | The golden week. Read the top ten write-ups and reimplement one idea | A new function in your library |
| 16 | Bring one component into a real project with monitoring | A curve showing how the score decays without updates |

## 14.2 The road to the title

The original report's four-stage path still holds. I add what the data showed for each stage.

| Stage | What to do | What the data say |
|---|---|---|
| Months 1 to 3 | Set up a repository with separate code, scripts, and notebooks. Finish two or three Playground competitions, one change at a time | Only 0.6% earn gold in their first competition. Use other measures of early progress |
| Months 4 to 9 | Enter medal competitions where features or validation make the difference. Think independently for the first few weeks before reading public notebooks | From the 4th through the 10th competition, the gold rate reaches 1.6%, nearly triple the debut rate |
| Months 10 to 24 | Develop your own hypotheses, look across fields, and build a solid solo entry before teaming up with someone who makes different mistakes | Problem-specific work distinguishes the podium, as Figure 3.3 shows |
| Years 2 to 5 | Choose a competition for your solo gold that plays to your strengths. Reserve about fifteen hours a week through the deadline | Median time to the title is four and a half years. Since 2023, six out of ten first-place finishes have been solo |

<!-- page 55 -->

## 14.3 How to choose a competition

Look at the metric and data before the prize. Favor competitions where the test set comes from a different place or time. They develop the skill that matters. Early on, steer clear of competitions that require machines you lack. Enter solo at least once. On a team, it is easy to miss which phase exposes your weakness.

## 14.4 What to read first

If you read only five write-ups, start here. Jahrer at Porto Seguro teaches representation. [26] The IEEE-CIS duo teaches entities and validation. [2] Boone at PLAsTiCC teaches how to handle a different test set. [73] hyd at Optiver teaches adaptation. [43] And James Day on polymers teaches you to question the label. [34] Together they total about 8,000 words, a little over an hour of careful reading, and cover almost all of this document.

## 14.5 What to remember

If you forget everything else, keep five sentences. A score is an estimate. Validation must mimic the test to be useful. A gain counts only when it clears the noise. What sets the best apart is understanding the specific problem, a skill that learning one more algorithm cannot replace. Your work ends when you have tried to break the result and failed.

<!-- page 56 -->

# A Checklists

## A.1 Before training the first model

- [ ] I reimplemented the metric and matched an official example.
- [ ] I know what a row represents, what the entity is, and when each column becomes available.
- [ ] I looked for duplicates within training and across training and test sets.
- [ ] I ran single-column, temporal consistency, and train-versus-test checks.
- [ ] The folds mimic the test split and are saved to a file.
- [ ] I know the standard error of the difference between two models.

## A.2 At every change

- [ ] I changed one thing and wrote down the hypothesis first.
- [ ] The gain exceeds both 2σ and σ√(2 ln K), where K includes ideas that failed.
- [ ] The gain appears in most folds, beyond any single fold.
- [ ] Every computation involving the target takes place within the fold.
- [ ] I logged the result, including failures.

## A.3 Before submitting or releasing

- [ ] I reran the six-test suite on the final version.
- [ ] I examined the worst slice and reviewed twenty incorrect predictions.
- [ ] My two choices fail for different reasons.
- [ ] The package runs from scratch with time and memory to spare.
- [ ] I checked model licenses and external data rules.
- [ ] There is a rollback plan and someone to receive the alert.

<!-- page 57 -->

# B The Python kit

The accompanying `kit_blueprint.py` file implements the steps most prone to error when rushed. I tested each function on data with a known answer. The test suite faced the toughest challenge, with the 260 randomly generated worlds from Phase 9. **M**

| Function | Purpose | Phase |
|---|---|---|
| `validacao_adversarial` | Train-versus-test AUC, overall and by column | 1 |
| `consistencia_temporal` | Train on the past and predict the final segment using each column separately | 1 |
| `walk_forward` | Forward-only folds with an embargo and a window | 2 |
| `ganho_pareado`, `t_corrigido`, `barra` | Measure noise and minimum gain | 2 |
| `te_aninhado`, `rank_gauss`, `ruido_de_troca` | Leakage-free encoding and Jahrer's components | 4 |
| `vale_somar`, `ensemble_caruana`, `nivel_linear` | Decide whether to combine models and build the ensemble | 7 |
| `melhor_k_f1`, `limiar_por_fold` | Find the optimal F1 decision | 8 |
| `corrige_prevalencia` | Correct probabilities after resampling | 7 and 8 |
| `bateria` | Run the stress tests in one call | 9 |

This example shows how to use the kit at the start of a project and when deciding whether to keep a change.

```python
import kit_blueprint as kb
from sklearn.metrics import roc_auc_score as auc

# Phases 1 and 9. Run all checks at once.
print(kb.bateria(X, y, grupos=customer, tempo=date, X_teste=X_test))

# Phase 2. Walk forward in time with a 7-day embargo.
folds = list(kb.walk_forward(date, n=5, embargo=7))

# Keep the change? Compare out-of-fold predictions.
gain, sigma = kb.ganho_pareado(y, oof_old, oof_new, auc, grupos=customer)
minimum = max(2 * sigma, kb.barra(sigma, tentativas=len(log)))
print("accept" if gain > minimum else "revert")

# Phase 7. Is it worth combining? What weights should we use?
print(kb.vale_somar(y - oof_a, y - oof_b))
rmse = lambda t, p: ((t - p) ** 2).mean() ** 0.5
weights = kb.ensemble_caruana(P_oof, y, rmse)  # Few rows per model
final, _ = kb.nivel_linear(P_oof, y, P_test)   # A hundred or more per model
```

<!-- page 58 -->

# C Where each competitor won

This is a reading map. Each competition name links to the team's own forum write-up when available. An asterisk marks a solo win. The list includes every first-place finish Meta Kaggle records for these competitors in medal competitions through December 22, 2026. **M** Kazuki Onodera is absent because his best finishes were second places.

| Competitor | First-place finishes |
|---|---|
| Guanshuo Xu | [APTOS Blindness Detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection/discussion/108065) (2019\*), [TensorFlow 2.0 Question Answering](https://www.kaggle.com/competitions/tensorflow2-question-answering/discussion/127551) (2020\*), [ALASKA2 Steganalysis](https://www.kaggle.com/competitions/alaska2-image-steganalysis/discussion/168548) (2020\*), [RSNA Pulmonary Embolism](https://www.kaggle.com/competitions/rsna-str-pulmonary-embolism-detection/discussion/194145) (2020\*), [Jigsaw Toxic Severity](https://www.kaggle.com/competitions/jigsaw-toxic-severity-rating/discussion/306274) (2022\*), [Jigsaw Agile Community Rules](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613305) (2025\*) |
| Michael Jahrer | Expedia Personalized Sort (2013), [Avazu CTR](https://www.kaggle.com/competitions/avazu-ctr-prediction/discussion/12608) (2015), [Porto Seguro](https://www.kaggle.com/competitions/porto-seguro-safe-driver-prediction/discussion/44629) (2017\*), [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/discussion/64821) (2018) |
| nyanp | [Optiver Volatility](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/274970) (2022\*) |
| hyd | [AI4Code](https://www.kaggle.com/competitions/AI4Code/discussion/360501) (2022\*), [Optiver Trading at the Close](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/487446) (2024\*), [Enefit Prosumers](https://www.kaggle.com/competitions/predict-energy-behavior-of-prosumers/discussion/472793) (2024\*) |
| SeungKee Jeon | [Landmark Retrieval](https://www.kaggle.com/competitions/landmark-retrieval-2020/discussion/176037) (2020\*), [Riiid Answer Correctness](https://www.kaggle.com/competitions/riiid-test-answer-prediction/discussion/218318) (2021\*) |
| Dmitry Gordeev | [Quora Insincere Questions](https://www.kaggle.com/competitions/quora-insincere-questions-classification/discussion/80568) (2019), [LANL Earthquake](https://www.kaggle.com/competitions/LANL-Earthquake-Prediction/discussion/94390) (2019), [NFL Big Data Bowl](https://www.kaggle.com/competitions/nfl-big-data-bowl-2020/discussion/119400) (2020), [Indoor Location](https://www.kaggle.com/competitions/indoor-location-navigation/discussion/240176) (2021), [AMP Parkinson](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/discussion/411505) (2023) |
| Philipp Singer (Psi) | [Quora Insincere Questions](https://www.kaggle.com/competitions/quora-insincere-questions-classification/discussion/80568) (2019), [LANL Earthquake](https://www.kaggle.com/competitions/LANL-Earthquake-Prediction/discussion/94390) (2019), [NFL Big Data Bowl](https://www.kaggle.com/competitions/nfl-big-data-bowl-2020/discussion/119400) (2020), [Landmark Recognition](https://www.kaggle.com/competitions/landmark-recognition-2020/discussion/187821) (2020), [Lyft Motion Prediction](https://www.kaggle.com/competitions/lyft-motion-prediction-autonomous-vehicles/discussion/201493) (2020), [RFCx Species Audio](https://www.kaggle.com/competitions/rfcx-species-audio-detection/discussion/220563) (2021), [SETI Breakthrough Listen](https://www.kaggle.com/competitions/seti-breakthrough-listen/discussion/266385) (2021), [Feedback Prize Effectiveness](https://www.kaggle.com/competitions/feedback-prize-effectiveness/discussion/347536) (2022), [DFL Bundesliga](https://www.kaggle.com/competitions/dfl-bundesliga-data-shootout/discussion/359932) (2022), [LLM Science Exam](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446422) (2023) |
| Selim Seferbekov | [Data Science Bowl](https://www.kaggle.com/competitions/data-science-bowl-2018/discussion/54741) (2018), [Deepfake Detection](https://www.kaggle.com/competitions/deepfake-detection-challenge/discussion/145721) (2020\*), [G2Net Gravitational Waves](https://www.kaggle.com/competitions/g2net-gravitational-wave-detection/discussion/275476) (2021), [BirdCLEF](https://www.kaggle.com/competitions/birdclef-2022/discussion/327047) (2022) |
| idle_speculation | [Drawbridge Cross-Device](https://www.kaggle.com/competitions/icdm-2015-drawbridge-cross-device-connections/discussion/16122) (2015), [Expedia Hotels](https://www.kaggle.com/competitions/expedia-hotel-recommendations/discussion/21607) (2016\*), [Santander Products](https://www.kaggle.com/competitions/santander-product-recommendation/discussion/26835) (2016\*), Passenger Screening (2017\*) |
| Jun Koda | [G2Net Continuous Waves](https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/discussion/375910) (2023\*), [Identify Contrails](https://www.kaggle.com/competitions/google-research-identify-contrails-reduce-global-warming/discussion/430618) (2023\*) |
| Jeroen Cottaar | [Ariel Data Challenge](https://www.kaggle.com/competitions/ariel-data-challenge-2025/discussion/609888) (2025\*), [Santa 2025](https://www.kaggle.com/competitions/santa-2025/discussion/672465) (2026\*), [ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/757506) (2026) |
| James Day | [UM MCTS Variants](https://www.kaggle.com/competitions/um-game-playing-strength-of-mcts-variants/discussion/549801) (2024\*), [Open Polymer Prediction](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/discussion/607947) (2025\*) |
| tascj | [Sartorius Cells](https://www.kaggle.com/competitions/sartorius-cell-instance-segmentation/discussion/298869) (2021), [HuBMAP Vasculature](https://www.kaggle.com/competitions/hubmap-hacking-the-human-vasculature/discussion/429060) (2023\*), [MAP Math Misunderstandings](https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/discussion/612268) (2025\*), [RSNA Knee](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/discussion/752468) (2026) |
| Gilberto Titericz (Giba) | [Blue Book for Bulldozers](https://www.kaggle.com/competitions/bluebook-for-bulldozers/discussion/4363) (2013), [AMS Solar Energy](https://www.kaggle.com/competitions/ams-2014-solar-energy-prediction-contest/discussion/6321) (2013), [Otto Group](https://www.kaggle.com/competitions/otto-group-product-classification-challenge/discussion/14335) (2015), Caterpillar Tube Pricing (2015), [Melbourne Seizure Prediction](https://www.kaggle.com/competitions/melbourne-university-seizure-prediction/discussion/26310) (2016), [Santander Value Prediction](https://www.kaggle.com/competitions/santander-value-prediction-challenge/discussion/63931) (2018), [PetFinder Pawpularity](https://www.kaggle.com/competitions/petfinder-pawpularity-score/discussion/300938) (2022\*), [NeuroGolf](https://www.kaggle.com/competitions/neurogolf-2026/discussion/726654) (2026) |
| Christof Henkel (Dieter) | [Landmark Recognition](https://www.kaggle.com/competitions/landmark-recognition-2020/discussion/187821) (2020), [Lyft Motion Prediction](https://www.kaggle.com/competitions/lyft-motion-prediction-autonomous-vehicles/discussion/201493) (2020), [RFCx Species Audio](https://www.kaggle.com/competitions/rfcx-species-audio-detection/discussion/220563) (2021), [SETI Breakthrough Listen](https://www.kaggle.com/competitions/seti-breakthrough-listen/discussion/266385) (2021), [Landmark Retrieval](https://www.kaggle.com/competitions/landmark-retrieval-2021/discussion/277099) (2021\*), [Landmark Recognition](https://www.kaggle.com/competitions/landmark-recognition-2021/discussion/277098) (2021\*), [ASL Fingerspelling](https://www.kaggle.com/competitions/asl-fingerspelling/discussion/434485) (2023), [CZII CryoET](https://www.kaggle.com/competitions/czii-cryo-et-object-identification/discussion/561510) (2025), [AIMO Progress Prize 2](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-2/discussion/574765) (2025) |
| Shubin Dai (bestfitting) | [Planet Amazon](https://www.kaggle.com/competitions/planet-understanding-the-amazon-from-space/discussion/36809) (2017\*), [Cdiscount](https://www.kaggle.com/competitions/cdiscount-image-classification-challenge/discussion/45863) (2017\*), [Human Protein Atlas](https://www.kaggle.com/competitions/human-protein-atlas-image-classification/discussion/78109) (2019\*), [HPA Single Cell](https://www.kaggle.com/competitions/hpa-single-cell-image-classification/discussion/239001) (2021\*), [Stable Diffusion Image to Prompts](https://www.kaggle.com/competitions/stable-diffusion-image-to-prompts/discussion/411237) (2023\*) |
| Marios Michailidis (KazAnova) | [Acquire Valued Shoppers](https://www.kaggle.com/competitions/acquire-valued-shoppers-challenge/discussion/9756) (2014), Dato Native Ads (2015), Homesite Quote Conversion (2016) |
| Jean-François Puget (CPMP) | [Student Performance from Game Play](https://www.kaggle.com/competitions/predict-student-performance-from-game-play/discussion/420217) (2023), [ARC Prize](https://www.kaggle.com/competitions/arc-prize-2025/discussion/651671) (2025) |
| Stanislav Semenov | [Otto Group](https://www.kaggle.com/competitions/otto-group-product-classification-challenge/discussion/14335) (2015), Avito Duplicate Ads (2016), [Grupo Bimbo](https://www.kaggle.com/competitions/grupo-bimbo-inventory-demand/discussion/23863) (2016) |
| Chris Deotte | [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/discussion/111308) (2019), [NeuroGolf](https://www.kaggle.com/competitions/neurogolf-2026/discussion/726654) (2026) |
| Eduardo Rocha de Andrade | [Predict AI Model Runtime](https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456343) (2023), [Konwinski Prize](https://www.kaggle.com/competitions/konwinski-prize/discussion/568884) (2025\*), [NeuroGolf](https://www.kaggle.com/competitions/neurogolf-2026/discussion/726654) (2026) |

<!-- page 59 -->

# D Methods and limitations

## D.1 Real data

I downloaded the public Meta Kaggle tables on December 23, 2026. They cover 13,190 competitions, 9.8 million teams, 20.4 million submissions, and 2.9 million forum messages. To measure movement between public and private leaderboards, I used medal-eligible competitions that ended by December 22, with at least 250 teams and between 5% and 95% of the test set on the public leaderboard. This filter removes two-stage competitions and those evaluated on future data, where the public leaderboard has a different meaning. That left 289.

The technique comparison uses write-ups officially linked to each team and containing at least 800 characters. I removed passages listing what failed. The difference between podium finishes and ranks 11 through 200 comes from a regression with competition fixed effects, a control for text length, and standard errors clustered by competition. I used the Benjamini–Hochberg correction for multiple comparisons with a 5% cutoff. Write-up authors are a self-selected sample of competitors. None of this establishes causation.

## D.2 Experiments

| Experiment | Design |
|---|---|
| Noise and optimism | Two Gaussian scores, correlation 0.95, AUC 0.80, 20% positives, 250 to 3,000 repetitions |
| Statistical tests | Ridge regression with a thousand rows and ten repetitions of five folds. 400 simulations with equivalent models and 150 per gain size |
| Defect test suite | Six scenarios, three datasets each, training and test sets with 12,000 rows, LightGBM with 150 trees |
| Test suite accuracy | 260 randomly generated worlds, twenty per scenario with 8,000 rows, twenty with 2,500, and twenty clean datasets with a thousand. From 6 to 18 columns, 18% to 48% positives |
| Combiners | 30 to 300 models, 500 to 20,000 validation rows, 20,000 test rows, two bias regimes |
| Real datasets | 26 OpenML datasets ranging from 583 to 53,940 rows, capped at 8,000. 60% for training and 40% for testing, three random draws. Eight untuned models, five folds |
| F1 by basket | 5,000 baskets with 8 to 44 items, with known probabilities. Monte Carlo simulation on 400 of them |
| Rare class | 60,000 training rows, 60,000 validation rows, 300,000 test rows, 0.95% positives, six datasets |
| Regime change | A hundred blocks of 200 rows, three scenarios, four datasets, LightGBM with 120 trees |

Simulation tells you what happens in the world you designed. The orders of magnitude are useful. The exact numbers will change in your problem, which is why the kit exists.

## D.3 What I could not verify

The official progression page was inaccessible to automated reading. I checked the Competitions rules against the data themselves and retained the Notebooks and Datasets rules from the original report. I attribute interview quotations from that report to the report itself when I could not find them in the source. I did not reproduce the TabPFN-3.5 result on Otto announced by the company.

<!-- page 60 -->

# E References

**[1]** Kaggle. Meta Kaggle. Public dataset, December 22, 2026 release.
<https://www.kaggle.com/datasets/kaggle/meta-kaggle>

**[2]** Deotte, C.; Yakovlev, K. First-place write-up for IEEE-CIS Fraud Detection, parte 2, 2019.
<https://www.kaggle.com/competitions/ieee-fraud-detection/discussion/111308>

**[3]** Xu, G. First-place write-up for Jigsaw Rate Severity of Toxic Comments, 2022.
<https://www.kaggle.com/competitions/jigsaw-toxic-severity-rating/discussion/306274>

**[4]** Xu, G. First-place write-up for Jigsaw Agile Community Rules, 2025.
<https://www.kaggle.com/competitions/jigsaw-agile-community-rules/discussion/613305>

**[5]** Moshkov, I. et al. AIMO-2 Winning Solution. 2025, section 6.
<https://arxiv.org/abs/2504.16891>

**[6]** Puurula, A.; Read, J.; Bifet, A. Kaggle LSHTC4 Winning Solution. 2014.
<https://arxiv.org/abs/1405.0546>

**[7]** Andrade, E. R. de. First-place write-up for Konwinski Prize, 2025.
<https://www.kaggle.com/competitions/konwinski-prize/discussion/568884>

**[8]** Kaggle Agent. First-place write-up for NeuroGolf 2026, 2026.
<https://www.kaggle.com/competitions/neurogolf-2026/discussion/726654>

**[9]** NVIDIA. Fast Fine-Tuning of AI Transformers Using RAPIDS Machine Learning.
<https://developer.nvidia.com/blog/fast-fine-tuning-of-ai-transformers-using-rapids-machine-learning/>

**[10]** Titericz, G. First-place write-up for PetFinder.my Pawpularity Contest, 2022.
<https://www.kaggle.com/competitions/petfinder-pawpularity-score/discussion/300938>

**[11]** Purucker, L. et al. Beyond IID: How General Are Tabular Foundation Models, Really? 2026.
<https://arxiv.org/abs/2606.30410>

**[12]** Jäger, B. et al. TabPFN-3.5: Technical Report. 2026.
<https://arxiv.org/abs/2609.17895>

**[13]** Roelofs, R. et al. A Meta-Analysis of Overfitting in Machine Learning. NeurIPS, 2019.

**[14]** Nadeau, C.; Bengio, Y. Inference for the Generalization Error. Machine Learning, 52, 239-281, 2003.

**[15]** Novoselskiy, I. First-place write-up for ISIC 2024, Skin Cancer Detection with 3D-TBP, 2024.
<https://www.kaggle.com/competitions/isic-2024-challenge/discussion/533196>

**[16]** Pressman, I. First-place write-up for Orbit Wars, 2026.
<https://www.kaggle.com/competitions/orbit-wars/discussion/724268>

**[17]** nyanp. First-place write-up for Optiver Realized Volatility Prediction, 2022.
<https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/274970>

**[18]** Koda, J. First-place write-up for Identify Contrails to Reduce Global Warming, 2023.
<https://www.kaggle.com/competitions/google-research-identify-contrails-reduce-global-warming/discussion/430618>

**[19]** Kaggle Blog. Profiling Top Kagglers: Bestfitting.
<https://medium.com/kaggle-blog/profiling-top-kagglers-bestfitting-currently-1-in-the-world-58cc0e187b>

**[20]** Gordeev, D.; Singer, P. First-place write-up for NFL Big Data Bowl, 2020.
<https://www.kaggle.com/competitions/nfl-big-data-bowl-2020/discussion/119400>

**[21]** In, Y. First-place write-up for M5 Forecasting, Accuracy, 2020.
<https://www.kaggle.com/competitions/m5-forecasting-accuracy/discussion/163684>

**[22]** tascj. First-place write-up for MAP, Charting Student Math Misunderstandings, 2025.
<https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings/discussion/612268>

**[23]** French Touch (Puget, J.-F. and partner). First-place write-up for Predict Student Performance from Game Play, 2023.
<https://www.kaggle.com/competitions/predict-student-performance-from-game-play/discussion/420217>

**[24]** Kaggle Blog. Profiling Top Kagglers: Gilberto Titericz. 2015.
<https://datasciblog.github.io/2015/11/09/profiling-top-kagglers-gilberto-titericz-new-1-in-the-world/>

**[25]** Okhlopkov, D. Kaggle tricks from Grandmaster & HFT Quant. Notes from Stanislav Semenov’s talk at Kaggle Days Paris, 2019.
<https://okhlopkov.com/kaggle-tricks-from-grandmaster-hft-quant/>

**[26]** Jahrer, M. First-place write-up for Porto Seguro’s Safe Driver Prediction, 2017.
<https://www.kaggle.com/competitions/porto-seguro-safe-driver-prediction/discussion/44629>

<!-- page 61 -->

**[27]** Cats Trading. First-place write-up for Jane Street Market Prediction, 2021.
<https://www.kaggle.com/competitions/jane-street-market-prediction/discussion/224348>

**[28]** Jeon, S. First-place write-up for Riiid Answer Correctness Prediction, 2021.
<https://www.kaggle.com/competitions/riiid-test-answer-prediction/discussion/218318>

**[29]** Koda, J. First-place write-up for G2Net Detecting Continuous Gravitational Waves, 2023.
<https://www.kaggle.com/competitions/g2net-detecting-continuous-gravitational-waves/discussion/375910>

**[30]** Cottaar, J. First-place write-up for Ariel Data Challenge 2025, 2025.
<https://www.kaggle.com/competitions/ariel-data-challenge-2025/discussion/609888>

**[31]** idle_speculation. First-place write-up for Santander Product Recommendation, 2016.
<https://www.kaggle.com/competitions/santander-product-recommendation/discussion/26835>

**[32]** hyd. First-place write-up for Enefit, Predict Energy Behavior of Prosumers, 2024.
<https://www.kaggle.com/competitions/predict-energy-behavior-of-prosumers/discussion/472793>

**[33]** ML Contests. The State of Machine Learning Competitions 2025.
<https://mlcontests.com/state-of-machine-learning-competitions-2025/>

**[34]** Day, J. First-place write-up for NeurIPS Open Polymer Prediction 2025, 2025.
<https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/discussion/607947>

**[35]** Biswas, R. First-place write-up for Eedi, Mining Misconceptions in Mathematics, 2024.
<https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/discussion/551688>

**[36]** Singer, P.; Henkel, C.; Pfeiffer, P. First-place write-up for SETI Breakthrough Listen, 2021.
<https://www.kaggle.com/competitions/seti-breakthrough-listen/discussion/266385>

**[37]** Seferbekov, S. First-place write-up for Deepfake Detection Challenge, 2020.
<https://www.kaggle.com/competitions/deepfake-detection-challenge/discussion/145721>

**[38]** NVIDIA. The Kaggle Grandmasters Playbook.
<https://developer.nvidia.com/blog/the-kaggle-grandmasters-playbook-7-battle-tested-modeling-techniques-for-tabular-data/>

**[39]** Caruana, R. et al. Ensemble Selection from Libraries of Models. ICML, 2004.

**[40]** Deotte, C. 1st Place, GPU Hill Climbing. Write-up for Playground S5E5, Predict Calorie Expenditure, 2025.
<https://www.kaggle.com/competitions/playground-series-s5e5/discussion/582611>

**[41]** Titericz, G.; Semenov, S. First-place write-up for Otto Group Product Classification Challenge, 2015.
<https://www.kaggle.com/competitions/otto-group-product-classification-challenge/discussion/14335>

**[42]** Deotte, C. 9th Place, Post Process. Rainforest Connection Species Audio Detection forum post, 2021.
<https://www.kaggle.com/competitions/rfcx-species-audio-detection/discussion/220389>

**[43]** hyd. First-place write-up for Optiver Trading at the Close, 2024.
<https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/487446>

**[44]** Müller, M. (Faron). Get Expected F1-Score in O(n²). Instacart Market Basket Analysis forum, 2017.
<https://www.kaggle.com/competitions/instacart-market-basket-analysis/discussion/37221>

**[45]** Xu, G. First-place write-up for APTOS 2019 Blindness Detection, 2019.
<https://www.kaggle.com/competitions/aptos2019-blindness-detection/discussion/108065>

**[46]** Henkel, C.; Singer, P. First-place write-up for Google Landmark Recognition 2020, 2020.
<https://www.kaggle.com/competitions/landmark-recognition-2020/discussion/187821>

**[47]** Ye, N. et al. Optimizing F-Measure: A Tale of Two Approaches. ICML, 2012.
<https://arxiv.org/abs/1206.4625>

**[48]** Nguyen, K. First-place write-up for LLM Prompt Recovery, 2024.
<https://www.kaggle.com/competitions/llm-prompt-recovery/discussion/494343>

**[49]** yuuniee. First-place write-up for Home Credit, Credit Risk Model Stability, 2024.
<https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability/discussion/508337>

**[50]** minerppdy. First-place write-up for CIBMTR, Equity in post-HCT Survival Predictions, 2025.
<https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions/discussion/566550>

**[51]** Bojer, C. S.; Meldgaard, J. P. Kaggle Forecasting Competitions: An Overlooked Learning Opportunity. International Journal of Forecasting, 37, 2021.
<https://arxiv.org/abs/2009.07701>

**[52]** tomoon33. First-place write-up for RSNA Intracranial Aneurysm Detection, 2025.
<https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection/discussion/611846>

<!-- page 62 -->

**[53]** Henkel, C.; Khvedchenya, E. First-place write-up for CZII, CryoET Object Identification, 2025.
<https://www.kaggle.com/competitions/czii-cryo-et-object-identification/discussion/561510>

**[54]** Babych, N. First-place write-up for BirdCLEF+ 2025, 2025.
<https://www.kaggle.com/competitions/birdclef-2025/discussion/583577>

**[55]** Babych, N. First-place write-up for BirdCLEF+ 2026, 2026.
<https://www.kaggle.com/competitions/birdclef-2026/discussion/704752>

**[56]** BlackPearl. First-place write-up for LMSYS, Chatbot Arena Human Preference Predictions, 2024.
<https://www.kaggle.com/competitions/lmsys-chatbot-arena/discussion/527629>

**[57]** whitefebruary. First-place write-up for WSDM Cup, Multilingual Chatbot Arena, 2025.
<https://www.kaggle.com/competitions/wsdm-cup-multilingual-chatbot-arena/discussion/569902>

**[58]** NullSira. First-place write-up for NVIDIA Nemotron Model Reasoning Challenge, 2026.
<https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/709231>

**[59]** NVIDIA. Lessons From the Leaderboard: What 5,000+ Kagglers Taught Us About Improving AI Reasoning. 2026.
<https://developer.nvidia.com/blog/lessons-from-the-leaderboard-what-5000-kagglers-taught-us-about-improving-ai-reasoning/>

**[60]** Chen, Y.-C. First-place write-up for ARC Prize 2026, ARC-AGI-2, 2026.
<https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/757496>

**[61]** Exalted Joseph. First-place write-up for AI Mathematical Olympiad, Progress Prize 3, 2026.
<https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3/discussion/703222>

**[62]** mrkmakr. First-place write-up for OTTO, Multi-Objective Recommender System, 2023.
<https://www.kaggle.com/competitions/otto-recommender-system/discussion/384022>

**[63]** senkin13 and 30CrMnSiA. First-place write-up for H&M Personalized Fashion Recommendations, 2022.
<https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/discussion/324070>

**[64]** Anzelmo, D.; Ogurtsov; zyz. First-place write-up for CMI, Detect Behavior with Sensor Data, 2025.
<https://www.kaggle.com/competitions/cmi-detect-behavior-with-sensor-data/discussion/603611>

**[65]** john. First-place write-up for Stanford RNA 3D Folding, 2025.
<https://www.kaggle.com/competitions/stanford-rna-3d-folding/discussion/609774>

**[66]** Flat Neurons. First-place write-up for NeurIPS 2024, Lux AI Season 3, 2025.
<https://www.kaggle.com/competitions/lux-ai-season-3/discussion/569562>

**[67]** Cottaar, J. First-place write-up for Santa 2025, Christmas Tree Packing Challenge, 2026.
<https://www.kaggle.com/competitions/santa-2025/discussion/672465>

**[68]** Elor, Y.; Averbuch-Elor, H. To SMOTE, or not to SMOTE? 2022.
<https://arxiv.org/abs/2201.08528>

**[69]** fl2ooo and Silogram. First-place write-up for Santander Customer Transaction Prediction, 2019.
<https://www.kaggle.com/competitions/santander-customer-transaction-prediction/discussion/89003>

**[70]** Jeon, S. First-place write-up for Google Landmark Retrieval 2020, 2020.
<https://www.kaggle.com/competitions/landmark-retrieval-2020/discussion/176037>

**[71]** room722. First-place write-up for ICR, Identifying Age-Related Conditions, 2023.
<https://www.kaggle.com/competitions/icr-identify-age-related-conditions/discussion/430843>

**[72]** deoxy. First-place write-up for Bengali.AI Handwritten Grapheme Classification, 2020.
<https://www.kaggle.com/competitions/bengaliai-cv19/discussion/135984>

**[73]** Boone, K. First-place write-up for PLAsTiCC Astronomical Classification, 2018.
<https://www.kaggle.com/competitions/PLAsTiCC-2018/discussion/75033>

**[74]** Boone, K. Avocado: Photometric Classification of Astronomical Transients with Gaussian Process Augmentation. 2019.
<https://arxiv.org/abs/1907.04690>

**[75]** Lipton, Z. et al. Detecting and Correcting for Label Shift with Black Box Predictors. ICML, 2018.
<https://arxiv.org/abs/1802.03916>

**[76]** K I Y. First-place write-up for Ubiquant Market Prediction, 2022.
<https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/338220>

**[77]** Xu, G. First-place write-up for RSNA STR Pulmonary Embolism Detection, 2020.
<https://www.kaggle.com/competitions/rsna-str-pulmonary-embolism-detection/discussion/194145>

**[78]** idle_speculation. First-place write-up for Expedia Hotel Recommendations, 2016.
<https://www.kaggle.com/competitions/expedia-hotel-recommendations/discussion/21607>

<!-- page 63 -->

**[79]** Zhang, O. Tips for data science competitions. 2015.
<https://www.slideshare.net/OwenZhang2/tips-for-data-science-competitions>

**[80]** Kaggle Blog. Profiling Top Kagglers: Owen Zhang. 2015.
<https://medium.com/kaggle-blog/profiling-top-kagglers-owen-zhang-currently-1-in-the-world-805b941dbb13>

**[81]** c-number. First-place write-up for LLM 20 Questions, 2024.
<https://www.kaggle.com/competitions/llm-20-questions/discussion/531106>

**[82]** c-number and daiwakun. First-place write-up for Ariel Data Challenge 2024, 2024.
<https://www.kaggle.com/competitions/ariel-data-challenge-2024/discussion/544317>

**[83]** Suilin, A. First-place write-up for Web Traffic Time Series Forecasting, 2017.
<https://www.kaggle.com/competitions/web-traffic-time-series-forecasting/discussion/43795>

**[84]** icecuber. First-place write-up for Abstraction and Reasoning Challenge, 2020.
<https://www.kaggle.com/competitions/abstraction-and-reasoning-challenge/discussion/154597>

**[85]** Titericz, G. and partner. First-place write-up for Santander Value Prediction Challenge, 2018.
<https://www.kaggle.com/competitions/santander-value-prediction-challenge/discussion/63931>

**[86]** Henkel, C. First-place write-up for Google Landmark Recognition 2021, 2021.
<https://www.kaggle.com/competitions/landmark-recognition-2021/discussion/277098>

**[87]** Dai, S. (bestfitting). First-place write-up for Human Protein Atlas Image Classification, 2019.
<https://www.kaggle.com/competitions/human-protein-atlas-image-classification/discussion/78109>

**[88]** Marios & Gert. First-place write-up for Acquire Valued Shoppers Challenge, 2014.
<https://www.kaggle.com/competitions/acquire-valued-shoppers-challenge/discussion/9756>

**[89]** NVARC. First-place write-up for ARC Prize 2025, 2025.
<https://www.kaggle.com/competitions/arc-prize-2025/discussion/651671>

**[90]** The Slippery Appraisals. First-place write-up for Grupo Bimbo Inventory Demand, 2016.
<https://www.kaggle.com/competitions/grupo-bimbo-inventory-demand/discussion/23863>

**[91]** Deotte, C. Triple Stratified Leak-Free KFold CV. SIIM-ISIC Melanoma Classification forum, 2020.
<https://www.kaggle.com/competitions/siim-isic-melanoma-classification/discussion/165526>

**[92]** Viet-Br Connection. First-place write-up for Google, Fast or Slow? Predict AI Model Runtime, 2023.
<https://www.kaggle.com/competitions/predict-ai-model-runtime/discussion/456343>

**[93]** Deotte, C. Winning a Kaggle Competition with Generative AI-Assisted Coding. NVIDIA, 2026.
<https://developer.nvidia.com/blog/winning-a-kaggle-competition-with-generative-ai-assisted-coding/>

**[94]** Kaggle. Progression System.
<https://www.kaggle.com/progression>
