# Analysis plan

Written on 23 December 2026, before any model was trained in this project. Changes made later are logged with their reason in DECISIONS.md.

## 1. What was known when this plan was written

- A pilot by the author's side had already run cross-validation on Who&When and TRAIL. Features, network size and the two losses come from it, so the main cross-validation is not blind. The article says so.
- No model had been run on the tau-bench failures (29 runs) or on LongRCA Bench (1,140 runs).
- For LongRCA Bench, one structural summary had been printed: number of files, record fields, record counts, counts of speaker names, and counts of the role marked as responsible. No wasted share and no distribution of the marked step had been computed.

## 2. Data roles

| Corpus | Runs | Use |
|---|---|---|
| Who&When, CaptainAgent | 126 | main, trained together with Magentic-One |
| Who&When, Magentic-One | 58 | main |
| TRAIL on GAIA | 96 | main, trained on its own (second definition of the target) |
| TRAIL on SWE-bench | 14 | side check |
| AgentRx, Magentic-One | 44 | second annotation |
| AgentRx, tau-bench retail | 29 | untouched test, run once after the freeze |
| LongRCA Bench, five sources | 1,140 | large untouched test after the freeze, then cross-validation inside the corpus |
| StepFinder | 4,168 | extra training data, one ablation |

TraceElephant is left out: its single archive sits on a host that this session cannot reach.

## 3. Folds

Five folds: SHA-256 of the normalised first 160 characters of the question, modulo 5, the same for all sources. All runs of one question are in one fold. The whole protocol is repeated with five salted hashes and the spread is reported. Vectorisers, scalers, tuning and conformal calibration see training folds only.

## 4. Primary endpoint

Energy score of Proposition 2 (CRPS of the wasted share) in the central cost scenario (Qwen3.6-35B-A3B on A100, prompt caching on), averaged over runs within each system, then over CaptainAgent, Magentic-One and TRAIL on GAIA with equal weight. Lower is better.

Family A, two confirmatory comparisons:
1. WEAVER against the position-only network.
2. WEAVER against LightGBM with every feature that WEAVER receives.

## 5. Untouched tests

After the freeze, WEAVER, the position-only network and LightGBM are trained once on all 184 Who&When runs, with the configuration chosen by five-fold cross-validation on those runs, ten seeds. They are then applied to:
- the 29 tau-bench failures;
- the 1,140 LongRCA runs. The call models of the five sources are written after reading ten runs of each with the labels hidden. Endpoint: energy score per source, averaged over the five sources with equal weight.

Family B, four comparisons: {tau-bench, LongRCA} x {position only, LightGBM}.

Cross-validation inside LongRCA (grouped by question) starts only after these results are saved.

## 6. Tuning

Every learned model gets 20 configurations, drawn once with seed 0; the first one is the default of the pilot. Inner cross-validation uses the four remaining folds of each outer split. Selection criterion: energy score averaged over the systems of the training corpus. The chosen configuration is retrained with ten seeds and the ten predicted distributions are averaged.

- Networks: hidden units, dropout, learning rate, weight decay, epochs, number of text dimensions, loss (exact call, energy score, both). WEAVER stays below 1,000 parameters in every configuration.
- LightGBM: objective (binary or softmax over the run), leaves, learning rate, trees, minimum leaf size, L2, feature fraction, text dimensions. The raw scores go through the same softmax over the run.
- Ridge and quantile boosting on features of the whole run: 20 configurations each.

## 7. Statistics

- Paired differences per run, clustered by question across all systems.
- 95% intervals: percentile bootstrap over questions, 5,000 resamples.
- p-values: two-sided sign-flip permutation test over questions, 10,000 draws.
- Holm correction inside family A, inside family B, and inside the exploratory family (family C), separately.
- If WEAVER and LightGBM do not differ, the article reports the interval of the difference and says that they are close.

## 8. Other metrics

Mean absolute error of the median share; error on the energy after the error by role (sum over roles of the absolute difference of shares); coverage and mean width of the 80% interval, raw and conformal; bias of the total estimated wasted energy; accuracy on the exact call.

Conformal correction: for each run, the smallest nominal level whose central interval contains the annotated share is computed from out-of-fold predictions on other questions of the same system; the level used for a test run is the finite-sample 80% quantile of these levels.

## 9. Exploratory analyses (family C)

Ablation (content features, each relation, text, energy features, loss, size); transfer between corpora and systems; calibration curve; sensitivity (seven scenarios, hidden prompt parts, the erroneous call counted or not, token counter, label of the second team); energy left d calls after the error; StepFinder runs as extra training data; cost on CPU; relation weights and a shallow tree fitted to the scores; reading of the 30 runs with the largest error; blind reading of 40 runs by an LLM.

## 10. Negative control

With training labels replaced by random calls of the same run, the energy score must not beat the constant baseline.
