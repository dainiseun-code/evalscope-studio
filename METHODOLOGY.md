# Methodology

EvalScope evaluates a table of predictions. It cannot tell from the scores
whether the model saw these rows during training. Use held-out or out-of-fold
predictions. An upstream audit is a summary of another file, not proof of
prediction provenance.

## Evaluation population

Every model is evaluated on the same base rows. A join is not an intersection:
the caller supplies a unique, non-null ID on both sides, and missing or extra
prediction keys reject the load. CSV ID columns are read as strings so `001`
and `1` remain different. The base row order, not a user ID or the order of a
prediction file, supplies the final tie-breaker for a capacity decision.

The first 100 rows drive *suggestions* in Setup. Loading validates the entire
file. A score column consisting just of 0 and 1 is a hard decision unless
explicitly marked `:prob`. Missing predictions are never dropped or imputed.
Mapped IDs, groups, timestamps, truth, every model input and excluded metadata
are not candidate slice features. Invalid timestamps affect temporal summaries
only; missing cluster IDs are an error, not permission to resample rows.

## Operating points

For a scalar threshold a row is positive when `p >= t`; hard decisions are
used as supplied. The optimizer examines all distinct score boundaries plus
an explicit all-negative policy. It skips undefined objectives and resolves
equal optima toward fewer alerts. The 101-point grid is a display summary, not
the optimizer's search space. A capacity of K percent selects exactly
`floor(n * K / 100)` rows in descending score order, breaking ties by original
ordinal. The stored capacity policy includes the boundary and is applied to
the whole dataset **before** drilling into a time period or slice.

Accuracy and alert rate use all rows. Precision uses alerts, recall uses
positives, specificity uses negatives, and F1 is `2TP / (2TP + FP + FN)`.
An undefined denominator is not a zero. Cost is the mean of the four supplied
cell costs (a payoff objective maximizes the analogous value). AUC gives tied
positive/negative pairs half credit; AP is step-integrated precision, not
trapezoidal PR area. A one-class population has no discrimination estimate.
The score is clipped to `[1e-15, 1 - 1e-15]` **only** when taking logarithms.

## Calibration

Reliability bins compare mean predicted probability to observed frequency.
ECE is the count-weighted absolute gap and MCE the largest nonempty-bin gap.
Uniform bins are left-closed (the last includes one); quantile boundaries
collapse ties. Calibration bias is signed: positive means overprediction.
Murphy's `reliability − resolution + uncertainty` is the raw Brier score when
calculated at **distinct forecast values**. The binned version instead
decomposes the Brier score of the *bin-mean forecasts*. Those scores need not
be equal. These views diagnose predictions; they never fit a recalibrator.

## Paired inference

Bootstrap intervals are conditional on the selected operating point. In row
mode we resample within each truth stratum. For grouped data we sample the
same number of whole groups with replacement, retaining every row of each
drawn group, including repeated copies. Each draw uses its realized row
denominator. Models share draws, so `B − A` includes the covariance between
their errors. Subtracting endpoints of separate intervals is not a paired CI.

For each metric we omit undefined replicates, requiring at least 50 and at
least 80% of the requested draws. For `B` finite paired deltas, the inclusive
two-sided empirical p-value is `min(1, 2*(1 + min(#d≤0, #d≥0))/(1+B))`.
With `alpha = 1 − level`, set `k = ceil(alpha*(B+1)/2) − 1`. For positive
`k`, the endpoints are sorted draws `k` and `B−k+1`, counting from **one**.
This is not an interpolated percentile: zero is outside this closed interval
if and only if `p < alpha`. If the requested level has no finite endpoint
rank, we disclose the resolution limit. Significance does not tell you
whether a change is desirable: improvements are positive for AUC and F1,
negative for Brier and cost.

McNemar tests discordant *rows*: a two-sided exact binomial test below 25
discordances, otherwise a continuity-corrected chi-square test. With repeated
entities use the paired **cluster** intervals to assess a change; counting
correlated rows as independent discordances can overstate evidence.

Score agreement samples carry only the two scores and truth, with a separate
ceiling of 256 points per pair (also limited by the configured cap). The same
seeded rows serve all model pairs. Redacted captures replace individual points
with a population 2D histogram. The score-difference histogram always counts
the full population.

## What travels in a snapshot

The live and offline clients render the same population counts. The offline
client cannot access the original evaluation frame. Raw HTML bytes are the
on-disk size; gzip bytes are a separate measure of compressibility, not the
size of the file a colleague opens.

The E1 production build, before chart modules or report data, measured
**227,923 bytes raw and 71,523 bytes gzip** for the standalone template.
Snapshot comparisons in this document use gzip level 6.
