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

## What travels in a snapshot

The live and offline clients render the same population counts. The offline
client cannot access the original evaluation frame. Raw HTML bytes are the
on-disk size; gzip bytes are a separate measure of compressibility, not the
size of the file a colleague opens.

The E1 production build, before chart modules or report data, measured
**227,923 bytes raw and 71,523 bytes gzip** for the standalone template.
Snapshot comparisons in this document use gzip level 6.
