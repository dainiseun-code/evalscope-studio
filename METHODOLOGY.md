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

## Searching for weak slices

An exhaustive search on the same labels used to judge a rule rewards chance.
We partition first. Row-level classification uses a seeded, truth-stratified
50/50 split; grouped classification uses two-fold stratified **group** splits.
The actual sample sizes need not be exactly half. The assignment is shared by
models and lenses. FNR consumes positive rows only, FPR consumes negatives
only, and the B-regression lens measures `A correct AND B wrong` over **all**
rows. A missing eligible class is not an invitation to pool the halves.

The scan's quantiles, retained categories, the tree's imputation values and
its split thresholds are learned on eligible Discovery rows only. Missing,
rare and previously unseen categories have explicit indicator semantics. Tree
numeric inputs round to Float32 **before** comparison against sklearn's
double-precision threshold. In particular the complement of an ordinary
one-hot level includes nulls; the complement of `MISSING` excludes nulls;
the complement of `OTHER` includes the retained levels **and nulls**. Rules,
table filters and the two copied snippets use the same typed predicate.

Let `s` be a slice's Verification mean, `c` its disjoint complement's mean,
and `m` the mean on **all eligible Verification rows**. The lift is
`d = s − m = (1 − n_s/n_v)(s − c)`. A Wilson interval describes a slice
**rate**, not its lift. For independent rows we jointly bootstrap the slice
and overall mean. Rate tests use one-sided Fisher against the disjoint
complement; loss tests use `(1 + count(d* ≤ 0))/(1+B_valid)`.

For grouped inference let `S_sg, n_sg` be slice sum and count in group g
and `S_g, n_g` the full eligible sum and count. Use the Hájek residual
`ψ_g = (S_sg − n_sg s)/n_s − (S_g − n_g m)/n_v` and
`SE² = G/(G−1) Σ ψ_g²`. Each whole-cluster resample recomputes both means
and its own `SE*`; a group drawn twice contributes two copies, not a squared
multiplicity. Nondegenerate replicates yield `T* = (d*−d)/SE*`. The interval
is `[d−T*_high SE, d−T*_low SE]` using the same finite-sample order ranks.
The one-sided test counts `T* ≥ d/SE` with a plus-one correction. Studentizing
matters when a few clusters carry most of the loss.

Both member and nonmember groups need Kish effective support
`G_eff = (Σn_g)²/Σn_g² ≥ 30` by default, and
`2^(−min(G_eff_slice,G_eff_comp)) × M < .05`. Many rows from one entity
do not supply many independent chances to observe a rare cluster regime.
Every frozen candidate, including failures assigned an effective p of one,
counts toward the Benjamini–Hochberg family `M`. A verified result requires
adequate support, valid inference, a strictly positive **lower lift bound**
and an adjusted `q < .05` at the defaults. Otherwise the candidate stays
visible as exploratory. Neither full-data supervised threshold tuning nor
repeated human searches after viewing Verification are protected by this FDR.

## Live explorer and local authority

Analysis requests carry a dataset version, ordered model choices and concrete
operating points. A successful load atomically replaces the version; a failed
load leaves the current dataset untouched. An in-flight result for a replaced
version is rejected rather than shown under a new dataset name. Immutable
score orders are shared across points. The per-version cache limits entries
and estimated bytes, and concurrent callers can share identical calculations.

Rows are selected on the original aligned population before sorting or
pagination. The copied code expects that same **full table in base order**;
replacing it with an exported subset before applying a capacity policy or
replaying a holdout is not equivalent. Feature comparisons use all matches
versus all evaluation rows, never the current page. Raw CSV/Parquet export is
an explicit local action and is separate from sample redaction in a report.

The service binds only to loopback. It checks the Host (including the bound
port) and same-origin browser context, and requires an unguessable per-launch
header token for inspect, load and exports. It is a local application, not a
multiuser service or a network-facing upload endpoint.

## Synthetic stories

Both presets return ordinary held-out prediction tables and mappings; the
studio computes their findings on load. `credit-showdown` uses population seed
20250301, repeated decisions on 4,000 synthetic customers and a binary outcome
drawn once from a latent logistic risk. The baseline sees only part of that
risk. The stronger model sees more signal, misses the west/new-tenure
interaction, and receives additional noise in the final 28 days. Its score
distortion changes both slope and offset. The third model uses a monotone
correction fitted on a **separate synthetic population** (seed 9100). It does
not fit to the displayed rows. Independent development populations (9101 and
9102) were used to check the story design. Application fields are in coarse
reporting bands; `noise_band` carries no signal by construction.

`imbalanced-fraud` uses population seed 20250402. Two risk estimates observe
different parts of a rare-event process. Scores are quantized, so a scalar
cutoff can exceed review capacity. **Inspect alerts** uses the full frozen
decision policy (including the ordinal boundary) rather than reapplying the
cutoff after filtering. Neither generator changes the normal support floors,
bootstrap draws or FDR criteria.

## What travels in a snapshot

The live and offline clients render the same population counts. The offline
client cannot access the original evaluation frame. Raw HTML bytes are the
on-disk size; gzip bytes are a separate measure of compressibility, not the
size of the file a colleague opens.

Each example is stored at most once in a single bounded row pool. Cohort
references point **into that pool**, not into a private table on disk. An
exact population count comes from a captured aggregate. An uncaptured chip
combination can be searched over the embedded pool but its population count
is unknown. In particular zero matching samples does not imply zero matching
records. Offline grid previews do not rerun bootstrap, refit a threshold or
discover a new slice. Paired intervals and holdout results belong to their
captured operating points.

`--no-samples` (or a zero cap) removes the row pool and individual score
points from HTML **and** JSON. If a filter literal is withheld, the capture
still describes the original selected cohort. This is sample redaction, not
a guarantee of anonymity: aggregate counts and scores, the model and column
names, dataset name, and supported subgroup findings are meant to be shared.
Review those before distributing a sensitive report.

The initial production build, before chart modules or report data, measured
**227,923 bytes raw and 71,523 bytes gzip** for the standalone template.
Once chart modules, table support, and the lossless JSON reader were added,
the production template measured **848,102 bytes raw and 277,086 bytes gzip**.
Snapshot comparisons in this document use gzip level 6. The JSON reader
preserves distinct 64-bit integer IDs even when they are too large to display
as JavaScript `Number` values without rounding.

### Demo measurements

`uv run python scripts/measure_demos.py` evaluates each frozen preset using
its default points, inference settings and 200-row sample cap, writes the
actual single HTML file and compresses those same bytes. These are
development measurements, not sizes inferred from package metadata.

| Complete demo | On disk (bytes) | Gzip level 6 (bytes) |
| --- | ---: | ---: |
| `credit-showdown` | 1,503,583 | 404,629 |
| `imbalanced-fraud` | 1,173,641 | 319,041 |

## Regression and sample weights (v1.1)

For `task="regression"`, residuals are defined as `residual = prediction − truth` so positive residuals indicate overprediction. Reported metrics are MAE (`mean |r|`), RMSE (`sqrt(mean r²)`), `R²` (`1 − SSE/SST`, unavailable when truth variance is zero), mean bias (`mean r`), and median absolute error. Overview displays a parity plot (`prediction` vs `truth`, replaced by a binned 2D summary under `--no-samples`), a residual Q–Q plot against standard normal quantiles, and UTC residual trends (`mae`, `rmse`, `bias`).

When `--weight-col` is supplied, weights must be finite, nonnegative, and have a strictly positive sum; the weight column is excluded from candidate slice features. Normalized estimands (rates, Brier, log-loss, ROC-AUC, step-AP, calibration ECE/MCE/Murphy, regression MAE/RMSE/R²/bias/median_abs_error, and slice means/lifts) use observation weights, while `Top-K` capacity remains a row count. Bootstrap inference draws unweighted row or cluster indices under the declared scheme **and then applies observation weights inside each replicate**, avoiding double-weighting of both selection and contribution. Both raw row `support` and `weighted_support` are reported, and weighted slices use weighted bootstrap uncertainty rather than integer Wilson or Fisher counts.

## Multiclass classification (v2.0)

For `task="multiclass"`, `class_labels` declares the exact ordered class vocabulary (`K >= 2`) without silent alphabetical reordering; probability models map one score column per class in `class_labels` order, while `:hard` models supply single class labels from `class_labels`. Every probability row is validated to lie in `[0, 1]` and sum within `1.0 ± 1e-4`. Argmax decisions and per-row top-`k` class rankings (`top_1_class_accuracy` .. `top_{min(5, K)}_class_accuracy`) break exact ties by selecting the lowest declared class index via stable sorting, kept distinct from binary `Top-K%` review capacity. Macro precision/recall/F1 and macro one-vs-rest ROC-AUC/AP average across classes with non-zero denominators and disclose any excluded classes in `reason`; `multiclass` calibration reports confidence reliability (`max_k P_ik` vs correctness) alongside per-class OvR curves. Slice discovery supports `overall_error`, `class_error` (targeting a specific `target_class`), `log_loss`, `brier`, and `model_b_regression`, and emits `schema_version="2.0"`.

## Benchmarks and performance

All scale benchmarks (`tests/test_benchmarks.py`) run with default v1.0 settings (`seed=42`, `bootstrap_rounds=500`, `interval_level=0.95`, `min_slice_support=50`, `min_verification_groups=30`, `fdr=0.05`, `max_sample_rows=200`, cluster mode across 4,000 groups, 2 models, 1 pair) on Apple Silicon macOS (8 logical CPUs), Python 3.12.12, Polars 2.2.0, NumPy 2.5.5:

- **200,000 rows interactive filtered page (`/api/rows`, compound Disagreement + Feature filter, sort, distributions, page=50):**
  - Polars-only query: **13.0 ms**
  - Loopback FastAPI cold request: **14.3 ms** (warm cached: **1.2 ms**; target `<150 ms`)
- **200,000 rows full report (`evaluate` + HTML/JSON/Markdown export):**
  - Cold end-to-end: **3.322 s** (target `<5 s`)
  - Warm cached server endpoints + snapshot export: **0.007 s**
  - Phase breakdown: loader + prepare **0.050 s**, metrics (no bootstrap/slices) **0.110 s**, 500-round cluster bootstrap **2.440 s**, pair comparison **0.003 s**, Discovery + Verification slices (2 lenses) **0.493 s**, snapshot HTML/JSON/Markdown bundle injection **0.010 s**
- **520,000 rows compound filter + full CSV export (10,000 groups):**
  - Compound filter (`only_a_right` + `region == "west"` + `tenure_months < 12`) + CSV export: **0.005 s**, peak RSS **555.9 MB**, exact row IDs and totals verified.
