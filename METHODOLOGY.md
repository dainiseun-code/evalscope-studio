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

## What travels in a snapshot

The live and offline clients render the same population counts. The offline
client cannot access the original evaluation frame. Raw HTML bytes are the
on-disk size; gzip bytes are a separate measure of compressibility, not the
size of the file a colleague opens.

The E1 production build, before chart modules or report data, measured
**227,923 bytes raw and 71,523 bytes gzip** for the standalone template.
Snapshot comparisons in this document use gzip level 6.
