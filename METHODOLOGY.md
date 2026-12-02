# Methodology

EvalScope evaluates a table of predictions. It cannot tell from the scores
whether the model saw these rows during training. Use held-out or out-of-fold
predictions. An upstream audit is a summary of another file, not proof of
prediction provenance.

## What travels in a snapshot

The live and offline clients render the same population counts. The offline
client cannot access the original evaluation frame. Raw HTML bytes are the
on-disk size; gzip bytes are a separate measure of compressibility, not the
size of the file a colleague opens.

The E1 production build, before chart modules or report data, measured
**227,923 bytes raw and 71,523 bytes gzip** for the standalone template.
Snapshot comparisons in this document use gzip level 6.
