---
name: results-doc-preference
description: Akhil wants a readable results document (questions/methods/results/figures) produced every analysis round
metadata: 
  node_type: memory
  type: feedback
  originSessionId: 55f18ad3-1c5e-4670-9e37-731fdf208806
---

Every time an analysis round finishes (e.g. each phase/sub-phase of the [[rnn-modeling-subproject]]),
produce a **readable results document** for Akhil to review and validate — structured as:
**the question asked → how it was tested → the main result** (with figures embedded/linked when
they help). Not a terse changelog; a document a scientist can read and sanity-check.

**Why:** Akhil validates the science by reading these; a scannable question→method→result format
with figures is how he wants to consume every round of results, for ease of use.

**How to apply:** Default to producing this doc at every analysis boundary without being asked.
Render it so figures are visible (an Artifact, or an HTML/MD file in `RNN_modeling/report/`). Lead
with the question, state the test/method plainly, give the result + caveats, show the figure.
