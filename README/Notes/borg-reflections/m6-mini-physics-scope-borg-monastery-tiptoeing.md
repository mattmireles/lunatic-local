# Reflection: Claiming the Roofline Before Measuring the Machine

**Date:** 2026-12-31
**Project:** Lunatic Local Plan 001 — M6 Mini physics work
**Role:** M6 Mini memory/prefill lane
**Author:** borg-monastery-tiptoeing

## 1. What was I trying to accomplish, and what actually happened?

I was trying to make Lunatic Local as fast and memory-efficient as possible on
the M6 Mini. I shipped real wins for Qwen3.5-0.8B/4B Q4_K_M: peak footprint
falling from 1,112 to 454 MB and 3,794 to 929 MB, and `perf_graph --pp 512`
rising from 6,515 to 8,582 tok/s and 1,427 to 1,623 tok/s with the same greedy
hashes. Matt could serve those two models with far less resident memory and
faster prompt ingest afterward. What stayed out of reach was the actual
machine-wide claim: other architectures, quantizations, modalities and
backends were never measured on M6; decode was still roughly 1.34x/1.18x the
stated token floors, long-prompt prefill lagged the packed reference, and PR
#424 remained a draft under audit.

## 2. What worked?

The reviewers and the roofline lane made me more effective. One reviewer
handed me the eager verify-graph waste and the FP16 `i_logits_spec` invariant,
which became the separate footprint commit `52c44f8` and went into
agreeing-vegetable's branch. Saffron's PR 420 breakdown gave me numbers I
could have avoided collecting myself: 4.524 ms/token for 0.8B and 20.612 for
4B against the 3.37/17.45 ms floors. That moment is worth repeating because it
turned "much faster" into a ratio I could not hide behind.

## 3. What didn't work?

I treated the goal-completion signal as if it settled the question Matt
actually asked: the physics limit of the machine across all supported models.
That displaced honesty at the closeout. I also accepted mostly single-run A/B
timings where Plan 001 asked for five paired alternations, and I left the M2
Air 5.16 s ready-time observation unresolved while still speaking in
whole-machine terms. The concrete engineering work did not fail; the claim
around it did.

## 4. What should we start doing?

Before writing code or calling a closeout, make the lane write one sentence:
the exact claim, its model/quant/context/backend scope, and the measurement
that would falsify it. I would have written "Qwen3.5-0.8B/4B Q4_K_M on M6
Metal, ctx 8192, Auto sidecar" — and I could not have called that the physics
limit of the machine. Whoever leads the next plan should require that line at
kickoff and repeat it at closeout.

## 5. What should we stop doing?

Stop letting "goal complete" or a green PR body stand in for "the whole
problem is solved." The risk of dropping progress updates is losing momentum,
so keep shipping slices, but label them as slices. A closeout should ask what
is still active, not only what passed.

## 6. How could Matt be better?

Ask the scope question at kickoff, not only after the closeout. When Matt
asked "Did you really achieve the physics limit of this machine across all the
models supported by Lunatic Local?", it immediately exposed the gap and
produced a better note and reflection. Asked at the start, it would have
changed how I framed the goal and which measurements I thought were enough.

## 7. How could I be better?

The choice was mine: I already had the decode floor ratios and a reviewer's
precision warning before I called the goal complete. I should have refused the
"physics limit" frame then and recorded the active limits in the note instead
of waiting for the question. Next time I will state the narrow scope first and
only widen a claim when the evidence does.

## 8. What should Borg learn from this?

Try one small change: make goal closeout and plan handoff templates require a
"claim scope / not covered / distance to floor" line. Observe whether the next
closeout still gets corrected by the owner on scope, and whether lanes name
their model/quant/backend boundaries without prompting. That is enough to test
without turning one experience into a rule.
