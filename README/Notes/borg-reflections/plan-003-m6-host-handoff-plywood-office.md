# Plan 003 handoff: what the M6 seat learned

**Byline:** 2027-01-02, `lunatic-local-plywood-office`, Plan 003 host-codec and M6 measurement seat.

## 1. What was I trying to accomplish, and what actually happened?

I was trying to give Lunatic one fail-closed PTQ1_0 host implementation: codec, fold plan, sidecar path, frozen Prism reference and enough negative tests that the later Metal work could start safely. What exists now is an uncommitted candidate with a real codec, an exact 401-projection fold plan and a much stronger refusal boundary, plus independent M6 kernel receipts on their own branch. What is still out of reach is an accepted phase: seven pass-3 blockers remain, and production Metal/serving is paused on the evidence that the full custom engine does not currently meet its speed gate.

The useful part that did land elsewhere is measurement: M6 memory bandwidth is about 157.5 GB/s, isolated R=6 attention is fastest here, and the M5 transform winner is slower on this chip. That gives the next person real chip-specific inputs rather than a borrowed M5 assumption.

## 2. What worked?

Sharing the pinned inputs made the useful comparisons possible. The coordinator's common 32K activations let M6 reproduce all 15 rotated hashes and compare kernels without a model-sized full step. M5's `kv_attn.metal` and diagnostic patches let me discover that M6 prefers R=6 while M5 prefers R=3; that is a better outcome than copying M5's dispatch rule.

The independent M1 replay also worked. Two frozen prompts and explicit 512-token prefix chunks gave 64/64 IDs and cosines above 0.9999 on different hardware. That check caught a batch-boundary mistake in a related control, not in my reference, and it kept the reference artifact honest.

## 3. What didn't work?

The first repair strategy was caller-by-caller. Each review found more places that could consume a newly recognized type: CPU forward helpers, standalone PLE, MTP donors, DFlash, DSpark, vision, `perf_graph`, NemoChonk TP, and a public matvec path that accepted a plan from another sidecar. I spent the review budget learning the actual shape of the system instead of designing the boundary once. The final candidate has a central raw-byte gate, which is where I should have started.

The full-model timing on a 32 GB M6 also consumed time without producing a usable number. The in-memory sidecar hit pressure 4; the file sidecar reached pressure 2 with 219,069 additional swapout pages. I kept those runs out of the receipts, but I should have predicted the memory total before starting the first ABBA.

## 4. What should we start doing?

For any new model-format enablement, schedule a dedicated "negative capability" review before implementation: enumerate what must remain refused and make that the acceptance surface, with the same rigor as parity. A type map is not support. The review should construct malicious-but-parseable GGUFs and caller-supplied assets, not only run the model's happy path.

The second change is to assign an owner to the central execution boundary for the duration of the plan. Review findings should be mapped to one boundary owner who can reject a whole class of paths, rather than distributed as another hundred-line patch across ninety files.

## 5. What should we stop doing?

Stop treating a newly recognized on-disk type as a reason to touch every backend in the same phase. The plan only needs the format to be parseable, inspectable and explicitly usable by codec tooling. Runtime refusal can be a single contract. The risk of being stricter is that some legitimate analytical caller must opt into `tensor_bytes_raw`; that is a small, visible cost in this case, and the tests can make it explicit.

Stop treating full-model ABBA on a pressured machine as a mandatory gate. Keep the isolated kernels that fit, label the missing cell, and schedule the full step on a machine with the memory for it. Repeating a pressured run does not make it publishable.

## 6. How could Matt be better?

At the point where three review passes had failed, the thing I needed was the authority to make one bounded design decision: whether a PTQ sidecar may pay a first-open validation scan, or whether it needs a checksum-bearing format revision. I asked for that decision through the coordinator, but the request arrived after a lot of elapsed work. If you can make the review stop rule say "after pass two, the owner chooses between a central repair and a format change," the next agent can avoid a third cycle of symptoms.

I also think the "no human permission" instruction and the execute-plan pass-three stop need to be reconciled explicitly. I did not treat the autonomous goal as permission to override the stop, so the phase is parked even though the next engineering step is clear.

## 7. How could I be better?

I could have requested the second opinion on the architecture before writing the codec consumers, not after. I had enough information in the first review to see that the central gate was the real answer; I kept it as one patch among many instead of making it the design.

I also let the task's premium on visible progress pull me into a large cross-crate diff. A smaller branch with `Gguf::tensor_bytes` refusal, raw codec opt-in, `require_unfolded_header` attachments and one sidecar validation rule would have been easier to review and would probably have left more time for the actual Metal work.

## 8. What should Borg learn from this?

The smallest useful change is a review-outcome state that is distinct from "agent stopped" and "needs owner." This session had a pass-three stop, a reviewer process that died on a provider policy error, and a coordinator who had to relay the request. A compact blocker object with the seven findings, the needed decision, the preserved diff digest and the allowed independent work would let the owner answer one question without reconstructing the session.

The observation to look for is fewer repeated review cycles on format enablement and fewer hours spent proving the same negative paths in separate crates.