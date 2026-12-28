# [Feature Name] Plan

**Date:** YYYY-MM-DD
**Status:** Planned | In-Progress | Complete | Killed | Stalled | Superseded
**Progress model:** Phase task checkboxes only

## Executive Summary

**User intent:** [What the owner wants, why, and what they explicitly exclude. Cite the original request and dated amendments. Say what each amendment replaces.]

**Owner technical specifications:** [Only when supplied. Preserve the owner's terms, conditions and source for each requirement. Distinguish preferences from mandates. Otherwise delete this paragraph.]

## Scope and Constraints

[What must stay true and why. Cite the binding rule, existing interface, measurement or concrete failure. Refer to owner decisions above rather than repeating them.]

**Invariants and non-goals:** [What must stay true whatever the implementation, and what the plan deliberately does not change or build. Cite the binding rule or owner exclusion. Otherwise: None beyond the constraints above.]

**Rollback or refusal path:** [How to disable, revert or safely refuse if a step fails or a prerequisite is missing. Otherwise: None: why no rollback or refusal applies.]

## Solution Overview

[Explain consequential engineering choices and tradeoffs. These choices are revisable. Keep shared interfaces, costly failure modes and irreversible steps explicit. Leave routine implementation details to execution.]

**Open decisions:** [Only unresolved choices that materially affect delivery. Otherwise delete.]

## Implementation Phases

### Phase 1: [Outcome]

**Skills:** [Backticked existing skills for this phase, e.g. `phase-audit`]

**Difficulty:** [Trivial | Moderate | Hard | Mega hard] - [reason]

| Sub-task                                  | Task                 | Difficulty | Effort |
| ----------------------------------------- | -------------------- | ---------- | ------ |
| [Whole phase, or a sub-task that differs] | software-engineering | Trivial    |        |

- [ ] [Independently deliverable milestone]

**Verification:** [Which acceptance criteria apply? If proof is unavailable, name the specific action that must wait and what can still proceed.]

## Success Criteria

- [What proves each requested outcome and technical specification, including material failure cases. Freeze experiment thresholds and stopping rules before results.]
- **Real-surface check:** [On the built candidate, name the actual surface, user-equivalent configuration, safe target, action and expected result. For internal work: Real-surface proof: N/A (non-user-facing).]

## References

[Only sources needed for handoff that aren't cited above.]
