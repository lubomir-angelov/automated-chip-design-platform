---
name: tidy-first
description: Use when an existing function is hard to change, when planning a behavior-preserving refactor, or when a requested fix is tangled with cleanup.
---

1. Name the upcoming behavior change and the exact obstacle. If the current code already makes the change easy, implement it directly.
2. Establish what must stay stable. Run the closest existing test. If it misses the relevant contract, capture one observable example with a focused characterization test. During a bug fix, distinguish today's behavior from the desired result.
3. Pick one reversible structural edit that removes the obstacle. Rename a misleading variable, introduce an explaining local, or flatten a nested branch. Check evaluation order, side effects, errors, and resource lifetimes.
4. Rerun the same characterization check after the tidy. If behavior changed, correct the tidy before building on it. Then make the requested change and verify its acceptance case.
5. Keep structure and behavior independently reviewable. Distinct hunks or edit steps are sufficient. Make separate commits only within an authorized commit workflow.

Example: a parser mixes header detection and numeric conversion. To add a header spelling, change its existing lookup directly if one exists. If repeated header predicates obscure the rule, first consolidate those predicates and check the existing spellings. Add the new spelling in the next edit.
