---
name: agent-report
description: Use at the end of an implementation or fix, including partial or blocked work, to return the numbered final report used by the local OpenCode agents. Also use when a task report is explicitly requested.
---

Write the report in the final reply. Save a separate report only when the task or the project requests a file. Use the headings below in order. Keep a small change to a line per section where possible. If the task specifies a different output contract, follow that contract.

# Final Report

## 1. Summary

State the outcome and completion status. For partial work, name the acceptance criterion still open.

## 2. Files Changed

Give repo-relative paths and a brief purpose for each file or related group. Include additions and deletions. If the task calls for proposed code, follow the shared diff-hunk convention. Distinguish your changes from pre-existing user edits.

## 3. Behavior Changes

Describe the observable before/after difference for a caller, CLI user, or operator. For a structural tidy, state which behavior was preserved and what check supports that statement. Include commands, defaults, units, or schema changes if they affect use.

## 4. Verification

List the exact commands executed, their scope, and actual results. Include test counts or measured values where available. For a failure, name the file or test, diagnostic, and a concrete correction if supported. Link the run artifact when one was produced. Classify a failure as pre-existing only when supported by a baseline.

## 5. Skipped Checks

List relevant unexecuted checks and why. Give the reproducible command or prerequisite when useful. A command that ran and failed belongs under Verification. Use “None” when all relevant checks ran.

## 6. Assumptions and Risks

Record assumptions that affected the implementation, evidence gaps, or remaining operational risks. When no material item remains, write “None identified.” Include task-specific evidence or a suggested commit message only when requested.
