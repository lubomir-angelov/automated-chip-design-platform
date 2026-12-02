---
name: clean-code
description: Use when implementing or reviewing a feature or bug fix for readability, redundant code, dead paths, or unnecessary abstraction.
---

Start at a real caller. State the observable result in one sentence and identify the existing code that owns it. Look for an existing operation with the same contract before adding one.

- Express the common path so it reads top to bottom. A named intermediate value or an ordinary loop is worth a few lines when it makes order, units, or error handling obvious.
- Keep functions small and testable. Isolate side effects at the boundary that owns them. Keep state local or pass it explicitly. Introduce global mutable state only when the design requires it and explain its lifetime. Add compatibility layers only for an identified caller or data contract.
- Give each new helper a job you can name in domain language. Inline pass-through wrappers unless they enforce a boundary, preserve a public contract, or substantially clarify the caller.
- Extract shared logic when the callers depend on the same rule and should change together. Two formulas that happen to match today can represent different physical assumptions.
- Preserve distinctions between missing, zero, empty, and failed. Keep defaults that the API actually promises. Preserve exception types and logging that callers rely on.
- Read the finished diff as a deletion exercise. Remove imports, flags, branches, and helpers made obsolete by this change. Check public exports, registration, and externally used entry points before deleting a symbol.
- For a review request, give the location, the specific cost to the reader, and the smallest correction. Leave the working tree alone unless asked to edit.

Stop when the request is satisfied, the checks support it, and every changed line has a reason. A line-count target can reward exactly the wrong edit.
