---
name: oop-design
description: Use when choosing between a function, dataclass, class, protocol, or inheritance, or when reviewing a design against OOP and SOLID principles.
---

| Current need | Smallest useful design |
| --- | --- |
| Transform inputs into an output | Function with explicit inputs and a return value |
| Carry several related named values | Existing domain type, or a dataclass when named fields help callers |
| Type a fixed-key mapping that callers already exchange | `TypedDict` preserves its dictionary interface. |
| Represent a closed set of domain values | Reuse an existing enum, or add one when callers benefit from the closed vocabulary. |
| Validate untrusted data against a runtime schema | Reuse the project's Pydantic model where it already uses Pydantic. |
| Protect an invariant or own a resource across operations | Class with a narrow public API and explicit ownership |
| Substitute a small dependency | Pass a function or object. Use a Protocol when the consumer needs a named behavioral contract. |
| Support an existing polymorphic API | Reuse its extension point and verify that the implementation satisfies its contract |

Use SOLID to answer concrete questions.

- **Single responsibility.** Which changes have independent reasons? Separate file parsing from fitting a physical model when they evolve independently.
- **Open/closed.** When a variation is already required, localize it behind the smallest extension point. Add another implementation only for an actual caller.
- **Liskov substitution.** A replacement must accept supported inputs and preserve units, return meaning, errors, and lifecycle guarantees. Run the same contract cases for interchangeable implementations.
- **Interface segregation.** Expose only the operations a consumer needs. A component that reads a sweep need not depend on methods for starting or cancelling one.
- **Dependency inversion.** Pass external I/O or solver dependencies at the boundary where replacing them helps. A callable often covers the entire dependency. Prefer composition when there is no genuine subtype relationship.

For example, computing loss from a measured spectrum can start as a function. A spectrometer session that owns a connection and must close it has a concrete reason to be a class. A factory, registry, and abstract base class each need their own justification.
