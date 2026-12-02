---
name: api-and-storage
description: Use for FastAPI routes and schemas, health and readiness endpoints, cross-service clients, database queries, ORM models, or Alembic migrations.
---

## HTTP services

- Trace a request through the route, domain operation, and persistence boundary. Keep the route responsible for parsing, validation, status codes, and response mapping. Put business rules in the existing service module and queries in the existing repository module. Use a function when it suffices.
- Validate both request and response with the project's schema patterns. Preserve OpenAPI-visible contracts unless the user asks for an API change. Cover a successful request and the error or boundary case affected by the edit.
- Go through the service's API or client when crossing service ownership. Inject external dependencies at that boundary when it improves testing. Prefer explicit health and readiness endpoints, with readiness reflecting dependencies needed to serve traffic.

## Persistence and migrations

- Before creating an Alembic or other schema migration, explain the impact on existing rows, running readers and writers, deployment order, and rollback where relevant. Check whether the task can use the existing schema.
- Keep ORM models, migration steps, and repository queries in agreement. Keep queries out of UI/page-rendering code. Give each repository operation a clear, testable contract.
- Prefer a reversible migration when the data semantics allow it. Make data cleanup explicit and independently reviewable. Verify upgrade and, where supported, downgrade on disposable data. Follow the shared approval rule for destructive operations.
