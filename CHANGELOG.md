# Changelog

## 2.1.0 (December 2026)

A premium and a standard chain per role, and one switch between them. A role gives either `chain` or both
`premium` and `standard`; `[router] grade` sets the grade at start, `router.set_grade()` switches it for the
requests that start afterwards, and `complete(..., grade=...)` picks a grade for one call. `Attempt` and `Result`
have a new field, `grade`: the grade whose chain served the request, or `None` for a role without grades. A grade
chain left with no model serves the role's other chain, with a warning. Nothing changes for roles with `chain`.

Also: a key a role does not know is now reported in `router.warnings` (2.0.0 ignored it silently), and the loader's
warnings are logged before the router's own. `complete()` no longer goes through `chain_for()`, so a subclass that
overrides `chain_for()` changes what `chain_for()` shows, not what a request gets.

## 2.0.0 (2026-11-14)

First public release: the routing layer of a multi-agent system I built and have run in production for months,
rewritten as a standalone library with its own test suite. Fallback chains per role, a spending cap per role that
reserves each call's worst case before it is sent, rate limits per API key, a circuit breaker per model, and a ledger
of every attempt with its cost. Live check against the OpenAI and Anthropic APIs on 14 November 2026.

On PyPI as `zerda-llm-router` (the name `llm-router` belongs to another project); the import name is `llm_router`.
