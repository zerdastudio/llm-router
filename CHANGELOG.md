# Changelog

## 2.1.1 (December 2026)

Fixes from reviews of 2.1.0; each one has a test that fails on 2.1.0.

- **Security: a gateway's key was sent to Anthropic.** With `transport = "anthropic"`, the `base_url` of the provider
  was dropped without a word: every call went to the SDK's default address, Anthropic's own unless the environment
  says otherwise, with the key and the messages meant for the gateway. Now the client is built with it. If you had a
  `base_url` there, consider that key disclosed and replace it, and write the address without the final `/v1`, which
  the SDK adds. `AnthropicTransport` takes `base_url`, as `OpenAICompatTransport` does.
- **A budget window could close for good.** A call that came back after the window it was reserved in had ended
  charged the next window without starting it: the role could stay refused until a restart, and the error said the
  window "resets never". Now a window that ends while calls are in flight is followed at once by the next one, and
  a cost charged while no window is running opens one: every window ends.
- The worst case of a call counts the cache-read price as well, when it is the highest input price.
- After every call has ended, nothing stays reserved (a float remainder no longer lingers in `reserved`), and a
  cap filled exactly (three calls of $0.10 on $0.30) takes its last call.
- **The half-open breaker.** The breaker is read just before each model is called, the wait for a key included, not
  once when the request starts: a model that opened in the meantime is skipped (and its key gets back the room taken
  for the call; if it opened during the wait for its own key, and the request would end without having called any
  model, it is tried after all; a retry already paid for goes ahead), one whose cooldown ended in the meantime is
  tried. A model skipped on the way, or
  left without a free key, no longer takes a place in `max_chain`. The one trial is taken there, held for the whole
  attempt, the wait for a key included (it no longer expires during a call slower than the cooldown), and goes back as
  soon as the request leaves the model without a verdict: a request that never calls the model, or is answered earlier
  in its chain, no longer keeps other requests away from it, and a request with another model to call no longer tries
  it while another request does. As before, a request whose models are all skipped tries them all, the one on trial
  too. `CircuitBreaker` has `peek` (the verdict, without taking the trial), `probe_id` and `admit(key,
  until_done=True)`; `done`, `success` and `failure` take the trial's number (`NO_PROBE` for a request that holds
  none), so a request never ends a trial another request holds. A breaker of your own passed to `Router(breaker=...)`
  must take the new arguments. Any answer ends a run of failures: a text cut short, or a refusal, as well as a full
  answer.
- A request cancelled while waiting for a key is written to the ledger (`cancelled`, cost 0: nothing was sent).
- When the last model's text is cut short too, the first text cut short is the one returned, with its own usage,
  as with any other chain.
- A reply with no usage block, or one with no token count in it (every count null; a cost, a time or a label is not a
  count, while a count written as a string, such as "12" or "12.0", is one), is priced at zero with a warning, as
  documented (`Response.usage` is `None`), every time, also when a transport returns the same `Response` twice; the
  warning says when a transport's own reported cost was charged instead, and only when the router took it.
- **The rate limits belong to the key.** The same secret under two variables, or in two providers, is one key
  with one set of buckets, with the strictest of the limits written for it, whatever the order of the providers;
  `router.warnings` says so. A key copied with a trailing newline is the same key.
- A key variable that is empty or missing is reported in `router.warnings` even when other keys remain, and a
  provider without keys has its limits, its transport and its models checked all the same.
- **What a reply says.** An Anthropic text cut by the context window is `truncated`, not a full answer
  (`Response.finish` has the new value `"context"`; more output room would not help, so it gets no retry). An
  OpenAI-compatible reply stopped by the content filter is a refusal: it moves on, does not count against the model, and
  the text it had written is dropped. One whose generation ended with an error (`finish_reason` "error" in a 200) is a
  failure of the model, charged for what it used (`Response.finish` has the new value `"error"` too).
- **Reasoning tokens outside `completion_tokens`** were not charged when the provider also gave their number. Now the
  total says where they were counted.
- A `Usage` from your own transport with a field that is not a number (`None`, say) no longer breaks the request after
  the call was paid: the field is read as zero, with a warning, and the attempt is in the ledger.
- `role_spent`, and `RoleBudget.spent`, are the spending of the current window even when the last one ended a moment
  ago, and a cost given to `add()` after a window ended opens the next one instead of going into the old one.
- **`free = true` means free.** Prices written next to it are ignored (they were charged), and a cap that is full, or
  passed, no longer refuses the model. If its provider reports a cost above zero, that cost is charged and the cap
  limits the model from then on. `ModelSpec` has the field `free`.
- A negative `max_output_tokens` is refused with a `ValueError`: it made the worst case small enough to pass the cap.
- A cancellation that comes from inside a transport, when nobody cancelled the request, is an error of that model: the
  chain goes on. It used to end the request.
- `retry-after` is followed also when it is a date.
- `KeyPool(rpm=0)`, and `tpm` or `rpd` at 0, is refused: it meant no limit. Only `None` does.
- `KeyPool.acquire` no longer sleeps for ever on an injected clock, over a rounding remainder.
- A `clock` given to `load_router` or `build_router` reaches the budgets, the breaker and the rate limits, not only the
  Router.
- A role whose models have no key yet has its cap and its window checked all the same: a mistake there is refused when
  the router is built, not on the day the key is set.
- An error text with half a surrogate pair no longer loses its row in the ledger.
- The source distribution includes `tests/helpers.py` and `examples/`, so its test suite runs.
- README: the output side of the worst case is exact only when the provider counts thinking inside the output room.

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
