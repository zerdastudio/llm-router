# Changelog

## 2.1.6 (2027-01-01)

Fixes from a review of 2.1.5.

- **A request that was waiting for a key did not notice that the key had been put on a cooldown** (after a 429, say):
  it waited to the end, up to `max_wait` (10 seconds unless you set it), and only then went on to the next model, while
  a new request went on at once. It now looks again as soon as the key is put to rest, and stays only if the key will
  have rested by the time it has room. (A `KeyPool` with a `sleep` of your own still sees the cooldown only when that
  sleep ends.) Who was affected: roles whose provider has `rpm`, `tpm` or `rpd`. The sign: requests up to `max_wait`
  slower than the others right after a 429 or a 5xx, with a `no_capacity` row for that provider. The row alone is no
  sign: a request that starts during the cooldown writes the same one, at once.
- **The window of a role's cap could start at two different times**, when it ended with a call in flight: at that
  moment if something read `spent` (or asked the budget anything) then, otherwise only when somebody did, so a role
  could be refused for up to one more window. The next window now starts when the one before ends, whoever looks. So
  the cost of a call that ends late stays in the cap until the end of that window, no longer for a whole one from its
  arrival. Who was affected: roles with a window and calls in flight when it ends. The sign, if you log
  `BudgetExhausted` (a refusal writes no row in the ledger): a `resets_in` close to the whole window, after a call that
  ended late.
- **An answer made by a transport of your own without `usage` (`Response(text)`) was priced at zero and nothing said
  so**; only `usage=None` had the warning. Both have it now, at each call, unless the answer has a valid `reported_cost`
  (then only `usage=None` has it, as before). If your calls really use no tokens, return `Response(text, Usage())`. The
  transports of the library always say whether there was a usage. The sign: `ok` rows with every count at 0 and cost 0;
  look in your transport for a `Response` made without `usage`.
- **On Python 3.11 and 3.12, a transport of your own that uses one `Usage` (or `Response`) object for every call mixed
  the counts of calls made at the same time**, and so their costs and the cap. The router now copies them as soon as the
  transport returns. The sign: rows of different answers, at the same time, with the same counts.
- **On Python 3.11 and 3.12, when a transport cancelled its own task, caught that cancellation and then answered or
  raised an error, the request went on**, and could pay a second model. It now ends with `CancelledError`, as from
  Python 3.13 on, and an answer is charged. This holds for a library used by the transport too, if it cancels the task
  and does not take that back with `uncancel()`: if yours does, requests that used to get an answer now end cancelled.
  The timeouts of aiohttp and async_timeout are known, and go on being an error of that model, also in the releases
  that do not take it back (aiohttp up to 3.10.7, async_timeout up to 4.0.2). The ledger does not tell the rows of
  such a cancellation from others: look in your transport for a `CancelledError` that is caught.
- On the same two Pythons, an answer given in the same step as such a cancellation was lost, with its cost: the row
  says `cancelled`, or `error` if the cancellation was taken back, and its cost is unknown. It is now charged, and
  used if the cancellation was taken back.
- Packaging: the license is written in the form that setuptools asks for (`license = "MIT"`), because it supports the
  old one only until 18 February 2027. Building from source takes setuptools 77.0.3 or later, which pip gets by itself.

## 2.1.5 (December 2026)

Two fixes, for what 2.1.4 changed in cancellations. Both are for a transport of your own: in our tests the SDKs behind
the transports of the library did not meet either.

- **When a transport uses `asyncio.TaskGroup` and a request inside it failed, on Python 3.11 and 3.12 the whole
  request ended with `CancelledError`**, though nobody had cancelled it: the chain did not go on, and an answer that
  the transport gave all the same was lost (its cost was charged). Now the failure is an error of that model, and
  the answer is used.
- For this, on 3.11 and 3.12 a transport, those of the library too, runs in a task of its own. What it writes in a
  `ContextVar` is still there for the caller, but it cannot reset one with a token that it got from the caller.
- **When a timeout of anyio around a request expired, and the transport made an error or an answer of that
  cancellation, a `CancelledError` got out of the timeout** and ended the task of the caller, on every Python. Now the
  timeout catches it and the program goes on. The answer is still charged.

## 2.1.4 (December 2026)

On Python 3.11 a transport now runs in the task of its request, as it already did on 3.12 and later.

- **A cancelled request could go on, and pay the next model**, when its transport turned the cancellation into an error
  or an answer of its own. It now ends with `CancelledError`, whatever the transport makes of it. An answer
  that came all the same is charged, and its ledger row, `cancelled`, has the cost.
- A request made by a task that had been cancelled before, and had gone on, ended with `CancelledError` at the first
  cancellation inside a transport. That is now an error of that model, and the chain goes on.
- **A message changed while its request waited for a key was sent as changed**, at a cost that nothing had reserved. The
  lists and dicts of the messages are now copied when the request starts. A transport gets that copy.
- **`max_output_tokens=float("inf")` passed any cap** when the output price is 0, and the cap stayed off for the calls
  sent with it. It is now a `ValueError`, and so is a room that is not a whole number; `RoleBudget.reserve` refuses NaN.
- **Reasoning tokens reported beside the completion, with no total, took the place of the visible ones**, so the call
  was priced too low. More reasoning than completion tokens cannot be inside them: both are now counted.
- A cost too big for a float was recorded as infinite and never charged. It is now charged as the largest float.
- The tolerance of a cap close to the largest float made it endless.
- A `reported_cost` written as a `Decimal`, by a transport of your own, was dropped in silence. It is now read.
- **A key pool of your own without `credentials` ended a request with `AttributeError`**, also a request on another
  provider, after a 5xx of a model whose breaker was open.
- **A model that no role uses counted as in service**: a 5xx of a model that is down left the key they share free for
  everybody, with nobody to use it. The key now rests, as it does when no other model is on it.
- A `TransportError` that is also a `TimeoutError` lost its status: its key did not rest. It is now an `http_error`.
- A `TransportError` whose status is not a number (`"503"`) ended the request with `TypeError`. It is now an
  `http_error` of that model, and the chain goes on; its key does not rest.
- The `Usage` of an attempt changed later when a transport used the same object again for its next answer.
- A refusal written as a piece of the content (`{"type": "refusal"}`) was an empty answer, and counted as a failure of
  the model. It is now a refusal.
- An answer DeepSeek interrupted (`insufficient_system_resource`) was returned as a full one. It now moves on.
- **A ledger line with a number that cannot be summed stopped the whole summary** (`NaN`, infinite, too big for a float)
  or spoiled its totals, and one nested too deep stopped it too. It is now left out, with the warning that names it.
- A ledger line whose cost or duration is `true` or `false` was read as 1 or 0. It is now left out in the same way.
- A transport given to the loader that is falsy (one with a length of 0, say) was replaced by the provider's own.
- `max_tokens_param = "model"` or `"messages"`, which made every call fail, is refused when the router is built.
- A date as `base_url`, which TOML can write without quotes, is refused like any other value that is not a string.
- A request that woke up late from a wait for a key, and found it taken, could wait again past `max_wait`. The time that
  really passed now counts. A key that is free when it wakes up is still used.
- A price, a timeout or a `max_wait` too big for a float raised `OverflowError`. It is now the `ValueError` that names
  it.
- The warning about a `base_url` that ends in `/v1`, for `anthropic`, is now given also when the key is not set yet.

## 2.1.3 (December 2026)

- **A model that is down rests a key for itself only, when a model in service uses the key too.** After a 5xx of a
  model whose breaker was open when its call left, its trial included, on a key that another model in service also uses,
  the key rests for that model only, as long as it would have rested for everybody (`retry-after` when it is usable,
  otherwise the usual rest). The other models use the key at once; the model that failed is not called with it until
  then, and takes another key of its provider that does not rest, or is passed over as a model with no free key. A model
  in service is one, of any role, whose breaker is closed, or open past its cooldown and waiting for a trial that no
  request holds. 2.1.2 rested the key for everybody in this case, so a role whose models were all open, or a trial, took
  the key from another role that works; and when the model had been tried after all because the others had no free key,
  it left the key alone, `retry-after` included. A 429 still rests the key for everybody, and so does a 5xx of a model
  whose breaker was closed when its call left, and a 5xx on a key that no model in service uses. A model open at its
  turn and closed again when its call leaves is in service: its 5xx rests the key for everybody, which 2.1.2 left alone
  when it was tried after all. A retry with more room, already paid, may use a key that rests for its model only. The
  rest is kept on the key (`Credential.model_cooldowns`), so pools that share the key share it; the new
  `KeyPool.cooldown_for_model` sets it, and `KeyPool.acquire(tokens)`, called by the router, passes over a key that
  rests for the model it asks for, without waiting for it or taking room on it. A pool without `cooldown_for_model`
  rests the key for everybody. A pool of your own that chooses the key in its own `acquire` need not look at these
  rests: the router gives back a key that rests for the model, and passes the model over. One that overrides
  `cooldown` is not called by it for a rest for one model, so override `cooldown_for_model` too to see those.
- **A trial given before the breaker opened again is no leave to call.** A request that held a model's trial and waited
  for its key called the model even if, during the wait, a late success closed the breaker and a late failure opened it
  again: the call went out inside the new cooldown. Now the breaker is read again when the key is there: the old trial
  is handed back, and the model is skipped, or tried as the trial of this opening if its cooldown is over; when no other
  model could be called, it is tried after all as an open model, not as its trial. `CircuitBreaker.is_current(key,
  probe)` tells whether a trial is still the one of the present opening.
- **An answer whose text came in pieces was lost.** An OpenAI-compatible endpoint that writes `content` as a list of
  `{"type": "text", "text": ...}` had a paid answer recorded as `empty`. The texts are now joined, in order; pieces that
  are not text are left out.
- **A reported cost too big for a float lost the answer** in an `OverflowError`. It now counts as a cost that cannot be
  read: the text is returned and priced from the table. The same goes for a `reported_cost` from a transport of your
  own.
- **A count that cannot be read was taken as 0 in silence** (`"1,000"`, `-5`, `nan`, a number too big), by both
  transports. It is priced as before, and there is now a warning, once for each model and count. A count that is missing
  or `None` gets none.
- **A reported cost that cannot be read was dropped in silence.** With `use_reported_cost` there is now a warning, once
  for each model, and the call is priced from the table. A `cost` of `true` or `false`, read as $1 or $0 before, is one
  of these.

## 2.1.2 (December 2026)

- A model priced 0 and 0 without `free = true` is still accepted, and `router.warnings` now says what the cap can and
  cannot do for it.
- A setting the loader does not know, under `[router]`, a provider or a model, and a top-level table or key it does not
  know, is still ignored, and `router.warnings` now names it, as it does for a role.
- **A list of models written as a string is refused.** `chain`, `premium`, `standard` and `[router] fallback` were read
  letter by letter; now a string, a table, or a list that holds something else than names raises `ValueError`.
- **A value of the wrong kind that was read as something else is refused**, with a `ValueError` that names the table,
  the key and the value. Among them: `window_hours = true` made the cap reopen every hour, `use_reported_cost = "false"`
  turned the reported costs on, `free = 1` or `"true"` left the model not free, `max_chain = 2.9` was read as 2, and a
  `breaker_cooldown` below 0 or `nan` let an open breaker try its model again at once. The same goes for a `base_url` or
  a `max_tokens_param` that is not a string, and a list of variable names that holds something else.
- A value of another kind that says what it means is still read so. `fallback = ""` or `chain = ""` (none),
  `window_hours = ""` (one window that never reopens), `free = 0` and `use_reported_cost = 0` or `1` get a warning that
  says how to write them; a number written as a string (`window_hours = "24"`) is read as that number where it was.
- `[router]` `grade` is checked also when the `grade` argument overrides it.
- **A key written in `api_key_env` in place of its variable's name was shown whole** in a warning, and so in the log. A
  name that does not look like one is now cut to its first four characters.
- `use_reported_cost` and `max_tokens_param` on a provider with `transport = "anthropic"` do nothing, and
  `router.warnings` now says so.
- The ledger table (`python -m llm_router.ledger`) no longer cuts names at 34 characters, so two models with long
  names are no longer printed as one: the name column is as wide as the longest name.
- A row written after a ledger line cut short (the process died, or the disk filled, while writing) starts on a new
  line, so only the torn line is lost. `summarize()`, and the table, leave out a line they cannot read as an attempt,
  with a warning that names it, instead of raising.
- `BudgetExhausted` no longer says that a budget with a window "resets never" when no window is running: it says that
  the next one starts with the next call accepted. It takes the new optional argument `window_s`.
- **A late failure no longer restarts the cooldown.** A call sent before the breaker opened, and failing after, moved
  the end of the cooldown: the model waited up to twice as long for its trial. Now only the failed trial of this
  opening opens the breaker again, for a whole cooldown. A call sent to an open model because no other could be called
  does not move the end either; one that leaves after the cooldown has ended is the trial, if nobody else holds it.
  `CircuitBreaker.failure(key)` without a trial's number restarts the cooldown, as before.
- When a request would end without having called any model because the ones in service have no free key, the models it
  had skipped because their breaker was open are tried after all, as they already were when every model is open. As soon
  as one model in service has been called, they stay skipped. The cap still ends the walk. A 5xx of such a model does
  not rest its key when a model in service uses it too: that model is down, and the key still serves.
- Among the models tried after all, one that does not fit under the cap is passed over, and the next is tried. The
  request used to end at the first.
- A call that fills its reservation exactly is no longer recorded as past it, with a warning, over a float remainder.
  An excess of one token still is, however small the call.
- An empty answer whose retry with more room cannot be made (no free key, no room under the cap), or is cut off when
  the request is cancelled, counts as one failure of the model. It gave the breaker no verdict. A retry that is made
  still counts once.
- **A system message written as text blocks reached Anthropic as Python source.** The list was turned into a string,
  brackets and quotes included. Now the blocks are sent as blocks, each with its `cache_control`, and a system message
  given as a string beside them becomes a text block; so do strings inside a list, and a block on its own is taken as a
  list of one. A system message with `content` `None` is left out, instead of being sent as the word "None".
- **Cache writes of an OpenAI-compatible endpoint were priced as plain input.** `cache_write_tokens` in
  `prompt_tokens_details` is now counted in `Usage.cache_write` and priced with `cache_write_per_m` (the input price
  when the model has none). Cache reads and writes together are never more than the prompt. A model of that format with
  a `cache_write_per_m` above its input price now records, and charges to the cap, a higher cost than before. A model
  that writes to the cache and has no `cache_write_per_m` gets a warning, once: OpenAI's recent models write to it by
  themselves, at more than the input price.
- An answer whose usage details are not a table is no longer lost: the details are left out, and the rest is priced.
- **A `retry-after` of NaN left the key with no rest.** A `retry-after` that is not a finite number of seconds, zero or
  more, now counts as not given, whether it comes from the header or from a transport of your own: the key rests as it
  does without it. An infinite one no longer rests the key for good, and a negative one no longer cancels the rest.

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
