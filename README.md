# llm-router

[![tests](https://github.com/zerdastudio/llm-router/actions/workflows/tests.yml/badge.svg)](https://github.com/zerdastudio/llm-router/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Route LLM calls across providers from inside your own Python process: **a fallback chain per role, a spending
cap per role (in this process, enforced by reserving each call's worst case before it is sent), rate limits per
API key, a circuit breaker per model, and a ledger of every attempt with its cost**, the failed and discarded ones
included. A role can also give a premium and a standard chain, and one switch moves every such role between them.

Pure Python, asyncio, no required dependencies. OpenAI, Anthropic, and OpenAI-compatible APIs (OpenRouter,
Gemini, DeepSeek, local servers) through optional SDKs.

**Where it comes from.** This is the routing layer of a multi-agent architecture I built and have run in
production for months, against live providers: [Circle Kingdom](https://github.com/zerdastudio/circle-kingdom), a
reasoning engine, and the production system that runs the same layer. The premium/standard switch of 2.1 comes from
there. It is rewritten here as a standalone library with its own test suite. Earlier versions lived inside that system
and were never released as a package; this standalone rewrite starts at 2.0.

## When to use it

When the routing should live in your code, small enough to read in an afternoon: a service or an agent that
calls a few providers, needs a fallback when one fails, and must not overspend. If you need a hundred providers,
streaming and tool calls, or one budget shared by many processes, a full gateway or a large multi-provider
SDK is the better choice: this library stays small on purpose, so every decision it makes shows in the ledger.

## In your code

```python
import asyncio
from llm_router import BudgetExhausted, ChainExhausted, JsonlLedger, load_router

router = load_router("examples/router.example.toml", on_attempt=JsonlLedger("attempts.jsonl"))

async def summarize(text: str) -> str | None:
    try:
        result = await router.complete("summarize", [{"role": "user", "content": f"Summarize: {text}"}])
    except BudgetExhausted as e:       # the next call would not fit under the role's cap; it was not sent
        print(e)                       # what was spent, what the next call needed, when a running window resets
        return None
    except ChainExhausted as e:        # every model failed; e.attempts says how
        print([(a.key, a.outcome) for a in e.attempts])
        return None
    if result.truncated:               # the best answer was cut short: decide whether that is good enough
        print("truncated answer from", result.key)
    print(f"{result.key}: ${result.request_cost:.6f} this request, ${result.role_spent:.6f} spent by the role")
    return result.text

asyncio.run(summarize("..."))
```

`Result` also carries `usage` and every `attempts` row; `router.warnings` lists what the configuration dropped.

## What it looks like

`python examples/demo.py` runs a scripted day with three made-up providers. No keys, no network:

```text
request 1
   fast    timeout               ?  no answer in 0.1s
   smart   truncated     $0.007350
   backup  ok            $0.000975
   -> backup: 'Export fails on large files; urgent for the customer.'
   request $0.008325, role spent $0.008325

request 2
   fast    http_error            ?  TransportError: HTTP 429: rate limited
   smart   ok            $0.007350
   -> smart: 'Export fails on files over 2 GB; the customer needs it by Friday.'
   request $0.007350, role spent $0.015675

   breaker: {'fast': {'failures': 2, 'open': True}}

request 3
   smart   ok            $0.007350
   -> smart: 'Refund requested for a double charge on the March invoice.'
   request $0.007350, role spent $0.023025

request 4
   smart   refused       $0.003780
   backup  ok            $0.000975
   -> backup: 'The customer wants the account closed after a data export.'
   request $0.004755, role spent $0.027780

request 5
   -> refused before any call: role 'summarize' spent $0.0278 of $0.0320; the next call may cost up to $0.0082; the window resets in 3600s

ledger summary
provider/model                     tries   ok    known $ unknown avg ok ms  failures
alpha/alpha-mini                       2    0   0.000000       2         -  http_error 1, timeout 1
beta/beta-large                        4    2   0.025830       0         0  refused 1, truncated 1
gamma/gamma-flash                      2    2   0.001950       0         0  -
```

The cheap model times out, then hits a rate limit, and after two failures its breaker opens: request 3 does not
even try it. The strong model cuts one answer short (kept, in case nothing better comes) and refuses another;
the backup model catches both. Every call first reserves its worst case against the role's cap; every paid
response counts, the discarded ones too; and when the next call's worst case no longer fits, it is refused before
anything is sent. A `?` cost means the call failed in transit: the provider may still have billed it, and the
ledger says so instead of writing zero.

## Quick start

```bash
pip install zerda-llm-router                       # the library, no dependencies
pip install "zerda-llm-router[openai,anthropic]"    # with the provider SDKs
```

The import name is `llm_router`. Not `pip install llm-router`: that is another project, with the same
import name. To run the tests and the demo, work from a clone:

```bash
git clone https://github.com/zerdastudio/llm-router
cd llm-router
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                    # 799 tests (791 from Python 3.13 on), offline, in seconds (the live ones are skipped without keys)
python examples/demo.py   # the run above
```

For real calls, install the SDKs you need and put your keys in environment variables, then run the code above:

```bash
pip install -e ".[openai,anthropic]"
export OPENAI_API_KEY=...   ANTHROPIC_API_KEY=...
```

Then `python -m llm_router.ledger attempts.jsonl` prints the per-model table: `known $` is what the priced
attempts cost, `unknown` counts the attempts that failed in transit, whose cost nobody knows. A line that cannot be
read, such as one cut short when the process died while writing it, is left out, with a warning that names it.

## How a request goes

1. **The chain.** The role's models (for a role with grades, those of the active grade or of the grade the call asks
   for, read once when the request starts), then the shared fallback models, without repeats. Models whose breaker is
   open are skipped; if all of them are open when the request starts, all are tried, the one on trial too. After its
   cooldown, a model with an open breaker gets one trial request, and only one, while the others keep skipping it. If
   the trial fails, the breaker opens again for a whole cooldown; no other failure moves the end of a cooldown. The
   breaker is read when a model's turn comes, and again when its key is there, just before the call: a model that
   opens in the meantime is skipped, and one whose cooldown ends in the meantime is tried. A request that holds the
   model's trial reads it again too if the breaker opened again after the trial was given: that trial is handed back,
   and is no leave to call. At most `max_chain` models are called, a model called while its breaker is open included;
   one skipped on the way, or left without a free key (step 3), takes no place. When the request would otherwise end
   without having called any, for lack of a key or because of the cap, the models skipped after the wait for their own
   key are tried after all, each if the cap allows it; and then, if the cap refused nobody, the ones that were open at
   their turn, in chain order, each if a key is there for it (step 3). A call sent this way after the cooldown has
   ended is the trial. A retry with more room (step 5) goes ahead even if the breaker opened meanwhile: its first try is
   already paid.
2. **A reservation.** Before each call, its worst-case cost is held against the role's cap: the input (estimated
   generously from the characters) plus the whole output room, at the model's highest prices. The call is sent only if
   spending + what other calls in flight hold + this worst case fits under the cap, with a tolerance of a billionth of
   the cap, so that calls that fill it exactly fit. The cap ends the walk: the models after the one it refuses are not
   tried, not even one declared `free`, which is never refused itself. (Among skipped models tried after all, the ones
   that do not fit are passed over.) The request then ends with `BudgetExhausted`, with the attempts made so far, or
   with the truncated text kept so far, if there is one.
3. **A key.** For each model, a key of its provider that is not cooling down, for every model or for this one
   (step 4), and has room in its requests-per-minute, tokens-per-minute and requests-per-day buckets. Keys are used in
   turn. If none is free, the router waits for the next refill when it is close (`max_wait`), and otherwise skips the
   model; it never waits for a key that is cooling down. A request already waiting for a key that is then put on a
   cooldown looks again at once (not in a pool with a `sleep` of your own: see Limits): it takes another key, goes on
   waiting (also for a key that is cooling down, if it will have rested by the time it has room), or skips the model.
   A retry with more room (step 5) may use a key that cools down for its model only.
4. **The call**, with a timeout. An error or a timeout moves on to the next model, and frees the reservation. A 429,
   or any 5xx except 501, also puts that key on a cooldown for every model (the provider's `retry-after`, when it
   sends one, in seconds or as a date; one that is not a finite number of seconds, zero or more, counts as not sent;
   otherwise 30 seconds after a 429, 10 after a 5xx). One case differs: a 5xx of a model whose breaker was open when
   its call left, its trial included, on a key that another model in service uses too, puts the key on that cooldown
   for the model that failed only. That model is down, and the key still serves the others at once; the model that
   failed does not get the key until the cooldown ends, and is called meanwhile with another key of its provider, if
   one is free, or skipped for lack of a key. A model in service is one, of any role, whose breaker is closed, or open
   past its cooldown and waiting for its trial, which no request holds yet. A 429 always rests the key for every
   model. A request cancelled during a call is written to the ledger before the cancellation goes on; a cancellation inside the
   transport, when nobody cancelled the request, is an error of that model like any other. The transport runs in the
   task of the request (up to Python 3.12, in a task of its own that the request waits for): cancelling that task, from
   the transport too, cancels the request, even if the transport then answers or raises an error of its own (not if it
   takes the cancellation back with `uncancel()`). In that task a transport cannot reset a `ContextVar` with a token
   that it got from the caller. An answer that comes all the same is charged.
5. **The answer.** It replaces the reservation with its real cost. An answer that is not a `Response` counts as a
   failure of that model; one without usage (`Response(text)`, or `usage=None`), or with a usage block that has no
   token count in it, is priced at zero (or at the cost its transport reported, if that is a valid one), with a
   warning at each call (none for a `Response(text, reported_cost=...)`, if that cost is valid; `usage=None` beside it
   has the warning). A transport whose calls really use no tokens says so with `Usage()`. A count or a reported cost
   that is there and cannot be read (`"1,000"`, a negative number) is not used. The built-in transports say so once
   for each model and number; a count that cannot be read in the `Usage` of a transport of your own is read as zero,
   with a warning of the router at each call. Then:
   - a refusal moves on (a refusal is about the request, so it does not count against the model: like any
     answer, it ends a run of failures). A reply stopped by the provider's content filter is a refusal too, and the
     text it had written is dropped;
   - an answer the provider ended with an error moves on, and counts as a failure of the model;
   - no visible text moves on, and counts as a failure of the model; if the model spent all its output room thinking,
     it first gets one retry with more room, up to `output_ceiling`. The two count as one failure at most, and as one
     also when the retry cannot be made (no free key, no room under the cap) or the request is cancelled before it ends;
   - a text cut short moves on while another model remains, and is kept: if nothing better comes (the last
     model's text cut short too is not better), it is returned with `truncated=True`;
   - anything else is the answer.
6. If the chain runs out with nothing usable, a `ChainExhausted` error lists every attempt.

## Configuration

See [`examples/router.example.toml`](https://github.com/zerdastudio/llm-router/blob/main/examples/router.example.toml). In short:

```toml
[providers.openrouter]
transport = "openai"                       # or "anthropic"
base_url = "https://openrouter.ai/api/v1"
api_key_env = ["OPENROUTER_API_KEY"]       # names of env variables, never the keys
use_reported_cost = true
rpm = 60

[models.cheap]
provider = "openrouter"
model = "some/model-id"
input_per_m = 0.10                         # USD per million tokens
output_per_m = 0.30

[roles.summarize]
chain = ["cheap", "strong"]
budget_usd = 1.0
window_hours = 24
```

An empty or missing key variable is skipped; a provider left with no keys drops out with its models, and a role
left with no models is not registered. All of it is reported in `router.warnings`, so a half-configured router
says what it is missing instead of failing on the first call. The limits belong to the key, not to the variable:
the same key in two variables, or in two providers (one OpenAI key with two `max_tokens_param`, say), shares one
set of buckets, with the strictest of the limits written for it, and `router.warnings` says so.

What would break a request later is refused when the router is built: a model without `input_per_m` and `output_per_m`
(the reservation needs them; a model that really costs nothing says `free = true`, and gets a warning that the cap does
not limit it: any price written for it is ignored), a role without a valid cap and window, a timeout that is not
positive, an output room or ceiling that is not a whole number of tokens, a rate limit below 1. Also for a provider
whose key is not set yet. So is a value that would be read as something else: `free` and `use_reported_cost` are `true`
or `false`, `max_chain` and `breaker_threshold` whole numbers of at least 1, `breaker_cooldown` a number of seconds of
at least 0. These last three and `window_hours` may also be written as strings (`"24"`), as an environment variable
gives them. `window_hours = 0` (or `false`) is one window that never reopens. Prices of 0 and 0 without `free` are
accepted, and `router.warnings` says what the cap can do for that model: with no other price, its calls are priced at
$0, and they are refused only once the role's spending has passed the cap. A setting or table the loader does not know
is ignored, and `router.warnings` names it.

`free` is what you wrote; a cost the provider reports (`use_reported_cost`) is what happened, and it wins. At the first
one above zero the cost is charged, a warning is logged, and from then on that model is not free for this `Router`, in
every role that uses it: the cap limits it, and prices written for it count. Three limits: calls already sent when the
first cost arrives all go through; a restart starts from `free` again; and with no prices written for it, each of its
calls still reserves $0, so requests sent together can pass the cap: write its real prices too if the cap must hold.

`base_url` works for both transports: a gateway or proxy that speaks the provider's API. For `anthropic`, write it
without the final `/v1`, which the SDK adds (`router.warnings` says so).

## Premium and standard

A role can give two chains instead of one, and the router serves the active grade:

```toml
[router]
grade = "standard"                         # the grade at start; "standard" when not set

[roles.review]
premium  = ["strong", "cheap"]
standard = ["cheap", "other-cheap"]
budget_usd = 10.0
```

```python
router.set_grade("premium")                                   # every role with grades, from the next request
result = await router.complete("review", messages, grade="standard")   # this call only; the switch stays
print(result.grade)                                           # the grade whose chain served it
```

- The grade is a choice, never a guess about how hard a request is.
- A request reads its chain once, when it starts: a switch does not touch requests already in flight. A job made
  of several calls that must stay on one grade passes `grade=` to each call.
- A role with `chain` is the same in both grades, and its ledger rows have `grade` = `None`. A role gives either
  `chain` or both `premium` and `standard`, and each grade chain names at least one model: `chain` with them, only
  one of them, a grade chain written empty, or a grade name other than these two is refused when the router is
  built. A key a role does not know (`Premium`, say) is ignored, with a warning in `router.warnings`.
- A grade chain left with no model (its provider has no key) serves the role's other chain. `router.warnings`
  says so, and the ledger rows name the chain that served, not the grade that was asked. If both are left with no
  model, the role serves the shared fallback only, and `router.warnings` says that too.
- The spending cap stays one per role, shared by the two grades.
- Built by hand: `Router(..., grades={"review": {"premium": [...], "standard": [...]}}, grade="standard")`, and
  `router.chain_for(role, grade)` shows what a request would get. `load_router(path, grade="premium")` starts on
  that grade instead of the file's.

## Design choices

- **Prices are configuration, not code.** Providers change them; a table in code goes stale without telling
  anyone. When a provider reports the real cost (OpenRouter does), that wins.
- **Usage is split the way providers bill it**: uncached input, cache reads, cache writes, visible output and
  reasoning tokens. Some OpenAI-compatible endpoints report thinking only in the total, or beside the
  completion tokens instead of inside them; what the total has over prompt and completion is counted as reasoning,
  whatever it was. With no total, more reasoning tokens than completion tokens are taken as beside them.
- **The SDKs' own retries are off.** Retrying is the router's job, and every try shows in the ledger.
- **Everything with a clock takes the clock as a parameter**, so rate limits, cooldowns, breakers and budget
  windows are tested to the second without waiting. `load_router(path, clock=...)` gives it to all of them.
- **Transports are plain async callables** `(spec, api_key, messages, max_output_tokens) -> Response`. A new
  provider is one small function; the tests use a scripted fake one.

## Limits

- State lives in memory, per process: spending, reservations, buckets and breakers start fresh at every restart,
  and two processes do not share them. The cap is a guard, not an accounting system: use the ledger for that.
- The cap holds as long as each worst case is not below the real cost. The output side is exact when the
  provider counts thinking inside the output room; an endpoint that reports thinking only in its total (see
  Design choices) can bill past the room; the ledger row shows the thinking it billed (`usage.reasoning`), and
  `over_reserved` says by how much the call went past its reservation, if it did. The input side
  is estimated at three characters a token, so a provider that bills far more input than that can take the
  spending a little past the cap. A provider-reported cost above the table price (stale prices in the config)
  goes past the reservation too: the router logs a warning, and the ledger row says by how much
  (`over_reserved`). A small cap with a large output room refuses everything: the error says how
  much the next call would need.
- Calls that fail in transit are not charged (their cost is unknown, and the ledger says so). So the cap does not stop
  a provider that keeps failing; the breaker slows it down, and once every model is open, or the others have no free
  key, they are tried anyway, because a request with no model to try can only fail. Such a call takes a place of
  `max_chain` like any other, and spends the rate limits of the key it is sent on, which the models in service on that
  key need too. A 5xx of it, on a key that a model in service uses too, rests the key for the model that failed only
  (step 4), so its next calls go to its other keys, if it has any; a failure that rests no key (a timeout, a 400) does
  not stop them.
- Cache writes are priced with `cache_write_per_m` when they are reported as Anthropic does, or, by an
  OpenAI-compatible endpoint, as `cache_write_tokens` in `prompt_tokens_details`. Under another name, or for a model
  without `cache_write_per_m` (then with a warning, once), they are priced as plain input, unless the endpoint reports
  the cost itself (`use_reported_cost`). There is one price for them: a provider that charges more to keep them longer
  is priced at that one.
- A count that cannot be read is priced as if it were missing, so a cost priced from the table can be wrong: mostly too
  low, and the cap does not see the difference; too high when `total_tokens` can be read (what it has over the other
  counts is priced as reasoning) or when the count is one of cached tokens. There is one warning for each model and
  count; a reply with no count that can be read also gets, at each call, the warning of a reply without usage.
- The timeout cancels the call and waits for the transport to end. A transport that catches that cancellation and gives
  an answer all the same has answered, late: the answer is paid, so it is used like any other.
- Any success of a model closes its breaker, also one that comes late, from a call sent before the breaker opened.
- The rate limiter and the reservation measure a message written as blocks by its length as Python prints it, so they
  count more than its text: such a call can wait, or be refused by the cap, a little early.
- A window lasts exactly its length. When it ends with calls in flight, the next one starts at that moment, and what
  those calls cost is counted in the window in which they end: one that ends just before the end of a window takes room
  from it only for what is left of it. If they all end without a cost, that window ends with them.
- The router copies an answer and its `Usage` as soon as the transport returns them. A transport of your own that fills
  one `Usage` object for every call, and awaits something between filling it and returning it, still mixes the counts of
  calls made at the same time: make a new one for each call.
- From Python 3.13 on, a timeout of aiohttp up to 3.10.7, or of async_timeout up to 4.0.2, that expires inside a
  transport of your own ends the whole request with `CancelledError`, and no other model is tried: those releases cancel
  the task and do not take it back. Update them.
- A `KeyPool` with a `sleep` of your own, or with credentials that are not the library's, sees a key put on a cooldown
  only when its sleep ends.
- Token counts for the rate limiter are estimated (about four characters a token) before the call.
- Text only: no streaming, no tool calls, no structured-output validation.
- The test suite runs offline: in CI the transports run against stand-in SDK clients. The live check is
  `tests/test_live.py`, skipped without keys: on 14 November 2026 it passed against the OpenAI (`gpt-4o-mini`)
  and Anthropic (`claude-sonnet-4-6`) APIs, a real call through the router and a wrong key for each.

## Part of a larger system

This library is one piece of a multi-agent system I built, rewritten to stand on its own. The other pieces
published so far:

- [circle-kingdom](https://github.com/zerdastudio/circle-kingdom): the reasoning engine itself. It runs its own
  original of this layer and does not import this package.
- [vector-memory](https://github.com/zerdastudio/vector-memory): long-term memory for an agent in one SQLite file.

More about the system on my [GitHub profile](https://github.com/zerdastudio).

## License

MIT
