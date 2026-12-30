# Agent turns and response events

[Wiki](README.md) · [Providers](providers.md) · [Context](context.md) · [Tools](tools.md) · [Sessions](sessions.md)

## Contract

An ordinary request starts a run. Steering and recovery can add input to work already underway. One completed agent generation is a turn. A turn may request multiple tools. A permission exchange, a retry of the same transport request and a job poll are different measurements. Prefer a deterministic remedy during the same invocation when safe. Never trade away authorization or repeat an uncertain effect to save a model turn.

1. Resolve the session target, active instructions and ordered tools. Prepare, filter, size and admit the request against the effective capacity. Save the dispatch identity for recovery.
2. Collect normalized events in order. Present incremental text while collecting. Keep reasoning, answer, arguments, call IDs and final metadata distinct. No partial call can authorize execution.
3. On explicit completion, record the response and receipt. If no calls remain, finalize the run. Otherwise validate the batch and authorize calls against the live session. Persist each settled result before the next safe checkpoint. Return results in context for a new generation.
4. On cancellation close the stream, discard incomplete model output and preserve settled work. On a turn-limit stop keep an incomplete boundary and the prior run’s counts. Continuation renews the allowance.

## Acceptance

| Scenario | Required observation | Enforcement | Checks |
| --- | --- | --- | --- |
| `generation.stream` | Supply visible deltas without a terminal result. Report an incomplete response and dispatch no tool. A valid terminal result determines final output. | [response](../../src/loop/response.py), [models](../../src/loop/models.py), [runner](../../src/loop/agent/runner.py) | [unit · response](../../tests/unit/test_response.py "test_collector_requires_explicit_completion_and_reports_partial_output"), [unit · runner](../../tests/unit/agent/test_runner.py) |
| `generation.budget` | At the allowance, approve another interval and retain the total turn count. On refusal, save the run summary. Reopening permits a fresh allowance without losing prior results. | [runner](../../src/loop/agent/runner.py), [agent models](../../src/loop/agent/models.py), [models](../../src/loop/models.py), [session](../../src/loop/session/session.py) | [unit · runner](../../tests/unit/agent/test_runner.py "test_runner_continues_after_max_turns_when_user_affirms"), [unit · agent models](../../tests/unit/agent/test_models.py), [unit · loop](../../tests/unit/test_loop.py), [unit · session](../../tests/unit/session/test_session.py) |
| `generation.retry` | Discard partial output on a recoverable failure. Allow one automatic retry under YOLO and leave a repeated failure pending for explicit recovery. | [runner](../../src/loop/agent/runner.py), [session](../../src/loop/session/session.py), [backend errors](../../src/loop/backend/errors.py) | [unit · runner](../../tests/unit/agent/test_runner.py "test_yolo_retries_a_recoverable_model_request_at_most_once"), [unit · loop](../../tests/unit/test_loop.py) |
| `generation.parity` | Deliver equivalent events via synchronous and asynchronous paths. Preserve text, calls, failure and cancellation outcomes. | [interaction response](../../src/loop/interaction/response.py), [loop](../../src/loop/loop.py), [response](../../src/loop/response.py), [session manager](../../src/loop/session/session_manager.py) | [unit · session manager](../../tests/unit/session/test_session_manager.py "test_manager_response_async_propagates_cancellation_and_finalizes_output"), [unit · interaction response](../../tests/unit/interaction/test_response.py), [unit · loop](../../tests/unit/test_loop.py), [unit · response](../../tests/unit/test_response.py) |
| `generation.identity` | Reject an empty agent identity. Render the configured identity in the bundled instructions and observe tool changes only in the owning registry. | [agent](../../src/loop/agent/agent.py), [instructions.md](../../src/loop/agent/instructions.md), [constants](../../src/loop/constants.py) | [unit · agent](../../tests/unit/agent/test_agent.py "test_agent_renders_only_explicit_identity_placeholders") |

## Implementation and limits

The default runner coordinates a single agent. The collector has no UI dependency. Replacing the backend updates consumers including the default title generator so excerpts do not go to a stale endpoint. Preserve an explicitly injected generator. Extension code must settle its own borrowed work.

## Agent runs

The default limit is 25 model turns. Set `max_agent_turns=0` to remove it. Negative limits are invalid. Library callers can set a different limit with `Loop.create_default(..., max_agent_turns=10)` and inspect the agent through `loop.agent`.

Save each completed reply with its request measurements and [skill deferrals](instructions.md#activation-and-dependent-calls) before dispatch. Check steering after this save, between calls and after the batch. Handle eligible calls sequentially in both execution modes. Finish without a limit prompt when no tool execution remains. Otherwise check the allowance after the tool round, before another generation. At the limit ask once with default refusal. Approval resets the interval counter and preserves the run total. Refusal records `max_turns` and closes the run while leaving its work [recoverable](sessions.md#replay-rules).

For an ordinary tool dispatch, save the call’s presentation event before displaying it. At execution start, check for interruption and record the start before calling the tool. Commit the result, updated instruction state and execution completion together. A crash before that commit can leave an [uncertain outcome](sessions.md#replay-rules).

The runner records `paused`, `stopped` and `recovery_required` outcomes as timing segments of an open run. Other outcomes produce a run summary. Recovery reuses an open run or starts another if necessary. A new runner invocation counts turns from zero. Its `turns` field counts this invocation, while `metrics.turn_count` includes the active run’s earlier saved model receipts. Finalizing an already saved reply takes zero new turns.

The default `Agent` contains its identity, built-in instructions and a live registry view. A [model window](context.md#context-window-settings) pins the offered definitions. The same agent definition can be reused across sessions. `AgentRunner` manages each run. `Loop` handles input, commands, mentions, session names and displayed metrics. Library callers can supply explicit `AgentInstructions`.

### Agent instructions

The [bundled text](../../src/loop/agent/instructions.md) supplies the default policy verbatim after trimming and substituting `{{name}}` and `{{description}}` in the body. Trim and HTML-escape the substituted values, using empty text for an absent description. Leave other braces and the provenance fields unchanged. Require nonblank name, body, version and source.

Render `<agent_identity name="Loop">` and its closing tag on separate lines, with an intervening description line only when present. Follow with a blank line and `<agent_instructions version="3" source="loop.agent/instructions.md">`, body and closing tag on separate lines. Escape attribute values. With these defaults the two sections cost 46 and 6,933 UTF-8 bytes plus the two-byte separator, or 6,981 before [project and runtime guidance](instructions.md#instruction-budget). Never clip either section.

## Input, presentation, and response collection

`InteractionInput` defines synchronous prompts and confirmation. `InteractionOutput` defines presentation without reading input. `Interaction` combines both interfaces for existing adapters. The separate `AsyncInteractionInput` capability defines asynchronous prompts and confirmation. `ConsoleInteraction` implements all of them. Its `prompt_async()` and `confirm_async()` methods use native asynchronous terminal input with the same choices, completion, masking, defaults, and exit handling as synchronous prompts. Task cancellation propagates. Terminal interruption or end-of-file returns `False`. Interrupted asynchronous confirmation declines the operation. Only one task should read a terminal's input at a time.

`ResponseCollector` validates normalized backend events without a UI or session store. Call `add()` for each event and `finish()` only after exhausting the source.

```python
from loop import ResponseCollector

collector = ResponseCollector()
for event in backend.get_response(input="Explain the result."):
    collector.add(event)
response = collector.finish()
```

The explicit `ResponseCompleted` event supplies authoritative final text and metadata. Missing completion, duplicate completion, and any event after completion raise `BackendResponseError`. Unknown extension events before completion are ignored. Partial text is never returned as a completed response.

### Normalized events

The order below lists event kinds, independent of their arrival order. Fields ending in `?` have defaults. Any of the first six kinds marks observed output when reporting a missing terminal. Capture the terminal fields when accepting the event. Wait for exhaustion before publishing the response.

| Event | Fields | Meaning |
| --- | --- | --- |
| `ReasoningDelta` | `text` | Incremental reasoning text. |
| `AnswerDelta` | `text` | Incremental answer text. |
| `ReasoningCompleted` | `text` | Complete reasoning channel. |
| `AnswerCompleted` | `text` | Complete answer channel. |
| `ToolCallArgumentsDelta` | `item_id text` | Argument fragment for a provider item. Never dispatch a fragment. |
| `ToolCallCompleted` | `call` | Append one complete call in event order. These events supply the returned call list independently of terminal items. |
| `ResponseCompleted` | `items? usage? model? answer? reasoning? refused? structured_output? submitted_reasoning?` | Sole terminal. Default to empty items, usage and text, no reported model, structured value or submitted reasoning, and no refusal. |

Preserve the distinction between an item identifier for argument streaming and the call ID used for results. The collector returns final answer, reasoning, ordered calls, items, usage, model, structured value and submitted reasoning. The adapter handles refusals and [structured corrections](providers.md#structured-output-and-correction) before successful structured completion. The collected response has no separate refusal flag.

An adapter must keep completed call events consistent with the calls in terminal `items`. The collector does not reconcile them. The runner takes its execution list from the events and the session takes its history from the items. For example, if a completed event names tool A and the terminal item names tool B under the same call ID, A can reach authorization while B is recorded in history. Built-in adapters must reject incompatible call fragments before normalizing them. Third-party adapters need a consistency check before yielding events. Keep IDs unambiguous across outstanding calls because [replay and recovery](context.md#checkpoint-coverage-and-replay) pair repeated IDs in opposite directions.

A terminal answer alone supplies returned text without creating a corresponding history item or presentation event.

### Presenting a response

`ResponsePresenter` renders accepted events through an `InteractionOutput`, suppressing repeated completed text for channels that already streamed. Create one presenter per response, use the output's `response_context()` to finalize rendering on success or failure, and validate each event with the collector before presenting it.

`SessionManager.response()` coordinates collection and presentation for a synchronous iterable. `response_async()` does the same for an asynchronous iterable. Both accept an output-only `interaction` override, finalize presentation on failure or cancellation, and leave session history and persistence unchanged. The event producer owns stream cleanup. Use `aclosing()` when consuming an asynchronous generator. The following example assumes an asynchronous caller.

```python
from contextlib import aclosing

from loop import ConsoleInteraction, SessionManager


async def present_async(backend):
    """Collect and display a streamed reply without committing it to history."""
    sessions = SessionManager(interaction=ConsoleInteraction())
    stream = backend.get_response_async(input="Explain the result.", stream=True)
    async with aclosing(stream) as events:
        return await sessions.response_async(events)
```
