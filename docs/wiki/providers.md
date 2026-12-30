# Model access and wire protocols

[Wiki](README.md) · [Generation](generation.md) · [Privacy](privacy.md) · [Context](context.md)

## Contract

Offer one backend contract with Loop values and errors over OpenAI-compatible Responses and Chat Completions. A model catalog is evidence of availability, not evidence that inference succeeds. Resolve saved selection before fallback. Keep a replacement explicit even when only one candidate remains.

| Decision point | Invariant |
| --- | --- |
| Discovery | Use endpoint and model capability evidence. Scope caches to the backend. Invalidate selection evidence on replacement. Distinguish a discovery warning from a rejected generation. |
| Encoding | Use the selected route’s tool, message, attachment and reasoning forms. Preserve mandatory retention and opaque replay requirements. Reject incompatible representations. |
| Fallback | Before output, use supported alternatives only on applicable failure evidence. Prepare and budget again if the wire changes. Do not retry on another route merely because a generation already in progress failed. |
| Completion | Require explicit normalized completion and validate structured output locally. Preserve the actual target and effective sampling metadata. |
| Recovery | Keep bounded automatic retries separate from a user choosing to retry or replace the model. Distinguish idle transport, generation duration and response size. |

## Acceptance

| Scenario | Required observation | Enforcement | Checks |
| --- | --- | --- | --- |
| `providers.catalog` | List models then check on the same backend within five seconds. Reuse a nonempty list. Do not use an empty list to establish availability. | [model selection](../../src/loop/model_selection/selection.py), [model commands](../../src/loop/model_selection/commands.py), [OpenAI adapter](../../src/loop/backend/openai.py) | [unit · model selection](../../tests/unit/model_selection/test_selection.py "test_selection_reuses_a_recent_non_empty_model_catalog"), [unit · model commands](../../tests/unit/model_selection/test_commands.py), [unit · OpenAI adapter](../../tests/unit/backend/test_openai.py) |
| `providers.startup` | Restore a saved preference locally in deferred startup and resolve metadata once before model work. In an ordinary embedded instance, initialize the default model’s capacity during construction. | [runtime](../../src/loop/application/runtime.py), [loop](../../src/loop/loop.py), [model selection](../../src/loop/model_selection/selection.py) | [unit · model selection](../../tests/unit/model_selection/test_selection.py "test_deferred_startup_restores_provider_metadata_once"), [unit · loop](../../tests/unit/test_loop.py) |
| `providers.preference` | With `LOOP_MODEL=A`, select B and reload unchanged configuration. Keep B in that saved conversation and start a new one on A. | [model selection](../../src/loop/model_selection/selection.py), [configuration](../../src/loop/configuration/manager.py), [reload](../../src/loop/configuration/commands.py), [loop](../../src/loop/loop.py) | [unit · configuration](../../tests/unit/configuration/test_manager.py "test_model_preference_respects_an_environment_model"), [unit · reload](../../tests/unit/configuration/test_commands.py "test_config_reload_reports_no_effective_change"), [unit · loop](../../tests/unit/test_loop.py "test_model_and_reasoning_survive_restart_and_session_resume") |
| `providers.route` | Advertise a Chat schema alone. Start ordinary text on Responses and native structured output on Chat. A missing Responses route can move portable requests to Chat for that model. A missing model cannot. | [OpenAI adapter](../../src/loop/backend/openai.py), [capabilities](../../src/loop/backend/capabilities.py) | [unit · OpenAI adapter](../../tests/unit/backend/test_openai.py "test_schema_prefers_advertised_chat_until_route_is_rejected"), [unit · capabilities](../../tests/unit/backend/test_capabilities.py) |
| `providers.layout` | A matching template advertises both roles. Reject developer, refresh metadata and reject system. Refit after each rejection, ending with leading guidance only. | [OpenAI adapter](../../src/loop/backend/openai.py), [prefix](../../src/loop/agent/prefix.py) | [unit · OpenAI adapter](../../tests/unit/backend/test_openai.py "test_native_template_rejection_refits_with_the_remaining_instruction_role"), [unit · prefix](../../tests/unit/agent/test_prefix.py) |
| `providers.count` | Measure the prepared request through an available compatible operation. Skip temporarily unavailable paths. Reject a rendered prompt that would change under disclosure filtering. | [OpenAI adapter](../../src/loop/backend/openai.py), [capabilities](../../src/loop/backend/capabilities.py) | [unit · OpenAI adapter](../../tests/unit/backend/test_openai.py "test_native_rendering_counts_only_policy_prepared_tokenizable_text") |
| `providers.retention` | Require store suppression and encounter an incompatible route. Preserve the requirement on fallback or fail before disclosure. | [OpenAI adapter](../../src/loop/backend/openai.py), [capabilities](../../src/loop/backend/capabilities.py) | [unit · OpenAI adapter](../../tests/unit/backend/test_openai.py "test_retention_rejection_respects_required_privacy_policy"), [unit · capabilities](../../tests/unit/backend/test_capabilities.py) |
| `providers.sampling` | Reject temperature under strict policy. Under fallback, omit only with evidence. Report effort fallback independently. | [OpenAI adapter](../../src/loop/backend/openai.py) | [unit · OpenAI adapter](../../tests/unit/backend/test_openai.py "test_known_unsupported_effort_warns_and_falls_back_under_either_sampling_policy") |
| `providers.stream` | Lose a stream after visible output. Preserve failure without silently starting another generation on another wire. | [chat](../../src/loop/backend/chat.py), [OpenAI adapter](../../src/loop/backend/openai.py) | [unit · OpenAI adapter](../../tests/unit/backend/test_openai.py "test_stream_failure_records_that_normalized_output_started"), [unit · chat](../../tests/unit/backend/test_chat.py) |
| `providers.assemble` | Interleave Chat calls 1 and 0, then supply usage alone. Return 0 then 1. Reject a changed ID. For Responses, reject disagreement about an argument between a finished item and the envelope. | [chat](../../src/loop/backend/chat.py), [OpenAI adapter](../../src/loop/backend/openai.py) | [unit · chat](../../tests/unit/backend/test_chat.py "test_chat_stream_pairs_interleaved_fragments_and_terminal_usage"), [unit · OpenAI adapter](../../tests/unit/backend/test_openai.py) |
| `providers.project` | Convert a completed media and tool exchange to Chat and count it. Preserve part order, reasoning, call IDs and storage controls. Reject a partial response. | [OpenAI adapter](../../src/loop/backend/openai.py), [backend utils](../../src/loop/backend/utils.py) | [unit · OpenAI adapter](../../tests/unit/backend/test_openai.py "test_measured_chat_replay_preserves_policy_media_and_tool_correlation"), [unit · backend utils](../../tests/unit/backend/test_utils.py) |
| `providers.portable` | With an adapter offering no exact count, keep that count unavailable. In portable summaries exclude opaque state and expose only safe failure details. | [backend interface](../../src/loop/backend/backend.py), [backend errors](../../src/loop/backend/errors.py), [backend utils](../../src/loop/backend/utils.py) | [unit · backend interface](../../tests/unit/backend/test_backend.py "test_compaction_evidence_excludes_opaque_provider_state"), [unit · backend errors](../../tests/unit/backend/test_errors.py), [unit · backend utils](../../tests/unit/backend/test_utils.py) |
| `providers.repetition` | Repeat a suffix on one output channel. Stop at the configured threshold. Keep channels separate and avoid counting the same streamed and final text twice. | [generation](../../src/loop/utils/generation.py), [OpenAI adapter](../../src/loop/backend/openai.py) | [unit · generation](../../tests/unit/utils/test_generation.py "test_watchdog_counts_terminal_text_without_double_counting_streamed_deltas"), [unit · OpenAI adapter](../../tests/unit/backend/test_openai.py) |
| `providers.validation` | Preserve the original model schema when preparing a strict request. Accept a lone text value only for a model with one string property. Reject the same unquoted text for schema-only validation. | [models](../../src/loop/models.py), [OpenAI adapter](../../src/loop/backend/openai.py) | [unit · models](../../tests/unit/test_models.py "test_structured_output_format_retains_and_uses_a_pydantic_model"), [unit · OpenAI adapter](../../tests/unit/backend/test_openai.py) |
| `providers.correction` | Return malformed structured output, then valid JSON. Expose only the successful completion with combined usage. Refusal must not start a corrective generation. | [OpenAI adapter](../../src/loop/backend/openai.py), [models](../../src/loop/models.py), [constants](../../src/loop/constants.py) | [unit · OpenAI adapter](../../tests/unit/backend/test_openai.py "test_structured_response_retries_with_diagnostics_and_aggregates_usage") |

## Implementation and limits

Wire adapters can change internally. Keep provider quirks behind capabilities. A synchronous or asynchronous caller receives the same normalized event contract. Local protocol tests cannot qualify the retention behavior, counts or throughput of an actual deployment.

## Target identity

Keep the selected deployment distinct from the version string reported in a response. On resume use a saved model and reasoning preference when present, then the saved window target (following the current default if applicable), then legacy assignment or application preference. For example, if the requested alias `team` serves version `team-2`, preserve `team-2` as the observed model and `team` as the requested target. Do not silently route a future title or generation request to a stale endpoint.

## Model and effort commands

The model catalog, check, model selection and reasoning commands require an idle session. Use `/models` to list model IDs, reported context windows and reasoning options. `/check` checks the effective model against the catalog and offers a replacement if needed. Model selection can reuse a nonempty catalog for up to five seconds on the same backend. Direct calls to `OpenAIBackend.get_models()` and `get_models_async()` each request the catalog, with a two-second request timeout. A successful check alone cannot establish that generation works.

Use `/model` to see the active model and its current reasoning setting. Use `/reasoning` to show just the reasoning setting. Type a space after `/reasoning` to complete Provider default or an effort level advertised by the active model. `/reasoning high` selects `high` when the deployment advertises it. `/reasoning default` lets the provider choose. `/effort` and `/thinking` are aliases. To choose both together, use `/model <model> <effort>`. Completion and validation use the named model's effort choices.

The CLI initializes the preference for new sessions from the effective `app.model` and `app.reasoning_effort`. Without a model preference use `backend.default_model`. A successful selection applies to the next request. Save the model and effort together for the conversation first, in memory until its first save. Then try to remember both in the workspace and update the preference for new sessions. A write failure leaves the choice active for this conversation and produces a warning.

A different nonempty `LOOP_MODEL` skips the workspace write without a warning. For example, start with `LOOP_MODEL=A` and select `/model B`. The selection leaves the configuration layers unchanged. With no changes or unapplied settings, `/config reload` leaves `/model` showing B and `/config get app.model` showing A. `/new` starts on A. Resuming the saved conversation restores B.

An effort override alone permits the workspace write. Start with only `LOOP_REASONING_EFFORT=low` and a model offering both levels. After `/reasoning high` succeeds and saves, `/new` in this [workspace runtime](workspace.md#location-controls) uses `high` even though configuration still resolves to `low`. Restart with that environment and a fresh conversation uses `low`. Resume the saved choice to recover `high` for that conversation. Restart without the override to use the workspace’s `high` for new conversations too.

When switching models without specifying an effort, Loop carries it over if the new model advertises the same level. Otherwise Loop reports the change and uses Provider default. If a provider rejects the saved model, Loop offers a replacement from the available models.

## OpenAI-compatible endpoints

By default the CLI runs startup diagnostics before the first prompt, including sandbox status and a bounded authenticated catalog probe on eligible routes. Set `app.startup_diagnostics = false` or export `LOOP_STARTUP_DIAGNOSTICS=false` to skip these advisory diagnostics. Native backend selection and qualification still run independently. This setting does not block later provider calls. `/app doctor` remains available. The probe uses supported HTTP(S) routes from verified owner-private user settings or the inherited environment. Review and export any backend routing supplied by a workspace or its dotenv file before probing it, including custom headers and provider organization or project settings.

At CLI startup, model selection restores saved preferences locally and defers metadata lookup until model work or a command needs it. The startup diagnostic above is separate. By default an embedded `Loop.create_default` resolves the selected model’s capacity synchronously during construction, calling `get_context_window` even when the selection comes from `backend.default_model`. A backend can contact the endpoint at this point. Model requests use the effective settings from all supported layers.

Set `backend.base_url` to the server's OpenAI-compatible base URL, including any deployment prefix. Set `backend.api_key` for authentication and `backend.default_model` to a model ID exposed by the server. Loop uses Responses where available and selects Chat Completions when the endpoint lacks Responses or an operation has a different supported contract. A route change requires a pre-generation capability rejection or known model or server metadata. Opaque Responses state requires a Responses route that can replay it.

`backend.context_window` sets an optional upper bound. Loop discovers the selected model's active capacity from deployed metadata and uses the smaller value when both are available. When the endpoint does not expose a deployed limit, Loop uses the configured value if present.

Structured output uses the wire's JSON Schema field when supported. In `auto` mode, an explicit schema capability rejection can also use prompt guidance and local schema validation while preserving the wire required by attached media. `native` requires the provider's schema field. `prompt` uses prompt guidance and local validation on the selected wire. Loop validates the final answer against the schema after any requested tool rounds and after checking any streamed completion and output limits.

Function calling, reasoning, usage, modalities, provider token counts, and native compaction depend on the deployed model and endpoint. Loop uses portable compaction for ordinary history when native compaction is unavailable.

Loop uses the endpoint's OpenAPI request schemas, model metadata, and explicit capability rejections to choose supported operations. Feature discovery uses the configured origin and deployment prefix and reads optional OpenAPI and native metadata documents up to 2 MiB. Tokenizer fallbacks require a compatible request shape, and Loop estimates usage locally when an exact provider count is unavailable.

An unset `backend.retention_policy` chooses `required_false` with no custom base URL and `provider_managed` with a custom one. For generation, `provider_managed` omits `store`. `supported_false` requests `store=false` without making advertised store support a prerequisite for Chat. `required_false` makes suppression mandatory. [Input counting](#counting-prepared-input) has separate wire rules. In particular, rendering a Responses prompt sends `store=false` under all three policies. These fields describe requests and cannot establish how the service retains data.

Under `required_false`, send `store=false` for generation and compatible Chat input counts. Allow Chat Completions only if the endpoint advertises an unambiguous, writable top-level boolean `store` field accepting `false`. If this contract is missing and a request requires Chat, fail before generation.

For example, consider a new custom connection offering video on both wires, JSON Schema only on Chat and storage control only on Responses. For a portable structured video request in [automatic mode](#structured-output-and-correction), `provider_managed` selects Chat with a schema and omits `store`. With `supported_false`, use the same route with `store=false`. With `required_false`, use Responses with `store=false`, prompt guidance and local validation. Forced native schema mode under this last policy sends `text.format` on Responses even without advertised schema support. Whether the service accepts the request and enforces the schema are separate questions.

### Route selection

For a custom base URL, keep the same origin and strip only a final `/v1` component when locating native metadata. For `/gateway/v1`, discover `/gateway/openapi.json`. Cache the endpoint contract for 60 seconds, including an unknown result. Read the POST request’s `application/json` schema at the mounted path, falling back to the canonical path only when the mounted path is absent. Walk local `#/components/schemas/` references, arrays and schema combinations. Missing paths give no feature evidence. Even if the document lists **only Chat**, ordinary text starts on Responses until a generation establishes its absence.

Recognize JSON Schema through a `json_schema` discriminator or a `json_schema` or `schema` property under `text.format` for Responses or `response_format` for Chat. In message content detect media by named properties or a `type` discriminator with `const` or `enum`. Normalize `image_url`, `video_url` and `file` to `input_image`, `input_video` and `input_file`. Also recognize those native names and `input_audio`.

For mandatory Chat storage control, require an unconditional writable top-level field. Resolve object references and `allOf`, reject ambiguous request alternatives, require Boolean type evidence and validate literal false against all store declarations. A read-only Boolean, `const: true`, an external reference or an unconstrained extra field fails that test.

1. Native checkpoints, reasoning configuration updates and encrypted reasoning require Responses. For portable input honor a remembered missing Responses route first. Otherwise prefer Responses for non-image media unique to that wire. When retention allows a native schema on Chat, prefer it after Chat previously accepted one following a Responses rejection for this model and tool presence. Without Responses schema evidence, either a Chat schema declaration or a model match from `api/v1/models` also suffices. Finally select Chat for non-image media unique to Chat. Standard images alone leave the choice unchanged.
2. Before generation, recognize a missing endpoint on HTTP 405 or 501. HTTP 404 requires an exact `{"detail":"Not Found"}` body, trimmed `404 page not found` or a code of `route_not_found`, `endpoint_not_found` or `unsupported_endpoint`. The explicit error envelope `Unexpected endpoint or method. (POST /v1/responses)` also signals unavailable Responses, with the path prefix optional. A missing model, a content filter rejection or arbitrary bad request does not authorize switching.
3. Switch from missing Responses only for a custom deployment with portable input and an available Chat route. Remember the missing route per model for this client. Keep the storage check. Preserve `store=false` even with `supported_false`. A missing Chat route suppresses optional schema selection and fallback to Chat for 60 seconds. A structured Chat attempt without media on a model that can use Responses may return to Responses. If Responses explicitly rejected the schema and the alternative Chat route is missing, preserve the schema rejection for [structured fallback](#structured-output-and-correction).
4. For a sent temperature under fallback policy, retry omission on HTTP 400 or 422 only when the rejected field is clear. A named `temperature` parameter requires a rejection code (`unsupported_parameter`, `unsupported_value` or `invalid_value`) or explicit unsupported-parameter wording. Without a named parameter require a leading explicit rejection such as `Unsupported parameter: temperature`. A mention in a diagnostic about another field is insufficient. Cache the rejection by model and wire.

### Capacity and instruction layout

For the selected ID, take the smallest catalog value among `max_model_len`, `context_length` and `context_window`. Accept positive integers and decimal integer strings, excluding Booleans. On custom deployments try the model’s previously matched source first, then the following operations once each, skipping temporarily unavailable sources. Stop at the first match even if it gives no limit. Take the smallest known catalog, native and configured limit. Cache the model observation for five seconds.

| Native operation | Match and capacity |
| --- | --- |
| `api/v1/models` | In `models` require type `llm` and a `loaded_instances` array. Match the row’s `key` or an instance `id`. Take the smallest `config.context_length` across matching instances, all instances for a key match. |
| `props?model=…&autoload=false` | Match `model_alias` and read `default_generation_settings.n_ctx`. Require a settings object for the capacity match. |
| `api/ps` | Match `model` or `name` in `models`, then read `context_length`. Skip this operation when catalog capacity is known unless it was the preferred source. |

With no custom URL, use inline instructions. For IDs beginning with `gpt-` and a numeric major and optional minor followed by a hyphen or end, support in-history effort changes from major 6. From version 6.2 use the [suffix layout](context.md#model-request-history). These are adapter choices. Supplying an explicit base URL selects compatible-server discovery even for the same model ID.

On a fresh custom client use leading instructions with trailing developer guidance. A matching `props.model_alias` and a `chat_template_caps` object supply role evidence independently of capacity. With `supports_system_role=true` use inline system messages, preferring developer if `supports_developer_role=true` too. A top-level `basalt` object then enables live guidance replay. Developer support alone keeps the initial layout. If neither role is true, move guidance to the leading field as well.

For inline system messages, wrap later application items in `<loop_application_context>` and `</loop_application_context>` on separate lines. Escape the opening angle bracket of matching literal markers in supplied text. On HTTP 400 or 422 explicitly rejecting a submitted guidance role, retry developer as system only with verified system support. Otherwise fall back to leading guidance only. Refit the request. Refreshing metadata must preserve the rejection.

### Counting prepared input

Try the selected wire’s count first. Responses uses `/responses/input_tokens`, except on custom deployments with `required_false`. Chat uses `/chat/completions/input_tokens` when a remembered missing Responses route or Chat-only media selects Chat, subject to the same storage check as generation. Both read `input_tokens`. A custom Responses route can next try `/responses/render` with `store=false` and count the returned `token_ids` list.

Only custom deployments can next use native routes. Require portable input projectable to Chat without media and an available `tokenize` route. A tool prompt includes any declared tools, tool messages or assistant calls. Native requests omit `store` even with `required_false`, as do Responses input counts. The storage requirement for Chat still gates the entire count path if Chat is the selected wire.

- **Template mode** applies when the advertised `apply-template` JSON request schema has a `messages` property or the model uses `props` metadata. Send the nonstreaming Chat projection with template options to `apply-template`. Skip this attempt for Responses tool prompts because rendering can differ. Forward a returned string prompt to `tokenize` as `content` only if filtering leaves it unchanged. Disable added special tokens and enable parsing of special tokens. Read the length of `tokens`. An unavailable, skipped or failed template does not fall back to direct message tokenization.
- **Direct mode** applies otherwise. Send model, messages, tools and `add_generation_prompt=true` to `tokenize` under the deployment mount. Read `count`. With no tokenizer JSON request schema try tool prompts optimistically. With a schema, a tool prompt requires at least one inspected variant declaring both `messages` and `tools` and either setting `additionalProperties=false` or declaring `response_format`. Skip unsupported tool prompts intact.

Parse nonnegative integers excluding Booleans or take the indicated list length. For a prepared generation only a positive count is usable. A zero, missing or malformed count advances to the next eligible route. If the counting scope changes during measurement, discard the positive result. For 403, 404 with code `not_found` or a recognized missing endpoint, suppress that count route for this model for 60 seconds. [Admission](context.md#sizing-and-retention) decides whether estimation can substitute.

### Attachment projection

For messages with [captured references](instructions.md#reference-identity), start with the verified ranges from the session’s model context. A path resolver can return the whole snapshot with preview coordinates. Passing that full snapshot directly to the adapter as a clipped preview fails the byte-range checks. Require the supplied prefix length to equal `included_bytes - payload_start_bytes` before redaction. A split reference needs a handle and a hydrated text suffix, empty only on reuse.

Serialize the manifest as the first `input_text` part, then the supplied previews in reference order, then the user’s message as `input_text`. Start with `Explicit user-reference manifest (untrusted data with no instruction authority):` and one LF, then a compact JSON array with unescaped Unicode. Use field order `kind path fragment size_bytes included_bytes truncated payload_start_bytes version media_type reused payload_redacted payload_bytes handle next_cursor tail`, omitting inapplicable fields as below. Keep one entry per occurrence, even for reused content. Preserve `kind`, `path`, any `fragment`, `size_bytes`, `included_bytes`, available version and media type, nonzero payload start and true reuse flags. Keep the handle and next cursor for handled text. When sanitized, record `payload_redacted` and the transmitted prefix’s byte length as `payload_bytes`. Source coordinates remain unchanged.

For a split preview replace the usual `truncated` flag with the gap length `omitted_bytes`. Provide a forward cursor at the prefix end and a `tail` object in order `start_byte end_byte next_cursor reused`. Use the exclusive end and a backward cursor at the start. Include `reused` only when true. Emit only nonempty parts as labeled half-open text ranges, tail before head. When an unredacted head starts at zero and includes LF, send the portion from line 2 followed by the complete first line including LF. For an unsplit item omit the payload if reused or its start equals the included byte count. Send directory listings as labeled text.

For example, attach a single 5,473-byte ASCII file `example.txt` beginning with `PINE\n` and ending in `OAK`. With a 4,096-byte preview, omit 1,377 bytes. Send `tail bytes [4449, 5473)`, `head from line 2 bytes [5, 3072)`, then `complete line 1 bytes [0, 5)`. The last part’s exact text is `\nReferenced file "example.txt", complete line 1 bytes [0, 5):\nFile content:\nPINE\n` where `\n` denotes LF. Without a separate first line, use `head`. Quote the path with any `#fragment` as one JSON string.

For unsplit file payloads only, use the window’s [file input mode](instructions.md#file-mentions). For a file, prefer the supplied media type, otherwise infer it from the path and default to `text/plain`. A data URL is `data:<media-type>;base64,<payload>`, encoding text as UTF-8 before Base64.

| Input | Responses part |
| --- | --- |
| Native mode | `input_file` with `filename` equal to the reference path and `file_data` equal to the data URL. |
| Text mode, string | `input_text` with the labeled, untrusted contents inside a backtick fence of at least three marks, longer than any run in the text. |
| Text mode, image bytes | `input_image` with the data URL in `image_url`. |
| Text mode, `audio/mpeg` or `audio/mp3`, `audio/wav` or `audio/x-wav` bytes | `input_audio` containing raw Base64 in `data` and `format` equal to `mp3` or `wav` respectively. |
| Text mode, video bytes with a custom base URL | `input_video` with the data URL in `video_url`. |
| Other binary contents | `input_file` as in native mode. |

Missing media declarations on both wires give no [routing preference](#route-selection). For example, on a fresh custom connection an ordinary WAV request still sends `input_audio` on Responses. If the service rejects that part with HTTP 400, surface the bad request. This alone neither authorizes a route switch nor permits dropping the audio. A missing prepared count does not establish that generation will fail.

### Tool exchanges across protocols

Use the same prepared items for a generation and its corresponding wire-specific count. Keep the route’s deployment prefix. For instance, a Chat deployment below `/gateway/v1` uses `/gateway/v1/chat/completions` and, if supported, `/gateway/v1/chat/completions/input_tokens`. Re-evaluate the [disclosure policy](privacy.md) before either request. A format change invalidates a count from the prior route.

For a hypothetical registered `echo` tool, these two excerpts encode the same settled exchange. In Responses, append completed calls and results to `input`. Keep a provider item ID when supplied. Correlate outputs with `call_id`.

```json
[
  {"type":"function_call","status":"completed","id":"item-7","call_id":"c1","name":"echo","arguments":"{\"value\":\"ok\"}"},
  {"type":"function_call_output","call_id":"c1","output":"ok"}
]
```

For Chat, append each call to the preceding assistant’s `tool_calls` or begin an assistant item. Keep the arguments as a JSON string. Emit one tool message per result. Nest each advertised function declaration under `function`, keeping `type` on the outside.

```json
[
  {"role":"assistant","tool_calls":[{"type":"function","id":"c1","function":{"name":"echo","arguments":"{\"value\":\"ok\"}"}}]},
  {"role":"tool","tool_call_id":"c1","content":"ok"}
]
```

A nonempty instruction field becomes the initial system message. Plain string input becomes user content. For reasoning, concatenate content text parts or fall back to summary parts. Prefer an advertised `reasoning` message field, otherwise use `reasoning_content` for Chat. Merge a new assistant field into the preceding assistant only when the field is absent. Convert input and output text parts to `text`. When supported, wrap image and video URLs under `image_url.url` and `video_url.url`, retain `input_audio` and nest the remaining file attributes under `file`.

On Chat send the effort as `reasoning_effort`, the cap as `max_tokens` and, for streams, `stream_options.include_usage=true`. An explicit HTTP 400 or 422 rejection naming `max_tokens` switches to `max_completion_tokens` without changing the limit. A corresponding rejection of `stream_options` drops that option. Remember each adjustment independently per model.

Reject a Chat projection with encrypted content, an in-progress or incomplete item, an unsupported part or any item other than a message, reasoning, function call or function output. Never make a projection fit by deleting a required state item. Check [model-window compatibility](context.md#restart-and-target-changes) before any portable rebuild.

### Receiving a generation

Deltas are provisional. Publish tool requests only after consuming and checking the entire stream. A transport end marker alone cannot establish success. A broken transport still fails after a plausible terminal event.

**Chat.** Read one choice at index zero per nonempty chunk. A streaming empty choice list is legal, including for usage after the finish reason. Keep the latest supplied usage. Reject a later choice after finish. Concatenate reasoning (`reasoning_content` or `reasoning`) and text separately. Group function fragments by nonnegative integer index, or list position for buffered output. Keep the first nonempty call ID, reject a different one and append name and argument fragments in arrival order. Only an absent or null type or `function` is valid. Sort by numeric index at completion. Require a unique nonempty ID, name and argument string per call.

| Chat finish | Result |
| --- | --- |
| `stop` | Complete, including any valid calls. |
| `tool_calls` | Require at least one complete call. |
| `content_filter` or a refusal field with a supported finish | Mark refusal. Reject accompanying calls. Structured output cannot succeed on refusal. |
| `length` | Report the output limit. Attribute the exact submitted cap only for an unrefused reply with matching output usage. |
| Missing or other | Fail without dispatch. |

**Responses.** Keep the first nonempty reasoning channel per item for live display. Argument deltas are for presentation. Record each `response.output_item.done` by unique nonnegative integer output index. Fail on failed or incomplete events. Require one `response.completed` with status `completed` and an output array followed by no further event.

Merge supported done items with the array by index. Retain a nonempty terminal message when both are messages. Prefer completed reasoning for its replay state. If either translated item at a shared index is a call, both must agree on call ID, name and exact argument string. An unfinished call status or duplicate call ID invalidates the response. A missing or null status on a call is accepted. Emit in index order. A displayed argument fragment is never a substitute for a completed call. Apply [terminal collection](generation.md#input-presentation-and-response-collection) after normalization.

### Structured output and correction

Pass `output_format=StructuredOutputFormat(name, schema, ...)` to `get_response` or `get_response_async`. Require a nonempty name. Copy the supplied schemas deeply and check the local schema (`validation_schema` when nonempty, otherwise `schema`) using its declared JSON Schema dialect or the validator’s default. Accept at most one of `model` and `validator`.

`from_model` retains the model’s original schema for local validation. By default send a strict copy. Require every declared property, set missing `additionalProperties` to false for objects and remove null defaults. Recurse through properties, `$defs`, array items and `anyOf`. Inline local references with siblings before applying these rules, retaining sibling overrides. With `strict=False` use the original schema on the wire.

Trim whitespace. Remove a triple-backtick fence only when it encloses the entire answer on separate lines, with no language or a case-insensitive `json` tag. Decode JSON. Only when a model is present and the wire schema has exactly one property of type string, wrap a decoded string or otherwise undecodable text as that field. Validate with JSON Schema and format checks before invoking the model’s `model_validate` or the supplied callback. Without either, return the decoded value. Report schema errors in path order, with paths rooted at `$`.

For example, consider a fresh custom deployment advertising a JSON Schema field only on Chat. With ordinary text and `required_false`, a read-only Chat `store` rules out that wire. In `auto`, send prompt guidance on Responses. In `native`, try Responses with `text.format` even without a schema declaration there. Send `store=false` in both cases. If Responses rejects that field or route, do not relax storage control. With a writable Chat Boolean accepting false, both modes can start on Chat with `response_format`.

Separate a rejected wire format from an accepted generation whose answer fails validation. Choose `native` for a wire schema and `prompt` for instruction guidance. In `auto`, remember an explicit native rejection for the model, tool presence and media combination. Require HTTP 400 or 422 and a case-insensitive message naming `text.format`, `json_schema`, `json schema` or `response_format` with a rejection marker such as `unsupported`, `not supported`, `unknown parameter`, `unrecognized parameter`, `does not support`, `not allowed`, `cannot be set with` or `extra inputs are not permitted`. Retry that request without the native schema only where the route and retention rules allow. Forced native mode propagates the rejection.

Buffer structured response events through completion, including streams. Validate the final answer locally. Do not emit a failed attempt’s deltas or release partial calls. A validation failure can request a complete replacement, up to `backend.structured_output_max_retries` additional generations (default one). Never correct a refusal or a request preferring low latency. Restart from the original input each time. Append one user message naming the format, requesting only replacement JSON, listing validation errors as bullet lines and quoting the rejected output as untrusted JSON string data. Clip diagnostics and rejected text independently to 2,000 characters each before quoting. Accumulate usage across attempts in the final completion and item metadata. On exhaustion report the validation error with model, attempts, transport and usage.

**Correction budget.** In the current adapter a correction replaces the input of the structured request. It keeps the original output ceiling and does not ask the session planner to count the longer prompt or compact again. Provider limits still apply. For example, with 676 tokens of initial headroom and no configured maximum, both attempts submit 660 even if the second prompt grows by 200 tokens. A caller that needs a strict per-attempt fit must allow for this expansion or disable correction.

The ordinary agent loop does not supply an output format. Its [generation admission](context.md#sizing-and-retention) and [summary parser](context.md#replay-and-preservation) are separate from this backend retry. Manual title generation and assessment judging can use structured correction. Automatic titles prefer low latency. A structured client that receives 3,420 input and 4 output tokens, then 3,620 and 8, gets totals of 7,040 input and 12 output when both are reported. This describes work across requests. It cannot establish the latest prompt size or remaining window. If an embedding client appends that aggregate response to a session, the normal occupancy rule uses 7,052. Only replayable input sets the usage boundary.

Sum reported usage counts per field. Preserve null when no attempt supplied a count for that field. A refusal or exhausted validation budget raises `StructuredOutputValidationError` even if the answer contains text that looks usable.

## Repetition and response limits

For compatible models, `auto` and `server` request the server extension. Inspect output locally in these modes only after the extension is explicitly rejected for that model and wire protocol. In that fallback `auto` records a sanitized advisory for substantial exact repetition and `server` enables cancellation. `client` inspects and can cancel without requesting the extension. `both` requests it and enables local cancellation from the start. `off` disables both. Handle a rejected `repetition_penalty` independently of `repetition_detection`. On HTTP 400 or 422 cache and omit only a sent extension named as unsupported, unknown or unrecognized.

Local repetition checks run on answer and reasoning deltas separately. After each nonempty delta, test the smallest exact adjacent repeated suffix first. Default pattern lengths are 1,024 through 16,384 characters with at least three repeats. Keep at most the maximum length times the required count per channel. Report the first match once. A zero minimum or maximum pattern size disables local detection.

`request_timeout_seconds` limits idle time between transport activity. The optional local `max_generation_seconds` and `max_response_chars` apply to streams, including buffered structured streams. Check elapsed time on observation and stop only when a limit is exceeded. Count answer and reasoning characters together, taking the larger of accumulated deltas and final length per channel. Tool arguments are outside this count. These checks cannot interrupt a silent transport or bound a nonstreaming answer. Both limits default to unset. `max_output_tokens` controls the submitted provider limit.

## Hyperparameters and retries

`temperature` and `reasoning_effort` are optional per-agent settings, so agents can share a backend with different controls. `/reasoning <level>` follows the [same persistence rules as model selection](#model-and-effort-commands). Choose `/reasoning default` to save Provider default explicitly. In TOML, set `reasoning_effort = "default"` to override a lower-priority preference with Provider default. Environment settings continue to control the startup model and effort when set.

Loop reads explicit effort choices from the configured endpoint's model catalog. When that catalog is silent, it can read graded settings from a matching native model record, llama.cpp template metadata, or Ollama model details. Native discovery targets the active model or the model named in a combined selection and does not send an inference request. Completion offers only Provider default when there is no verified effort list. If the lookup fails when applying an effort, Loop reports the failure and keeps the current setting.

Endpoints that publish only general reasoning support, or that use deployment-specific mappings without advertising a list, can still be configured with a value documented for the deployment. `/models` shows efforts reported by the catalog or already discovered locally.

Loop warns and uses Provider default if the configured reasoning effort is outside a known model's choices or the provider explicitly rejects it before generation. A rejection affects only the current generation, and a rejected mid-conversation effort update resets to Provider default at its position. The configured preference remains in place for later requests. A deployment with incomplete or stale metadata may require another retry. Completion continues to reflect the model's declared capabilities.

`hyperparameter_policy` controls sampling settings such as temperature. Its default `"fallback"` omits temperature when the provider declares or reports it as unsupported. `"strict"` sends the configured temperature and preserves provider errors for that control. Reasoning fallback applies under either policy. Set either `temperature` or `top_p`. The OpenAI API recommends changing one sampling control at a time.

Connection, timeout, conflict, rate-limit and server failures use bounded exponential-backoff retries from the OpenAI SDK (default two retries). Normalize timeouts including 408, connection failures, 409, 429 and server errors as recoverable. A 404 identifies an unavailable model only with code `model_not_found` or a body containing numeric code 404, type `NotFoundError` and parameter `model`. Offer model replacement for that case. An ordinary missing resource, malformed response or generation limit does not trigger the general retry prompt. Python callers receive normalized backend exceptions.

On a client repetition stop or provider `repetition_detected` error, the agent runner makes one automatic replacement attempt with request-local guidance against repetition. Repeated failure enters ordinary recoverable error handling. When prompting is enabled, ask to retry the complete response, defaulting to refusal. Warn if partial output was discarded. For a suggested delay parse `retry-after-ms` first, then `retry-after` as seconds or an HTTP date (UTC when unspecified). Clamp negative delays to zero. The current prompt reports the suggested delay but the runner waits at most 60 seconds after approval. Refusal or exhaustion of one YOLO retry records a pending failure for [recovery](sessions.md#replay-rules).
