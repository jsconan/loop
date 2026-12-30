# Instructions, mentions and skills

[Wiki](README.md) · [Commands](commands.md) · [Context](context.md) · [Files](files.md)

## Contract

Build instructions from agent identity and general policy, the applicable project chain, activated skills and bounded discovery information. Keep operation-specific guidance with the offered definition. Bind provenance and digests to the captured text so later filesystem changes cannot rewrite an admitted request. Fail before dispatch if mandatory content cannot fit.

Parse mentions from submitted input even when no completion ran. Resolve explicit references or report failure. Treat unresolved ordinary Markdown links as text. A skill mention prioritizes metadata while processing that user input, potentially across several model turns. Clear the priority after the run or recovery attempt. Infer every applicable skill as early as possible even without a mention. A mention, comparison or negation alone cannot establish that its body applies. Recheck applicability when the task or affected files change and before dependent actions. Prefer an extra applicable activation to missing required guidance. Activation changes instructions on the next turn. Defer dependent actions from the activation batch so the model can reconsider them under the new instructions.

## Acceptance

| Scenario | Required observation | Enforcement | Checks |
| --- | --- | --- | --- |
| `instructions.scope` | Read inside a nested project, then act outside it. Use applicable ancestor instructions without adopting outside guidance. | [instructions](../../src/loop/instructions/instructions.py), [instructions utils](../../src/loop/instructions/utils.py), [prefix](../../src/loop/agent/prefix.py) | [unit · instructions](../../tests/unit/instructions/test_instructions.py "test_manager_discovers_project_instructions_and_skills"), [unit · instructions utils](../../tests/unit/instructions/test_utils.py), [unit · prefix](../../tests/unit/agent/test_prefix.py) |
| `instructions.reference` | Submit quoted, bracketed and Markdown forms for the same path. Preserve the captured bytes and validate the selected fragment. | [parser](../../src/loop/mentions/parser.py), [mentions manager](../../src/loop/mentions/manager.py), [handlers](../../src/loop/mentions/handlers.py), [mentions models](../../src/loop/mentions/models.py) | [unit · mentions manager](../../tests/unit/mentions/test_manager.py "test_manager_validates_explicit_mentions_and_gracefully_dispatches_markdown_links"), [unit · parser](../../tests/unit/mentions/test_parser.py), [unit · handlers](../../tests/unit/mentions/test_handlers.py) |
| `instructions.capture` | Relocate an internal source in the same workspace while preserving captured text. Reject a mismatched digest. Resolve duplicate Markdown headings to their original byte ranges. | [instructions models](../../src/loop/instructions/models.py), [hashing](../../src/loop/utils/hashing.py), [markdown](../../src/loop/utils/markdown.py) | [unit · instructions models](../../tests/unit/instructions/test_models.py "test_captured_instruction_always_retains_content_and_rejects_digest_mismatch"), [unit · hashing](../../tests/unit/utils/test_hashing.py), [unit · markdown](../../tests/unit/utils/test_markdown.py) |
| `instructions.suggestion` | Suggest a unique strong description match among visible skills. Omit a tied suggestion and keep activation a separate decision. | [skill manager](../../src/loop/instructions/skill_manager.py), [prefix](../../src/loop/agent/prefix.py) | [unit · skill manager](../../tests/unit/instructions/test_skill_manager.py "test_catalog_suggestion_requires_a_unique_match_to_visible_metadata"), [unit · prefix](../../tests/unit/agent/test_prefix.py) |
| `instructions.shadow` | Shadow a saved skill with another definition of that name. Skip restoration of the old activation. An authorized pending activation resolves the current name at dispatch. | [skill manager](../../src/loop/instructions/skill_manager.py), [skills](../../src/loop/tools/skills.py), [loop](../../src/loop/loop.py), [runner](../../src/loop/agent/runner.py) | [unit · skill manager](../../tests/unit/instructions/test_skill_manager.py "test_explicit_directory_order_resolves_duplicate_names_and_reports_shadowing"), [unit · instructions](../../tests/unit/instructions/test_instructions.py "test_reactivate_skills_restores_only_matching_current_identities"), [unit · skills](../../tests/unit/tools/test_skills.py), [unit · loop](../../tests/unit/test_loop.py) |
| `instructions.batch` | Put a file mutation before a new activation in the same response. Interrupt before approval. Recover the activation with the mutation already settled as deferred. | [runner](../../src/loop/agent/runner.py), [skills](../../src/loop/tools/skills.py), [skill manager](../../src/loop/instructions/skill_manager.py) | [unit · runner](../../tests/unit/agent/test_runner.py "test_runner_persists_deferrals_before_any_later_tool_can_recover"), [unit · skills](../../tests/unit/tools/test_skills.py), [integration · skill revocation](../../tests/integration/execution/test_skill_revocation.py) |
| `instructions.budget` | Admit a document exactly at its limit. Omit an optional block that would overflow. Mandatory tool usage that takes the document over budget stops generation. | [instructions](../../src/loop/instructions/instructions.py), [prefix](../../src/loop/agent/prefix.py), [window](../../src/loop/session/window.py) | [unit · prefix](../../tests/unit/agent/test_prefix.py "test_published_tool_instructions_follow_the_request_and_its_budget"), [unit · instructions](../../tests/unit/instructions/test_instructions.py) |
| `instructions.lifecycle` | Activate and deactivate before first save and after history exists. Persist identities at the appropriate boundary. | [instructions commands](../../src/loop/instructions/commands.py), [instructions](../../src/loop/instructions/instructions.py), [session manager](../../src/loop/session/session_manager.py) | [unit · instructions commands](../../tests/unit/instructions/test_commands.py "test_skill_commands_deactivate_all_loaded_skills"), [unit · session manager](../../tests/unit/session/test_session_manager.py) |
| `instructions.catalog` | Prefer explicitly referenced skills under catalog pressure. Keep a fitting preferred entry even if the warning would displace it. Do not activate from a mention alone. | [skill manager](../../src/loop/instructions/skill_manager.py), [instructions](../../src/loop/instructions/instructions.py), [constants](../../src/loop/constants.py) | [unit · skill manager](../../tests/unit/instructions/test_skill_manager.py "test_catalog_retains_a_referenced_skill_when_a_warning_would_exhaust_the_limit"), [unit · instructions](../../tests/unit/instructions/test_instructions.py) |

## Implementation and limits

The instruction manager and skill tools share state. Catalog availability does not prove a specific model will select the right skill. Exercise inference with unnamed tasks and verify the actual next request. File reference identity is independent of permission to read it again.

**Minimal chat example.** The checkout’s [chat.py](../../chat.py) is intended to support path mentions in a small in-memory chat without project instructions, skills or tools. It currently reports an error and stops before the first prompt. It passes a working-directory callback to the path handler and omits the required permission manager. Recheck path resolution and denial with a path reference and explicit permissions before relying on this example. The [direct backend example](../user/extensions.md#use-the-backend-directly) covers tool-free requests without attachments.

## Project instructions

Loop checks each directory from the Git project root to the active instruction directory. Outside Git it checks only that directory. A nested directory’s rules become applicable when it enters scope. Loop skips unrelated subtrees. `AGENTS.md` is the default filename. Library callers can set `agents_filenames=("AGENTS.md", "CUSTOM.md")`. Loop uses the first eligible file in each directory. It skips ignored sources and links that resolve outside the discovery root.

More specific project instructions follow less specific ones, then runtime context, the skill catalog and active skills. Read UTF-8 and strip optional YAML frontmatter enclosed by lines containing only `---` after trimming. Require a mapping. Skip malformed frontmatter with a diagnostic without trying a later filename in that directory. Propagate read and decoding failures. Trim each body, skip empty ones and separate the rest with a blank line. The default complete instruction limit is 64 KiB in UTF-8. Reject over-budget mandatory instructions before generation.

Capture the body before adding link wrappers or skill descriptions. Keep the text, SHA-256 digest and canonical absolute path. For a source within a bound workspace, also keep its workspace ID and relative POSIX path. Resolve that path against a relocated root only for the same ID. External paths stay absolute. Replay the captured text without reopening either path.

For [revisions](context.md#checkpoint-coverage-and-replay), identify a section by its kind, a colon and the first 24 hexadecimal digits of SHA-256 over UTF-8 `source:name` (use `None` for absent values). Only `active_skill` has a name. In order, the kind and source are `agent_identity` from `agent`, `agent_instructions` from its declared source, `agents` from each canonical path or `injected`, `runtime_environment` from `runtime`, `skill_catalog` from `skill_discovery`, and `active_skill` from each canonical definition path. Omit absent sections.

For a [copied assessment workspace](assessment.md#trial-execution), the worker passes a logical `workspace_label_root` to `InstructionsManager.discover`. Form the `agents` and `active_skill` label sources by joining that root with the file’s workspace-relative path. Keep external labels absolute. Use the actual trial paths for discovery, link resolution, skill activation and captured provenance. The logical label grants no access.

Compare SHA-256 of each section’s UTF-8 content, including any `<instruction_file path="…">` wrapper and active description. Exclude the enclosing `<active_skill name="…">` from this digest but include it in the replacement text. Put each wrapper tag on its own line. The canonical document groups active sections in discovery order, separated by one newline inside `<active_skills>`. In-history baselines and revisions use individual sections instead.

Use Markdown links such as `[Conventions](docs/wiki/README.md#reading-a-contract)` to point to supporting sections. Loop gives the model the virtual source path for workspace instruction files that contain links. Sources inherited from above the working directory use the read-only `$PROJECT_ROOT` prefix, which stays valid as the working directory changes within the project. The agent resolves relative links from the containing file and can pass the destination with its heading fragment to the file read tool. Reads happen on demand through normal file permissions.

Successful file reads, directory listings, and writes within the selected workspace update the active instruction scope before the next model request. Paths resolving outside that workspace, including links to external build data, leave its instruction scope unchanged. A command with possible effects invalidates instructions for a fresh check. Loop does not infer a new instruction directory from every path a subprocess touches. Context diagnostics show source paths, sizes, and digests.

### Instruction budget

1. Join the [agent sections](generation.md#agent-instructions), project bodies, runtime block, ordinary catalog and active group with blank lines. Trim each and skip empty sections. Include a distinct priority catalog and any repetition recovery text as a transient suffix, using the same separators. Count UTF-8 bytes. Equality fits. Fit optional active descriptions in discovery order after reserving the required text and suffix.
2. Before generation add the pinned tools’ usage instructions. For each nonempty entry enclose its text in `<tool name="…">` tags on separate lines, in definition order. Join entries with one newline inside `<tool_instructions>` and charge the initial blank line too. An overflow here stops dispatch even if activation succeeded. The earlier activation check includes the bound agent and ordinary document but excludes this usage block and request suffix.
3. Try the [disclosed environment](configuration.md), [skill selection](#request-specific-instructions) and each offered tool’s [request guidance](results.md#request-guidance) in registration order. Charge two separator bytes per block. Skip a block that cannot fit and continue. The [model context budget](context.md#sizing-and-retention) separately accounts for the prepared wire, including schemas, history and revision framing.

For example, with the default identity and policy, an ordinary session scratch directory and no project instructions, skills or tools, the stable runtime block costs 1,006 bytes plus a two-byte separator. The document totals 7,989 bytes even with optional environment disclosure off. An inline baseline can be larger on the wire because of section labels, JSON quoting and replay instructions.

### Runtime block

Use the following text without a trailing newline. When scratch is absent, replace only the value of `temporary_directory` with `unavailable`. Workspace and scratch are virtual names. Optional [environment disclosure](configuration.md) is a separate section.

```text
<runtime_environment>
working_directory: $WORKSPACE_ROOT
temporary_directory: $TMPDIR
Relative file paths start at the working directory. Physical host paths within these roots are also accepted with the same permissions. Quote the path variables in shell commands and saved scripts. Programs and subprocesses inherit the corresponding environment variables; read them from the environment when constructing paths. Command source and saved file content are passed unchanged. Commands can write in private session scratch. Other writes depend on the tool's selected scope and filesystem policy. The default sandbox can read workspace files and return them in output. PATH gives external installed tools lookup only. The sandbox grants access to verified managed toolchains. A failed sandbox command does not prove a host tool is absent. Session working files are retained across commands, turns, and saved-session resumes. Some restored sessions restrict private filenames in scratch.
</runtime_environment>
```

## Mention files and skills

Loop resolves mentions in the submitted message, including pasted text. Choosing a completion is optional. For paths with spaces, use `@"docs/user guide.md"`, `@'docs/user guide.md'` or `@[docs/user guide.md]`. A labeled mention such as `@[Guide](docs/guide.md)` uses the link destination. Resolve required targets first, then optional links in a separate group. Within each group capture one snapshot per resolved path and fragment.

Scan left to right without overlapping matches. An alphanumeric immediately before a marker blocks it, as in `a@b.test`. For a bare marker, take the longest exact candidate ending at end of input, whitespace or one of `,.;:!?)]}`. A path also accepts a following `#` and fragment up to such a boundary. Unmatched bare text such as `@absent.md` or `$HOME` stays literal if that candidate is absent. A quoted or bracketed target is explicit even if unknown. Inside the delimiter, backslash escapes the closing character or another backslash. A recognized labeled mention takes its link destination.

Ordinary inline links are optional only when the Markdown parser recognizes their destination. Images are excluded. Explicit markers are scanned in the original text. Neither a preceding backslash nor a code span reliably protects a delimited mention from resolution. Compare `@'absent.md'`, which asks for a path and can fail, with the bare unmatched form. Deduplicate required and optional targets per handler, with required taking precedence.

By default, use `@` to include project files or directories and `$` to refer to discovered skills. Project attachments apply the workspace's ignore rules and the file read or listing policy before adding context. Loop snapshots permitted content so the model sees bounded, consistent file contents. Explicit skill mentions help select matching skill metadata. To load a skill yourself, use [`/use` or `/skills activate`](instructions.md#agent-skills).

Use `@docs/guide.md#setup` or an inline Markdown link such as `[Setup](docs/guide.md#setup)` to attach one section. Loop includes the heading and its subsections, stopping before the next heading at the same or higher level. Markdown links accept percent-encoded paths and fragments. Encode a literal `#` in a Markdown filename as `%23`. An exact `@` filename takes precedence. A recognized explicit reference that cannot resolve reports an error. An unresolved ordinary link stays in the message as text.

When embedding Loop, `Loop.create_default(..., path_marker="%", skill_marker="~")` enables mentions such as `%README.md` and `~review`, including terminal completion. An injected `MentionManager` provides its own handlers, markers, and completion. With `!` as a mention marker, Markdown images stay literal and `![README.md]` is a bracketed mention.

Requests place a compact manifest and bounded previews before the user's message. Large text attachments show their beginning and end, with a separate label for the first line when the preview includes it in full. Loop can answer from those excerpts, continue from either edge, seek to a known location, or search the saved snapshot. An explicit fresh read uses the current file. Complete text files can use the configured native file format. [File mention limits and transport](instructions.md#file-mentions)

## File mentions

For complete text references, the OpenAI-compatible backend defaults to `text` when a base URL is supplied and `native` otherwise. Set `file_input_mode="text"` to send text or `file_input_mode="native"` to use the backend's attachment format. Split previews are sent as text ranges. See [attachment projection](providers.md#attachment-projection) for the manifest, range order and binary formats.

Project-path mentions use immutable content snapshots so resumed conversations can read the original version. A file or listing snapshot can occupy up to 10 MiB. Section lookup requires the **entire source** to fit within 1 MiB. Use `read_text_file` for larger text files.

For Markdown links, split off the fragment before percent decoding. Reject a scheme, authority, query or missing path. Match a decoded fragment exactly against top-level CommonMark headings. Lowercase the stripped visible text, including inline code and image descriptions. Keep letters, combining marks, numbers, underscores, hyphens and spaces. Replace each space with a hyphen and disambiguate in order with the first unused suffix `-1`, `-2` and so on. Preserve the original bytes and line endings of the selected range.

Each group has 64 KiB of preview space and each reference has at most 4 KiB. For each text file divide the remaining space by the number of references still to process, rounding down, before applying the per-file cap. Reserve one quarter of a clipped file’s allowance for its tail. Keep complete UTF-8 characters and charge actual head and tail bytes. Directory listings use only a prefix. A NUL byte or invalid UTF-8 in a whole file selects binary input. Require the complete binary within 4 KiB and at most two references in that group. Skip an ineligible optional binary or fail a required mention.

Cached reads and searches check the original project sources against current policy. For a saved snapshot without recorded source authority, retrieve omitted content through a fresh authorized read of the source.

## Reference identity

The version of a captured reference is `sha256:` followed by the lowercase hexadecimal SHA-256 digest of **all** captured bytes, using UTF-8 for text. Generate the independent [handle and cursor](results.md#read-bounded-text) before clipping the displayed prefix. A partial representation cannot seed the complete artifact.

A reference has `0 ≤ included_bytes ≤ size_bytes`. Truncation corresponds to an incomplete prefix. If present, the tail begins strictly after that prefix and before the end. Within stored session reference artifacts, bind one opaque handle to one digest. A [reloadable web handle](results.md#reload-and-evidence-selection) identifies a source that may return different content on a later fetch. Verify durable bytes independently of a cached copy. Content identity enables deduplication but cannot act as a grant. See [identical bytes from different sources](sessions.md#sqlite-storage).

On repeated references within one request, supply only the prefix beyond previously supplied bytes. Omit a tail already covered by a full reference or an earlier suffix. A partly overlapping new tail can still be emitted in full. Keep transformed payload sizes separate from original source coordinates. Revalidate the actual skill identity and activation before a dependent effect. Deactivation and reactivation cannot transfer an earlier approval.

## Agent Skills

Discover `.agents/skills/*/SKILL.md` in sorted path order within each scope, starting at the working directory and walking up to the repository root, followed by `~/.agents/skills`. Outside Git use just the working directory and user scopes. Skip ignored project directories, including generated output with its own checkout. Check the containing project directory and resolved project scope of linked definitions. Ignoring a visible project’s `.agents` directory for version control still allows its skills.

Unlike project instruction files, skill definitions may link to shared locations outside the workspace. Skip private path components within the workspace and on external targets discovered through project roots. User and explicitly selected skill directories can reference private external locations. Require UTF-8 YAML frontmatter with trimmed nonempty string fields `name` and `description`. Skip invalid definitions with a diagnostic.

The model initially sees only the YAML `name` and `description` of an unloaded skill in the catalog. The catalog lists skills whose instructions are still unloaded. The agent infers which skills apply from the task, project guidance, and the files or tools involved. It activates applicable unloaded skills before dependent work and checks for newly applicable skills as the scope becomes clearer. The next model turn receives the complete Markdown instructions.

### Activation and dependent calls

The inactive catalog has a separate limit of 8,000 characters. The `<available_skills>` wrapper and guidance cost 84 characters. Each `<skill>` adds 59 plus the lengths of its HTML-escaped name and description. An omission warning costs 71 plus the number of decimal digits in the omitted count. For example, `check` with description `Check options.` fits exactly in 162 characters before any warning. An active `<description>` costs 28 plus the escaped description, including its trailing newline. Charge it against both remaining catalog characters and remaining document bytes.

The same entry and a one-skill warning occupy 234 characters with LF separators and no final newline.

```text
<available_skills>
Activate skills required by the current task.
<skill>
<name>check</name>
<description>Check options.</description>
</skill>
<warning>1 skill(s) omitted. Request the full list if needed.</warning>
</available_skills>
```

Exclude active definitions. Consider prioritized names in first-mentioned order, then remaining skills in discovery order. Skip whole entries that do not fit. To fit an omission warning remove trailing nonpreferred entries as needed. If only preferred entries remain, omit the warning. With no inactive skills omit the catalog.

Keep the ordinary catalog in the baseline. Add a differently prioritized catalog as a request suffix only if it fits. On overflow restore the previous priority list and warn. When history ends with a user message and activation is offered, the current selector compares the message with each description in the ordinary visible catalog. Case-fold, take the first four letters of each word of at least four letters and count distinct shared prefixes. Suggest only a unique winner scoring at least two. This suppresses competing tool guidance for that request. Without a winner the catalog can still be repeated alongside tool guidance. No suggestion loads a skill.

Before saving a response with multiple calls, identify schema-valid built-in `activate_skill` calls and `manage_skills` calls with `action="activate"`, including registered aliases. If at least one names a currently available inactive skill, retain **all** such activation calls in order by their call IDs, even a sibling naming an unknown or already active skill. Settle **every other call** in that same durable reply with a warning result `skill.action_deferred` keyed to its call ID. This includes earlier calls and actions that appear independent. Mark the reply ineligible for exact input replay when adding results the provider did not count.

For example, propose a write, `manage_skills(action="activate")`, `activate_skill()` and `activate_skill(name="review")` with `review` available and inactive. Defer the write and the unnamed dedicated call. The management schema permits an omitted name, so it remains eligible and returns `skill.name_required` if authorized. The named activation can still succeed. Only the two retained calls contribute tool execution metrics.

This decision precedes authorization. A later refusal or failure cannot release the deferred effects, even on recovery. A new model reply can propose them again. A batch with only unknown, invalid or already active activation targets does not trigger deferral. Normal validation and permission rules still apply.

### Request-specific instructions

Only consider skill guidance when history ends in a user message. Use the ordinary catalog when activation tools are offered. With a visible catalog and either a suggestion or tool guidance, build this block with LF separators. Replace the catalog line with the entire catalog. Keep the second line only if skills are active. Keep the suggested skill line only for a unique winner and substitute the HTML-escaped name. Suppress competing tool guidance on that suggestion even if the block then exceeds the budget. Outside the block conditions use only the second line for active skills, otherwise nothing.

```text
<skill_selection>
Active skills remain loaded. Follow any applicable skill and its exact response format on this request.
Check skill applicability before starting the task. A description can match even when the user gives no skill name.
{catalog}
Check <suggested_skill>{name}</suggested_skill> first. If its description covers the request, use its exact name in the activation call.
If an unloaded skill applies, request its activation first and use its instructions on the following turn.
</skill_selection>
```

### Restoring activations

Loaded skill descriptions share the catalog's metadata budget and use space remaining after required instructions. Activated skill identities persist with the session and are restored only while the same canonical definition remains available. The model can deactivate one or all skills when their instructions are no longer needed.

Activating an already loaded definition reports no instruction change. Roll back a new activation that exceeds the aggregate budget and return `skill.instruction_budget_exceeded`. A refresh that no longer fits can deactivate restored skills with diagnostics. Reject any remaining overflow in the bound instructions. A skill body is never shortened to make it fit.

When names collide, Loop prefers the nearest applicable project skill, then skills in ancestor directories, then user skills. With an explicit list of skill directories, the first definition wins. A different canonical location cannot inherit the previous activation. File activity can change the applicable instructions without moving the command working directory.

Restore a saved activation by name and canonical instruction path, then load the current body. A missing or shadowed definition produces a diagnostic and stays inactive. An edit at the same path can change what loads. Within a live refresh the existing command authorization token transfers only for a still-active matching path with equal loaded body. Changing the body on refresh or deactivating then reactivating invalidates a prior command snapshot. At admission, compare every referenced name, root and token together under the same lock. This guards the published activation state. It does not continuously watch file bytes between refreshes.

A pending `activate_skill` or `manage_skills(action="activate")` call identifies the skill by name alone. On [recovery](sessions.md#replay-rules), a `not_started` call goes through ordinary validation and authorization unless later user input superseded it. At dispatch, refresh the catalog and resolve the name again. A new shadowing definition can therefore be activated after restart. An unavailable name returns `skill.unknown`. Previously deferred calls stay settled.

### Authoring skills and loading resources

Instruction and skill frontmatter use YAML 1.2 by default, so unquoted values such as `yes` and `on` remain strings.

For skill discovery, the agent uses the visible catalog and loaded instructions. The `list` action in `manage_skills` provides information the current request still needs, such as entries omitted from the catalog. Resource listing locates needed resources with unknown paths. Resources with known paths can be opened directly.

Use `/skills` to list discovered skills by name and see which are active. These commands share activation state with the skill tools. Changes apply to the next model request. Loop saves them immediately in a session with history. A fresh session carries them in memory until its first save.

- `/use <name>` or `/skills activate <name>` loads a skill.
- `/skills deactivate <name>` unloads one skill. `/skills deactivate-all` unloads all active skills.

`$name` in a message prioritizes the catalog entry for that request. The mention itself leaves activation state unchanged.

Skill files under `references/`, `scripts/`, and `assets/` remain unloaded until requested through `manage_skills`. Resource paths are confined to the activated skill root. Large text resources preview both ends and support continuation in either direction or a direct line or byte read. Text pages return at most 16 KiB. Binary assets use smaller forward base64 pages. Resource contents stay in tool results.

Skill links can point to a specific section, for example `[Setup](references/guide.md#setup)`. In `manage_skills` with `action="read_resource"`, pass `references/guide.md` as `path` and `setup` as `section`, or use the complete link destination as `path`. An exact filename takes precedence when using the complete destination. Keep the same section selection when continuing a read.

The complete instruction document retains a deterministic 64 KiB UTF-8 safety ceiling. Section-level sizes and stable content digests make prompt growth and cache-prefix churn observable. The effective context window is reported alongside context usage when the provider exposes a deployed limit or a ceiling is configured.

A minimal skill needs metadata and a body.

```markdown
---
name: review-changes
description: Review code changes for correctness, regressions, and missing tests.
---

Follow the repository's review workflow and report findings by severity.
```

Successful activation reports `instructions_in_context` and supplies the skill body for the next model turn. Apply that body directly. The `/skills/<name>` root addresses additional resources through the file tools. Shell commands that access a skill use its physical path with the normal read authorization and native restrictions. If a referenced skill is deactivated or replaced before command admission, including while approval is pending, the command does not launch.

Changes to unrelated skills do not invalidate the command. Changes after admission affect future commands. Library callers should use `InstructionsManager.deactivate_skill()` for revocation or reacquire its `skill_manager` property after an instruction refresh because a retained reference may refer to a previous catalog.
