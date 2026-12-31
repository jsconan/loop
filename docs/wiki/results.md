# Bounded evidence and continuations

[Wiki](README.md) · [Files](files.md) · [Jobs](jobs.md) · [Network](network.md)

## Contract

Show both ends of a large eligible result and preserve its earlier request bytes. A continuation adds new evidence. Bind access to the caller, current policy and the exact retained source. A handle selects content but grants no access. Preserve byte coordinates and distinguish skipped content from bytes never captured.

| Condition | Follow-up |
| --- | --- |
| Omitted middle, retained bytes | Seek from either edge or search. Never infer absence from the preview alone. |
| Failed capture | Report the missing data. Paging cannot repair a lost interval. Do not automatically repeat an effect to regenerate output. |
| Saved web metadata without a body | Require a newly authorized fetch. Recheck redirects and current policy. |
| Process-local handle expired | Report unavailability. A surviving session directory cannot resurrect the job. |
| Direct user job | Keep job and output outside the model’s continuation surface. |

## Acceptance

| Scenario | Required observation | Enforcement | Checks |
| --- | --- | --- | --- |
| `results.preview` | Read oversized text with a marker at each edge. Show both markers and retrieve the omitted range without replacing the prior prefix. | [content](../../src/loop/utils/content.py), [file tools](../../src/loop/tools/files.py), [tools models](../../src/loop/tools/models.py), [utils models](../../src/loop/utils/models.py) | [unit · file tools](../../tests/unit/tools/test_files.py "test_read_text_file_previews_both_ends_and_replays_section_ranges"), [unit · content](../../tests/unit/utils/test_content.py) |
| `results.search` | Offer multiple unrelated handles. Resolve shorthand only against an eligible visible offer and reject inaccessible targets. | [retained output](../../src/loop/tooling/retained_output.py), [web](../../src/loop/tools/web.py), [text search](../../src/loop/utils/search.py), [execution service](../../src/loop/execution/facade.py) | [unit · retained output](../../tests/unit/tooling/test_retained_output.py "test_references_select_only_the_latest_visible_search_offer"), [unit · web](../../tests/unit/tools/test_web.py), [unit · text search](../../tests/unit/utils/test_search.py) |
| `results.paging` | Capture separate stdout and stderr. Continue from each cursor independently and distinguish missing capture from a shortened page. | [jobs](../../src/loop/execution/jobs.py), [system](../../src/loop/tools/system.py), [content](../../src/loop/utils/content.py) | [unit · jobs](../../tests/unit/execution/test_jobs.py "test_job_poll_cursors_return_only_new_output_pages"), [unit · system](../../tests/unit/tools/test_system.py), [integration · native streams and resume](../../tests/integration/session/test_scratch.py) |
| `results.cursor` | Round-trip the byte offset for a cached body. Reject a cursor for another handle and a backward cursor on a forward-only reader. | [content](../../src/loop/utils/content.py), [retained output](../../src/loop/tooling/retained_output.py), [web](../../src/loop/tools/web.py) | [unit · content](../../tests/unit/utils/test_content.py "test_content_cursors_are_opaque_handle_bound_offsets"), [unit · retained output](../../tests/unit/tooling/test_retained_output.py), [unit · web](../../tests/unit/tools/test_web.py) |

## Implementation and limits

Saved [attachment snapshots](instructions.md#file-mentions) differ from process-local tool result caches and command spools. A digest on a live file read identifies a revision without retaining that entire file. A serialized result snapshot holds only that tool’s original reply. Storage can fill or disappear and a command may have produced effects before capture failed. Reauthorization does not prove that the body still exists.

## Read bounded text

For a cached artifact, generate a random UUIDv4 as 32 lowercase hexadecimal characters without separators. Parse handles by round-tripping the UUID to this canonical spelling without checking the UUID version. Encode a continuation as compact UTF-8 JSON `[direction,handle,offset]`, URL-safe Base64 without trailing padding. Direction 1 reads forward and 2 backward. Restore padding on decode. Reject malformed triples, booleans in integer fields, unknown directions, noncanonical handles and negative offsets. A forward-only continuation also rejects another handle or the backward direction. The cursor is a locator. It cannot confer current read authority. [Benchmark trials](assessment.md#repeatable-inputs) relabel these references for the model and resolve them before access checks.

Read a known text file by supplying `path`. A relative file name resolves from the workspace. Add `start_line` and `max_lines` for a line range and leave the byte selectors unset.

An unqualified read of a text file or cached artifact larger than 16 KiB previews the beginning and the end within a shared 8 KiB text budget. Both public readers enable this split only with the full 16 KiB byte limit and no line ceiling or byte selector. `read_text_file` accepts a first line of 1 or null for a preview. `read_cached_content` requires no line selector or cursor. A smaller requested limit selects a contiguous page. `content`, `start_byte`, and `end_byte` describe the first range. `tail` describes the final range with its own byte boundaries. Copy the page’s `next_tool_call` to read forward from the prefix or `tail.next_tool_call` to read backward from the suffix. Cached read continuations supply only a `cursor`, which identifies the artifact, byte boundary and direction.

For the file reader’s split preview let `B = min(max_bytes, 8192)` and `T = min(2048, floor(B / 4))`. Split only if the range exceeds `max_bytes` and `T` is positive. Take up to `B − T` bytes from the start without requiring whole lines. Drop an incomplete final character, expanding only if necessary to return the first character. From the end take at most `min(T, B − included_head_bytes)`, aligned inward and shortened to fit that same limit inside an ASCII-escaped JSON string. Omit an empty suffix. Do not redistribute unused tail space. Use original UTF-8 byte offsets, including when escaping shortens a range. For 20,000 ASCII letters under default limits the ranges are `[0, 6144)` and `[17952, 20000)`. The terminal preview shows exact offsets and a [scaled total size](reports.md#display-units). A [mention](instructions.md#file-mentions) has its own budget.

For a known location in an attachment or another cached artifact, pass its `handle` and `start_line` or `start_byte`. Use `end_byte="end"` for a terminal page or an integer exclusive end for an earlier backward page. Explicit byte boundaries must align to UTF-8 characters.

An ordinary range read returns up to 16 KiB of text. Serialization can shorten the page to fit the 20 KiB result envelope. Completed command streams use the same inward continuations and retain their captured bytes separately. Use the stream handle and a literal `query` to find evidence when the position is unknown.

**Oversized file result.** For a successful nonempty text page with matching `read_versions[path]` and `version` and consistent byte bounds, keep the full envelope, including receipts. Add a top-level 32-character cache `handle` and `cached_snapshot_format="serialized_tool_result"` for the original JSON. Binary search lengths from one through the original character count using the lower midpoint. Keep the longest fitting candidate visited, measuring UTF-8 bytes of the complete JSON with literal non-ASCII, a space after commas and colons and standard JSON escaping. If no character fits, use the generic preview.

For each candidate keep a prefix forward or a suffix backward. Set `truncated=true`, `truncation_reason="result_limit"` and `included_bytes` to the retained UTF-8 length. Replace `end_byte` and `next_start_byte` with start plus this length forward, or `start_byte` and `next_end_byte` with end minus this length backward. Remove `next_start_line`. If present, recalculate `end_line` from the starting line, counting LF and any unterminated last line. With `requested_max_bytes`, set `effective_max_bytes` to the retained length. Rebuild `next_tool_call` with exactly two fields, `name="read_text_file"` and an `arguments` object containing `path`, null `start_line`, any section, any prior continuation’s `max_lines` and `max_bytes`, and the new byte selector. Reading the cache returns serialized JSON and cannot extend file observation.

For completed command previews budget 4 KiB per stream measured inside ASCII-escaped JSON strings. If the full capture fits, show it once. Otherwise a complete stream reserves up to 2 KiB for the suffix and gives the rest to the prefix. For a nonzero exit use up to 272 serialized bytes at each edge and consider exact `middle_excerpts`. Incomplete captures show a prefix only. `included_bytes` counts that prefix’s UTF-8 bytes even when other excerpts are present. `truncated` is true if the prefix omits captured bytes or capture is incomplete.

For example, a successful command writing 8,192 double quotes to each stream returns a prefix and suffix of 1,024 quotes each per stream. Each quote costs two bytes inside its JSON string. Each forward cursor starts at byte 1,024, so its continuation includes the displayed suffix. Reconstruct the stream by joining the prefix to the continuation once. A shortened stream alone does not imply a [cached copy of the whole tool result](#streams-and-retained-search).

Consider middle excerpts only for complete streams up to 8 MiB. Sample up to 16 KiB at each edge to identify recurring whitespace-separated field layouts. Require two fixed fields and at least three examples. A varying field needs at least eight bytes, more than letters alone and at least three distinct values. Match its delimiter structure and common prefix and suffix. Scan from the beginning up to 131,072 lines. Keep complete lines wholly between the displayed edges, skipping exact duplicates and already represented layouts. Coalesce adjacent excerpts. Discard the whole selection if the scan cannot cover the gap, encounters a line longer than 2 KiB or exceeds 2 KiB of serialized excerpts. Search can still find text omitted by this heuristic.

A distinct ending can be highlighted with its preceding line when that line supplies distinct context, or with a sampled passage from the same stream that shares a phrase. The combined cue has a 256-byte serialized limit. The model checks the records for a causal link and can search for missing evidence.

## Reload and evidence selection

An ordinary cached read with reloadable web metadata can refetch the original URL under fresh authorization, including all new redirects. The same handle can then identify changed bytes. Searching retained text never refetches. A query starts at zero unless supplied with `start_byte` or a forward cursor, which resumes from its exact offset. A backward cursor supplied with a query identifies the artifact and starts the search at zero. Reject a query with `start_line` or an explicit `end_byte`. A cursor can repeat its own matching byte boundary.

For scratch-scoped artifacts compare the resolved directory, device and inode before and after access. A missing or replaced owner or unavailable body without a reload path yields `content.handle_expired`. Enforce user-only access separately. For retained files require read permission on the recorded sources. For listings require both read and list permission on listing sources. Reject unknown legacy provenance and changes to approved dependencies. Recheck permission before disclosure. Only a read returns a cached read receipt that can contribute to [file observations](files.md#edit-files-while-a-model-is-running).

For a diagnosis, use visible evidence first. If decisive text is hidden, prefer one relevant query over the retained streams before paging, reading unrelated sources or repeating a command. Do not infer the cause from a severity label, stream order or proximity. This is an evaluation goal for a suitable task, not a guarantee of how every model will behave. An applicable skill still takes priority.

## Streams and retained search

Command streams are decoded as UTF-8 with replacement for invalid bytes. Ordinary pipes preserve carriage returns, line feeds and CRLF sequences. [Interactive terminals](jobs.md#interactive-terminals) render controls before spooling. For example, carriage return becomes the three UTF-8 bytes of U+240D, while LF remains one byte. Cursor offsets and byte counts address the rendered stream. `captured_bytes` counts the UTF-8 encoding of the retained decoded text, not the original byte count. `capture_complete` reports whether the complete decoded stream reached its spool, not whether decoding preserved the original bytes. If a stream cannot be drained, its discarded count is unknown and a normally exiting command is reported as unavailable rather than as a complete capture.

Retained partial output remains available. `decoding_loss` is `none` when the complete captured stream contains no replacement character. Otherwise it is `unknown`, because a replacement character may be literal and discarded or undrained output may contain invalid bytes. Preview and continuation limits apply to the decoded text. If the next character exceeds the requested continuation byte limit, the reader returns that complete character and reports the requested and effective limits.

Previously saved results retain their recorded content and metadata. Newline normalization in earlier captures cannot be reversed, and their metadata may not include `decoding_loss`.

Use [job cursors](jobs.md#job-cursors) for polling. For a cached stream, `next_tool_call` continues from its first unread byte. Check the final excerpt before retrieving more detail.

**Oversized command result.** For a result over 20 KiB, try stream trimming only on an envelope without a top-level handle. Use the success `result` or failure `problem.metadata`. Require a sandbox or host boundary, integer or null exit code, and both streams. Verify each prefix begins at zero, byte counts and truncation agree with capture metadata, and any prior handle still authorizes matching bytes and continuation. A stream without a handle must supply all captured bytes.

1. Reserve a top-level handle and `cached_snapshot_format="serialized_tool_result"` for the original JSON. Keep status, any tails and other metadata. Process nonempty prefixes by decreasing byte length of their JSON strings with literal non-ASCII. Break ties with stdout first.
2. Shorten one prefix at a time. Use the [file page search](#read-bounded-text) over zero through one less than the current character count. For each candidate mark the stream truncated, update `included_bytes` and any `end_byte`, and regenerate the forward cursor and next call at the retained UTF-8 length. Reuse its stream handle or allocate one for the original bytes. Measure the entire serialized envelope.
3. Return the longest fitting candidate visited for that stream. If none fits, leave its prefix empty with continuation at zero and try the other stream. For example, when two equally large escaped prefixes each exceed the whole budget, stdout can retain zero bytes while stderr keeps a shortened prefix. Follow each stream’s own continuation to recover omitted bytes. If semantic trimming fails, use the generic preview.

Leave serialized tool results of at most 20 KiB unchanged. Above this limit first try to preserve a verified file page or a command result with valid streams and continuations. Otherwise retain the original serialized output in a process-local artifact. Start the generic preview with 4 KiB of original UTF-8 at each edge, dropping incomplete characters and halving both allowances until the serialized preview fits. Report the gap as `omitted_bytes` and mark `truncation_reason` as `tool_result_limit`. This preview need not have an `ok` field. Read the omitted range with the supplied `next_tool_call`. Cached and live command pages account for JSON escaping and return a cursor on the same artifact or job when there is more to read.

Use `search_retained_output` with a case-sensitive `query` to search the current execution's offered streams. The model definition exposes only `query`. Loop saves the proposal unchanged and binds the exact retained artifacts separately for dispatch and recovery. A combined offer searches both streams in one call. Direct dispatch can also supply a canonical artifact handle. Artifacts with file or listing dependencies yield `content.output_required` here. For older output or file snapshots use the exact handle and `query` with `read_cached_content`. With its default `case="smart"`, lowercase queries match regardless of capitalization. Use `case="sensitive"` to match capitalization exactly or `case="insensitive"` to ignore it for any query. Search offsets still refer to the original bytes.

Search terms contain 1–256 characters without a line feed. Return up to 20 matching excerpts, fewer if `max_lines` is lower, or up to ten per stream for a pair. Search has its own budget independent of the requested page size. Preserve original byte offsets and add up to two neighboring lines on either side as space allows. An untruncated output search with at most one literal excerpt can include labeled related matches from the query, its single hit or, for a combined search with no hits in that stream, the stream ending. Literal and related scans share 64 MiB and one 30-second deadline. Divide the byte allowances between streams for a combined lookup. Report `scan_limit`, `time_limit` or `result_limit` for a truncated scan. Search continuations retain the literal query, case and exact next offset. The result ceiling includes the escaped query and matching excerpts.

Work backward in the prepared request through at most one user message. Use only the latest eligible tool result. A newer unrelated result blocks an older offer. Within the unanswered request, skip confirmed activation receipts from registered skill tools and work deferred by that activation. Require unambiguous JSON, an explicit search offer and matching visible handles. A single default offer or a pair of offered streams supplies the query-only target. After a reply to a completed lookup, keep its named `result` selector without an implicit default. A named combined lookup must agree with its producing call’s exact targets. Unresolved shorthand yields `content.search_target_required`. The search adds evidence and continuations to the conversation. Command streams remain private to direct user commands when captured there.

## Request guidance

These are the dynamic tool blocks in the [instruction budget](instructions.md#instruction-budget). Emit a block only for an offered tool with the relevant evidence. Keep its static [definition and guidance](tools.md#model-definitions) separate.

For `read_text_file`, require a final unattached user message immediately following an assistant message with a tool result earlier in the preceding user turn. Stop looking back at the previous user. Use the following text.

```text
For a file read in the current request, use the exact path the user supplied. Resolve relative paths from the workspace. An earlier tool's locations apply to its artifacts explicitly requested in this message.
```

For `read_cached_content`, use this text when the final user message contains at least one split reference.

```text
The current request includes an immutable file snapshot. Answer from its labeled ranges when they show the requested passage. For a passage omitted from the snapshot at an unknown position, call read_cached_content with its handle and a distinctive literal query. Omit the edge cursors so the search starts at byte zero. A live file tool sees the current workspace version.
```

For `search_retained_output` require an unanswered offer under the [evidence rules](#streams-and-retained-search). A search result takes precedence over all preview phases. For other offers classify a distinct closing line with context first, then one sharing a sampled stream, then any other distinct closing line. Otherwise choose by presence of middle excerpts.

| Evidence | Literal guidance |
| --- | --- |
| No sampled streams or distinct closing line | For a request to explain the recorded outcome, read the shown tail and middle excerpts before choosing a tool. Answer directly if a displayed record links the failed action to a specific cause. If the excerpts only show what failed or give the exit status, call search_retained_output once with a literal phrase naming the affected action in the closing record. Give the cause supported by the evidence, its consequence and the recorded exit status. Activate an applicable unloaded skill before evidence work. |
| Middle excerpts, without a distinct closing line or with one in a sampled stream | Focus the diagnosis on the action that stopped. Include only records that state its cause or its outcome. When the supplied passages give both, answer directly. Search only for a specific missing fact the user needs. When the records answer the question, use their linked cause and outcome and give the recorded exit status if known. Follow any applicable loaded skill. Reply without a lookup when the requested evidence is already visible. |
| Closing line supplies a preceding line or middle excerpt | Read the two passages in distinct_closing_line together. They are records from the same stream. A cause-only answer is complete when these passages provide the condition and its outcome. When the records answer the question, use their linked cause and outcome and give the recorded exit status if known. Follow any applicable loaded skill. Reply without a lookup when the requested evidence is already visible. |
| Other distinct closing line | For a cause-only question, look up the isolated closing record before diagnosing it. After any applicable skill activation, send one search_retained_output call with only query, copied from distinct_closing_line.text. Send this call by itself and wait for the result before opening any source or taking another action. Answer immediately only when a displayed record itself states what prevented the action in distinct_closing_line.text. |
| The producing call was a retained search | Check both the exact matches and related_matches in the latest search result. Read to the end of a matched record to capture the outcome after the matched phrase. Keep the original quantities when quoting the condition. When the records answer the question, use their linked cause and outcome and give the recorded exit status if known. Follow any applicable loaded skill. Reply without a lookup when the requested evidence is already visible. |

For the middle phase, take only the closing line’s stream when identified, otherwise all sampled streams. For the search phase take streams with matches. If any qualify, prepend the corresponding sentence group below with one separating space. Substitute `{passages}` with the per-stream phrase in stdout then stderr order, joined by ` and `. For middle excerpts the phrase is `{stream}.middle_excerpts with {stream}.tail`. For matches use `{stream}.matches and {stream}.related_matches`.

```text
Read {passages} together first. When distinct_closing_line is supplied, its text is the closing outcome to compare with the middle excerpt.
```

```text
The lookup located the affected records in {passages}. For a diagnosis that these records answer, use their linked condition and outcome in the final reply.
```
