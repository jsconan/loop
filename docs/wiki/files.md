# Files, search and mutation

[Wiki](README.md) · [Permissions](permissions.md) · [Instructions](instructions.md) · [Results](results.md) · [Scope](scope.md)

## Contract

Distinguish a snapshot the model actually saw from the bytes currently at a path. Preserve the immutable source identity through preparation. Recheck live authority, type, path and version at mutation. An agent’s stale edit must return to the model for consideration against new evidence. This protects concurrent edits even when an allow rule exists.

| Operation | Observable rule |
| --- | --- |
| List and search | Respect discovery filters, root policy, ordering, binary exclusions, byte and match limits. Fallback shares the original deadline. |
| Read | Return bounded UTF-8 data with identity and continuation information. An explicit fresh read consults current bytes. |
| Write or edit | Authorize prerequisite reads and the exact effect. Replace exact text. Refuse absent or ambiguous matches unless the requested replacement mode permits them. Show a bounded diff for reviewed changes. |
| Delete | Check the selected file, link or subtree, including descendants. Refuse the bound session scratch root, a protected workspace root or a recursive removal containing either. |
| Reconsider | A trusted absence observation permits a later turn to reconsider creation. Never silently convert replacement into creation or discard a concurrent change. |

## Acceptance

| Scenario | Required observation | Enforcement | Checks |
| --- | --- | --- | --- |
| `files.create` | Create a new path in an existing writable parent. If another writer claims the name before publication, preserve its bytes. If a previously seen file disappeared, require reconsideration. | [file tools](../../src/loop/tools/files.py), [file observations](../../src/loop/tooling/file_observations.py), [filesystem helpers](../../src/loop/utils/files.py) | [unit · filesystem helpers](../../tests/unit/utils/test_files.py "test_create_binary_file_never_replaces_an_existing_destination"), [unit · file tools](../../tests/unit/tools/test_files.py), [unit · file observations](../../tests/unit/tooling/test_file_observations.py) |
| `files.edit` | Change bytes between model read and edit. Refuse a stale mutation even when permission would allow the path. | [file observations](../../src/loop/tooling/file_observations.py), [file tools](../../src/loop/tools/files.py), [text](../../src/loop/utils/text.py), [registry](../../src/loop/tooling/tool_registry.py), [filesystem helpers](../../src/loop/utils/files.py) | [unit · file observations](../../tests/unit/tooling/test_file_observations.py "test_changes_outside_a_partial_read_invalidate_an_exact_edit"), [unit · file tools](../../tests/unit/tools/test_files.py), [unit · text](../../tests/unit/utils/test_text.py), [unit · registry](../../tests/unit/tooling/test_tool_registry.py), [unit · filesystem helpers](../../tests/unit/utils/test_files.py) |
| `files.delete` | Include a denied descendant in a proposed tree removal. Preserve the protected target. | [file tools](../../src/loop/tools/files.py), [protection](../../src/loop/permissions/protection.py), [permission decisions](../../src/loop/permissions/manager.py), [file observations](../../src/loop/tooling/file_observations.py) | [unit · file tools](../../tests/unit/tools/test_files.py "test_recursive_delete_rejects_workspace_root_containing_protected_git"), [integration · direct file boundaries](../../tests/integration/permissions/test_direct_file_boundaries.py), [unit · file observations](../../tests/unit/tooling/test_file_observations.py) |
| `files.search` | Use eligible native search and portable fallback on Unicode, binary and ignored inputs. Compare matches, truncation and order under the same budget. Refuse uncertain native authority without a second execution. | [text search](../../src/loop/utils/search.py), [file tools](../../src/loop/tools/files.py), [helper selection](../../src/loop/execution/facade.py), [Linux](../../src/loop/execution/sandbox/linux/backend.py), [macOS](../../src/loop/execution/sandbox/macos/backend.py) | [unit · text search](../../tests/unit/utils/test_search.py "test_search_skips_binary_content_from_bound_descriptors"), [unit · Linux search](../../tests/unit/execution/sandbox/linux/test_backend.py), [integration · Linux receiver](../../tests/integration/linux/test_installed_execution.py), [integration · macOS search](../../tests/integration/macos/test_search.py), [integration · text search](../../tests/integration/utils/test_search.py) |
| `files.search-scratch` | Search multiple files with different Linux worker and receiver temporary roots. Require native completion and cleanup. Reject a change to the directory mode during transfer. | [Linux search](../../src/loop/execution/sandbox/linux/backend.py), [request validation](../../src/loop/execution/sandbox/contracts.py) | [unit · request binding](../../tests/unit/execution/sandbox/linux/test_backend.py "test_search_binds_restricted_scratch_across_temporary_roots"), [integration · private worker](../../tests/integration/linux/test_installed_execution.py "test_native_search_with_private_worker_tmpdir") |
| `files.paths` | Change workspace roots and resolve a stored logical path. Reject an escaping session prefix and respect inherited ignore rules without exposing physical paths. | [path](../../src/loop/utils/path.py), [virtual path](../../src/loop/utils/virtual_path.py), [handlers](../../src/loop/mentions/handlers.py) | [unit · path](../../tests/unit/utils/test_path.py "test_iter_visible_paths_loads_rules_between_project_root_and_folder"), [unit · virtual path](../../tests/unit/utils/test_virtual_path.py), [unit · handlers](../../tests/unit/mentions/test_handlers.py) |
| `files.anchors` | Reject empty and absent anchors. Require an unambiguous exact match or explicit replacement of all matches. Preserve original bytes on failure. | [file tools](../../src/loop/tools/files.py), [file observations](../../src/loop/tooling/file_observations.py) | [unit · file tools](../../tests/unit/tools/test_files.py "test_edit_text_file_rejects_invalid_or_ambiguous_replacements"), [unit · file observations](../../tests/unit/tooling/test_file_observations.py) |

## Implementation and limits

Observations cover saved model-visible sources. They cannot detect an unsaved editor buffer or mediate arbitrary writes inside a shell. The live checkout can still change after admission. The native backend has separate scope and identity checks. An ignore pattern is a discovery filter.

## Edit files while a model is running

To follow a local Markdown link, pass its destination such as `guide.md#setup` as `path` to `read_text_file` and leave `section` empty or use JSON `null`. Both file and skill reads also treat `"none"` and `"null"` as unset `section` values regardless of case. Address headings with those names through the link destination or a percent-encoded explicit fragment such as `%6Eull`. An existing literal filename takes precedence and needs its own read authorization.

If Loop can establish literal absence beside the linked document, a read root and grant that cover only the document suffice. Loop decodes percent escapes in relative and absolute link paths and stops an exact-root probe at the first differing directory entry. If that entry exists, use the decoded document filename as `path` and the heading as `section` to resolve the ambiguity explicitly. Section lookup supports GitHub-style anchors for document headings, including Setext headings and numbered duplicates, in UTF-8 documents up to 1 MiB.

The result uses the original file's byte offsets, line numbers, and version. Continuations stay inside the section. Use a whole-file or line-range read for larger documents.

Agent replacements, edits and regular-file deletions are checked against the source versions supplied in that model request. If you save different bytes while the model is generating, Loop refuses the stale mutation before requesting approval for the change. Prerequisite inspection can itself require permission. The tool result tells the model to reread the current file, reconsider its proposed edit and preserve the intervening changes. When a read is authorized, the earlier view is complete and the current text fits an untruncated read matching the planned digest, the warning includes a bounded diff. Changes elsewhere in the same file also invalidate an edit whose exact match remains unchanged. Snapshot checks precede exact-match validation, so removed or duplicated edit anchors still produce stale-context guidance.

`read_text_file` returns a bounded text range and the SHA-256 identity of the complete source, including for empty files. Line reads automatically expand their requested byte limit to include the first line when it fits the application limit. Longer lines return a bounded fragment that continues at `next_start_byte`. Results report requested and effective limits when they differ. When serialized text exceeds the result limit, Loop delivers a smaller file page with a byte continuation and caches the complete original serialized result.

The top-level handle and `cached_snapshot_format` identify that snapshot. For `serialized_tool_result` the cached bytes encode the complete result envelope. Reading more JSON by that handle does not add original file coverage. The delivered page inside the bounded envelope can count with its source version and read receipt. To extend coverage, follow the file page continuation, or read a matching file reference with its own handle receipt. Do not mix JSON offsets with file byte offsets. Capturing the source identity scans the whole file with bounded memory. Exact edits require their matched text to have been supplied to the model. Whole-file replacements and `replace_all` require complete visible coverage. Consecutive or overlapping pages of the same version can provide it. Overlapping bytes must agree, and complete assembled content must match its source digest.

A first `write_text_file` may propose an unseen, absent target without a preceding missing-file read. Authorize inspection, establish absence, bind the existing parent by device and inode, authorize creation and publish exclusively. An existing unseen file requires a read. A previously observed absence followed by an existing file is stale. An interrupted generation with missing observation history cannot use the unseen-path rule to bypass recovery.

Inconsistent snapshot bytes require a new read. Search results provide discovery information and require a file read before mutation. If a previously observed file is deleted during generation, a stale write cannot recreate it. The rejected write carries a trusted absence receipt, allowing the model to reconsider creation in its next request without a separate missing-file read. An explicit `read_text_file` absence report provides the same observation.

Neither report authorizes another write in the original generation. Reconsidered creation still requires normal authorization and exclusively creates the file, preserving any competing recreation.

User-attached file snapshots and their cached continuations use their existing immutable versions. Reading an old cached snapshot does not refresh it from disk. A live section read contributes ranges against the whole-file digest. A section attachment has only a fragment digest and establishes existence without adding whole-file revision coverage. Reused whole-file references can inherit previously visible ranges with the same digest. The backend prepares file-bearing context before snapshot observation, preserving canonical stored history. Redacted ranges and redacted or native-byte references retain their revision and existence without contributing source-text bytes. A newer opaque reference invalidates coverage from an older revision.

For a digest-bound existing file, check these conditions in order. A previous absence gives `filesystem.stale_context`. No visible ranges gives `filesystem.unread_file`. A changed digest gives `filesystem.stale_context`. Insufficient coverage for replacement or `replace_all` gives `filesystem.incomplete_read`. An exact edit whose anchor is absent from every merged visible range gives `filesystem.unread_content`. Regular-file deletion requires some verified coverage of the same version. Link and directory deletions rely on separate object checks below.

A read performed in the same batch as an edit becomes usable only after its result is supplied in another model request. Match live read receipts by path and `sha256:` version in `read_versions`. A cached read needs a null receipt for its handle and a matching retained reference. Accept absence only from an explicitly failed `filesystem.path_missing` or `filesystem.stale_context` result with a null path receipt.

Successful model writes and nonrecursive deletions advance the known state immediately through `file_versions`, with null indicating removal. An edit also records its source version. Update previously visible ranges and shift subsequent offsets by the change in UTF-8 length. If retained ranges no longer match that source, reconstructed complete bytes disagree with the committed digest or historical mutation arguments were redacted, retain the committed revision and require a new read. Redaction of unrelated diagnostic metadata does not invalidate unchanged source content.

Interrupted tool batches recover the latest matching generation view and replay completed mutations without accepting same-batch reads. Missing or inconsistent recovery history requires a new generation before file mutations, including creation. Recovery rejects ambiguous call IDs, duplicate results, and results without a matching call within one response. It never replays mutations from a later response into an older pending request. Context replay consumes at most one result per recorded call, while allowing later calls to reuse provider identifiers.

Observations are reconstructed separately for each request and session. Compacted summaries and legacy results without verified read receipts require another read.

These checks apply to agent file tools. Direct user commands and standalone registry calls without model observations retain their existing authorization behavior. Arbitrary shell commands write directly to the workspace and do not provide file snapshot checks. Only saved disk content is observed. Unsaved editor buffers and semantic dependencies in other files are outside this protection.

## Diff and fallback rules

An edit first authorizes inspection, captures the regular file and runs the [agent observation checks](#edit-files-while-a-model-is-running). Only then decode UTF-8 and validate the replacement against the complete file. With an absent nonempty anchor and a current full read, an agent receives `filesystem.unread_content` even though no further range can supply the anchor. With a partial read and `replace_all=true`, `filesystem.incomplete_read` wins first. A direct invocation without model observations can instead reach `filesystem.content_not_found`. A stale visible revision takes precedence over all three.

Reject an empty `old_content` with `filesystem.empty_match`. Count literal, case-sensitive, non-overlapping matches left to right. Return `filesystem.content_not_found` for zero, `filesystem.content_ambiguous` for multiple unless `replace_all` is true, then `filesystem.no_content_change` if the replacement equals the anchor. An empty replacement deletes the matched text. Replacing `aa` in `aaa` with `X` yields `Xa`. Replacing it in `aaaa` needs `replace_all` and yields `XX`. [Fresh review](permissions.md#boundaries) still applies.

**Line endings affect edits.** Match and write text without newline conversion. The anchor `old\n` does not match `old\r\n`. The review diff uses Python `splitlines()` on each side, discarding line terminators. Replacing `old\r\n` with `old\n` or removing a final newline can therefore display `No content changes.` despite changing the bytes and digest. Check the actual strings before approval.

Use a unified diff with `a/<path>` and `b/<path>` headers. Budget 2,000 characters and 20 lines including headers and notices, excluding the summary of additions, deletions and changed hunks. Start with three context lines. Include leading complete hunks, reserving room for `... (N changed hunk(s) omitted; preview limit reached)` when necessary. Reduce context by one down to zero only when no complete hunk fits. Count hunks at the chosen context size.

If none fits, use the original grouping with three context lines. Show the first deletion and first addition where present, then distinct remaining changed lines in encounter order. After reserving headers, descriptor and notice, divide the remaining character budget across remaining lines. Clip long lines with `… (N chars omitted)` where possible, falling back to the sign and ellipsis. Stop when fewer than two characters per line remain. Drop trailing lines starting with the notice if necessary. The two headers are the minimum.

Count omitted changes including repeated lines, and report how many hunks follow the first. For example, replacing 30 identical `old` lines with 30 identical `new` lines in `a` produces this preview, including the summary and headers.

```text
30 addition(s), 30 deletion(s), 1 changed hunk(s)
--- a/a
+++ b/a
... (change excerpt; not a complete unified diff)
-old
+new
... (58 changed line(s) and 0 later hunk(s) omitted; preview limit reached)
```

Resolve the parent without following the final link. Writing and editing require an ordinary file for replacement. Bind the inspected file’s device, inode, change time, link count, mode and digest and the parent’s device and inode. Recheck policy readiness and hard boundaries for prerequisites and the mutation. Stage UTF-8 in the selected directory. For replacement reopen without following the leaf, recheck identity and digest, preserve permission bits and replace the selected name atomically. Other hardlink names keep their old data. The final comparison and replacement are separate operations. Another process can still race them. For creation publish without replacing an existing entry.

### Deletion

Authorize target inspection first. A regular file needs an authorized digest read. A symbolic link is removed as a link. For a tree authorize listing, walk top-down in sorted directory then file order without following links and include ignored entries. Bind each relative name, kind, device, inode, size, modification and change times, link count and mode. Authorize regular-file reads before adding their digests. Reject metadata drift while building the manifest. Request [fresh review](permissions.md#boundaries) for the resulting deletion.

Recheck the parent and compare the complete manifest before removal. Delete only approved entries in reverse order through parent descriptors. Recheck device, inode and mode at each name and the open regular file’s change time and link count. After unlinking an approved hardlink, record the remaining inode state for the next alias. A changed tree before execution cancels the operation. Later failure can leave partial removal. There is no tree-wide transaction or per-descendant model read receipt.

## Search files

`search_text` searches folder contents or selected files. It supports smart-case literal matching, regular expressions, case control, and Git-style globs. Context includes nonmatching lines within the requested distance of each match, up to 20 lines on either side. The result byte budget counts the JSON representation of matches and each returned context line, including escaped characters. Matches take priority when the budget is limited. Folder searches honor ignore rules, skip binary files and symbolic links, and return paths relative to the selected folder.

On the native path, a literal search can finish without launching a helper. Require at most one batch of candidates, exactly one searchable file after binary exclusion and an ASCII query without NUL or LF. The first descriptor read must contain the entire file, at most 1,000 ASCII bytes without a carriage return. Match that snapshot in process without reopening the path. A final LF is optional. For example, selecting a small matching file alongside a skipped binary can still use this path.

Otherwise consider the first `rg` on the client’s `PATH`. A regex always bypasses the small literal optimization. Require an available backend with a read-only argument runner. Resolve the executable strictly, require a single link and check it against that backend’s system read roots. Outside those roots require a recognized installation with at least one runtime root, all managed. An untrusted selection does not authorize trying it on the host. A failure to establish the system root authority is an error.

- **macOS** recognizes managed package roots under `/opt/homebrew/Cellar` and `/usr/local/Cellar` with a regular single-link `INSTALL_RECEIPT.json` outside protected private paths. Copy the checked helper into a private workspace and pass the authorized open descriptors to it under the read-only profile.
- **Linux** also requires a managed executable parent in the initial host user namespace. Check the canonical directory and its ancestry for root ownership and reject set-ID bits or group or other write access. Require distinct descriptors numbered 3–4,096 for single-link regular files and a matching final sequence of `/dev/fd/N` arguments. Copy each file from offset zero in chunks of at most 65,536 bytes into a fresh private directory under the caller’s temporary root. Check device, inode, size and nanosecond modification and change times across the copy.

For each Linux batch, [bind the private directory](isolation.md#request-dictionary) as both `scratch_root` and `TMPDIR` so the receiver can verify it independently of its own temporary root. Keep `scratch_data=false`, `network=false` and the write roots empty. Use the read-only `selected` subdirectory as workspace and working directory. Reopen the copies there without following links and bind them to the selected descriptor numbers before executing ripgrep. Remove the batch directory on exit.

The bounded Python matcher can reuse a pending batch after rechecking read authority when the helper is unavailable. On Linux this includes ineligible descriptors, unavailable execution, unsupported execution without possible effects and completed helper exits 126 or 127. Refuse an inconsistent snapshot, an invalid or stale native result or an unsupported result with possible effects. Invalid or stale Linux search authority produces `filesystem.search_failed` without retrying the search. Do not retry a timeout or cancellation.

Ripgrep exits 0 and 1 are ordinary outcomes. A remaining nonzero exit in regex mode produces `filesystem.invalid_search_pattern`. A Python-valid lookbehind or backreference can therefore fail with ripgrep. At the tool boundary a missing-file exception maps to `filesystem.search_unavailable` and other unclassified search errors to `filesystem.search_failed`.

Resolve each selected path strictly, deduplicate, sort by path and refuse escapes from the selected root. Start the matcher deadline after this selection. Process native candidates in batches of 200. The native path probes the first 8 KiB for NUL. The portable matcher probes 8,192 decoded characters with replacement for invalid UTF-8. Skip inputs with a NUL in that probe. Portable matching applies a timeout of at most 100 ms per line within the shared deadline. Skip an overlong line when a 1,002-character read exceeds 1,000 characters without ending in LF, clear its neighboring context and mark the result truncated.

Report one result per matching line, at the first match’s one-based character column. Apply count and serialized-byte cutoffs as matches arrive. Allow 1–1,000 results and 1–16,384 bytes. Sort retained native rows by relative path, line and column. Native output can arrive out of path order, so a truncated subset need not equal the first matching paths in a full sorted result.

On a late search fallback preserve one regex dialect for the operation. Reuse compatible literal results while retaining original order, binary exclusion and limits. Charge each occurrence of an overlapping context line to the byte budget even when its size or presentation is reused.

After a late fallback, revisit completed files in selection order, then the open batch and the remainder. Reuse earlier matches and context only for ASCII literals without NUL or line feed and complete ASCII files up to 1,000 bytes without carriage returns. Recheck read authority, canonical path and unchanged device, inode, mode, link count, size, change time and modification time. Reinsert those matches in line and column order under the shared budget. Search nonreusable inputs again. This includes all earlier regex inputs so the result uses one dialect. Patterns are limited to 1,000 characters, and both matchers share the same 30-second search budget. Long lines and results can be truncated. A change to native authority during a native search fails that search.

The optional `tools` extra installs ripgrep in the workspace virtual environment for shell commands. That workspace-writable binary is not trusted as a helper for public search.

## Direct file boundaries

Direct file tools apply Loop's hard resource policy before opening host files or mutating them. `list_folder` defaults to immediate entries. Select `files`, `folders` or `all` and sort results by relative path. A link can appear under its target type without recursion through the link. Both listing and search accept up to 20 Git-style `include` globs, evaluated after discovery relative to the chosen folder or a single search file’s parent. Empty lists impose no filter.

Reject an ignored listing or search root with `filesystem.path_ignored`, including an explicitly named ignored search file. A known ignored path remains eligible for an authorized explicit read or mutation. In the workspace, environment-value files and trusted private designations stay inaccessible through file tools and cached continuations. The workspace root’s own `.gitignore` and `.agentignore` are protected against mutation. See [scratch exceptions and protected names](permissions.md#boundaries).

Public environment templates remain accessible unless designated private. See [resource boundaries](permissions.md#boundaries) for classification and alias limits. Text reads report source size, range, and truncation. Use `next_tool_call` from a truncated result to select the correct line or byte range. Results larger than 20 KiB are stored outside conversation history and returned as a preview with a `read_cached_content` handle. Cached file results recheck the current policy for their original sources.

Cached directory listings and directory mentions also recheck listing permission for the original names and their resolved targets before returning omitted content.

### Ignore precedence

For discovery, evaluate each component from the workspace with rules accumulated through its parent. Treat directory paths as ending in `/`. Always skip directories `.git` and `.loop`. Match Git-style patterns relative to the rule file’s directory. Within each family the last matching decision wins, including `!` negation. An explicit `.agentignore` decision wins over any `.gitignore` decision. A nonmatch leaves the earlier decision intact. Prune ignored parents before reading their children’s rules.

For example, `!notes.txt` in `.agentignore` can restore a file hidden by `*.txt` in `.gitignore`, but no child rule can rescue an already pruned directory. This is a discovery filter. See [explicit access and disclosure](privacy.md#implementation-and-limits).

`list_folder` and `search_text` apply ignore rules from the active workspace through the selected path. Check supporting ignore files under independent read authority and skip a source that is unavailable under policy. Filter discovered entries under listing authority for `list_folder` and read authority for `search_text`. An ignored directory stays out of discovery even when it contains a nested Git checkout.

## Prepared sources

Backends expose `prepare_context` so generation and file observations share the same prepared source text. The default preserves context items. Adapters that transform source text must preserve immutable source metadata and mark transformed reference or read-result payloads with `payload_redacted` and transformed tool arguments with `arguments_redacted`. These flags are transient. Canonical session history remains unchanged. Interrupted-batch recovery prepares only the preceding generation context and replays completed own mutations using their original arguments.
