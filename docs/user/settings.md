# Settings and access

[User guide](README.md) · [Commands](commands.md) · [Troubleshooting](troubleshooting.md)

## Choose where a change applies

Run `/app dirs` to find your profile and workspace. The user file is `config.toml` in the application configuration directory. An optional `.loop/config.toml` overrides it for the workspace. Keep profile directories outside your project.

To try a change without saving it, enter these commands one at a time at `You:`. The first shows the effective value and its source. The second turns off streaming. The last lets you check the result.

```text
/config get app.stream
/config set app.stream false scope=session
/config get app.stream
```

To return to the built-in default, use `/config reset app.stream scope=session` and confirm with `y`. To restore your saved and environment settings instead, use `/config reload`. **Reload clears all temporary settings**, including changes to approval preferences. Recheck `/config get app.yolo` before continuing.

Use `/config get app.stream scope=workspace` to see only the saved workspace value. To make a change persistent, choose `scope=workspace` for this project or `scope=user` for your profile when setting the value.

### Which value wins?

For ordinary settings, the last applicable layer wins. Loop reads built-in defaults, user settings, workspace settings, environment and session overrides in that order. A saved edit can also create a temporary override to take effect now. Temporary settings survive `/new` in the same workspace.

Restart to pick up changes to your shell environment or `.env`. `DEFAULT_MODEL` sets the backend fallback. `LOOP_MODEL` selects the application model. Check `/model` for the conversation’s own selection. A manual selection normally saves a workspace preference. If `LOOP_MODEL` specifies another model, the selection stays with this conversation. [Model and reasoning preferences](../wiki/providers.md#model-and-effort-commands)

During a run you can inspect public values and [change selected settings](../wiki/configuration.md#active-run-fields). Wait until idle to reload, reset, enter a secret or change other settings. Check the update message for when a setting takes effect. For example, command timing changes wait for a new model window.

### Reset a setting

A session reset applies defaults. A workspace reset removes overrides and inherits values. A user reset saves defaults. Choosing a scope in the reset menu confirms it. If you type the scope in the command, Loop asks for confirmation separately. Be careful with `/config reset` without a field, which affects the entire selected scope. Trusted execution settings default to session for both set and reset. For example, `/config reset app.yolo` turns it off immediately without a question. Use `scope=session` for a confirmation. A saved user value can still return on reload or workspace change.

### Supply an API key

Check the [destination](README.md#choose-a-server) first. Use `OPENAI_API_KEY` from a trusted environment. Keep keys out of project files, shell history and chat.

To change the key inside Loop, enter `/config secret backend.api_key` at `You:`. Wait for `Enter backend.api_key:`, type or paste the key and press Enter. **The input stays blank**, even on limited terminals. Press Ctrl+C at the key prompt to cancel. Choose **S** at the scope prompt to keep the key out of saved settings files. A saved key is plain text in the selected file.

If Loop cannot disable terminal echo, use `OPENAI_API_KEY` from a trusted environment. Never type a key at the ordinary chat prompt. [Secret input](../wiki/conversation.md#secret-input)

[All settings and defaults](../wiki/configuration.md#see-all-settings) · [Environment overrides](../wiki/configuration.md#environment-variables) · [Endpoint options](../wiki/providers.md#openai-compatible-endpoints)

## Review an operation

Use `/tools` for available tools. Try `/call get_current_datetime timezone=UTC` to see a direct result. **Treat a direct call as authorization.** An ordinary tool can change files without the prompts you see for agent requests.

Both `/call` and `/tools call` reserve `name` for the tool itself. Use a positional value for a tool’s own name argument, such as `/call activate_skill review-changes` after [creating the example skill](extensions.md#supply-project-guidance). Use `/call` if an argument is named `action`. [Direct call boundaries](../wiki/commands.md#direct-tools)

For a project task, describe the outcome and the files Loop may change. Supervised defaults ask about shell execution and file changes. Inspect the working directory, writable paths and network scope. At a tool or sandbox review, choose **N** to deny or **Y** to allow once. Use **F** for full scope and **R** to return. Blank input asks again. At an active review, typing a number instead of a listed shortcut can send that number as a correction to the agent. A shell can change real files even inside a sandbox.

When offered, **S** remembers a rule for this running workspace, **W** saves a workspace rule and **U** saves a user rule. `/new` and `/resume` can leave temporary rules active. A rule still needs a matching request. Use `/permissions reset session` to clear all temporary permission overrides.

Check line endings separately when they matter. A replacement that only changes CRLF to LF can show `No content changes.` in the review and still change the saved bytes.

### Inspect or revoke an approval

Find the approval ID in the relevant list. Replace `<scope>` with `session`, `workspace` or `user` as appropriate.

- `/permissions show effective` explains active limits. A saved grant can outlive a refused operation. For example, a connection can time out while Loop is saving your choice. If the job is still running, a client timeout alone does not rule out an upstream request. [Check the saved rule and possible effects](../wiki/network.md#live-review-races) before retrying. List sandbox rules with `/permissions sandbox list` and revoke one with `/permissions sandbox remove <scope> <id>`. [Rules and revocation](../wiki/permissions.md#review-and-revoke-approvals)
- `/permissions host list` shows session retry approvals. Revoke one with `/permissions host remove <id>`. Inspect trusted commands separately with `/permissions host trusted` and revoke with `/permissions host untrust <scope> <id>`. Even workspace trust can be stored in user policy and survive a workspace policy reset. [Host matching](../wiki/scope.md)

### Run a project check

- Ask for a read-only checkout when running checks. Inspect the requested writes. An ordinary shell command can request the whole checkout. Private scratch remains writable. A command may need explicit output paths for caches. If a running job returns a handle, poll that job before starting another. [Command scopes](../wiki/scope.md#ordinary-command-writes)
- If your project already has an executable `scripts/check`, review the script, then save it with `/verify save checks './scripts/check'`. Confirm its name with `/verify list`. When you’re ready to execute it, use `/verify run checks`. Saving a check grants no approval. Look for `Project files are read-only.` in the review and check any added write access. [Saved checks](../wiki/jobs.md#saved-verification-tasks)
- Ask Loop to run the integration tests from a terminal with the required host facilities. Loop tries the sandbox first. If it finds an eligible sandbox failure, it normally asks whether to run the same command on the host, including in YOLO. Keep waiting on the same job if Loop hands off a long command. The approval can appear while Loop polls that job. Review the command, working directory and reason before choosing **Y** to allow it once. It runs with your account’s authority and inherits restrictions from the terminal that launched Loop. [Host fallback](../wiki/scope.md#harness-owned-host-fallback)

To disable the harness fallback for this session, enter `/config set app.allow_direct_host_fallback false`. For automatic approval of eligible fallbacks, leave fallback enabled, enable YOLO and enter `/config set app.yolo_auto_approve_host_fallback true`. A qualifying retry runs with your account’s host authority and may repeat the sandbox attempt’s effects. Use `/config reset app.yolo_auto_approve_host_fallback` to restore one-time approval for the session. [Trusted configuration](../wiki/configuration.md#command-and-execution-settings)

## Protect private material

An ignored file can still reach a remote model through an authorized explicit read. A name suggested by Tab can also be denied when opened. To protect a file or directory in this workspace, follow these steps before opening it.

1. Use `/permissions show workspace` and find **Policy file**.
2. In that YAML file, add the exact absolute path to the `hard_denied_paths` list under `limits`. Preserve existing entries. See the [policy example](../wiki/permissions.md#policy-shape).
3. Enter `/permissions reload`, then `/permissions show effective` to verify the restriction.

These restrictions cannot retract data already sent or confine an unrestricted host command. [Private designations and hard limits](../wiki/permissions.md#boundaries)

Credential recognition is imperfect. Input, attachments and results can reach the provider, including during counting. Session data, traces, permission audits and reports can contain sensitive text. [Disclosure rules](../wiki/privacy.md)

## Move between workspaces

`/workspace` shows the current workspace. Use `/workspace list` to find registered locations and `/workspace rename "Design project"` to name the active one. Use `/workspace attach <path>` to register a directory. To associate a moved project with a known workspace, add its ID after the path and review the confirmation. Use `/workspace switch <id-or-path>` to activate it.

**Switching clears temporary settings and session approvals.** Even if Loop rebuilds the previous workspace after a failed switch, a saved user setting such as YOLO can become active again. Check `/config get app.yolo`, `/permissions show effective` and `/app dirs` before working.

`/workspace rekey <path>` assigns a fresh identity to a copy. `/workspace forget <id-or-path>` deactivates the location while keeping stored data. [Workspace storage](../wiki/workspace.md)

After a move or copy, review absolute paths in settings and policy, especially hard denials. Verify the limits apply to the new location before opening sensitive files. Rekeying can copy a saved conversation while leaving its temporary files with the original workspace. If you need those files, reopen the original session and [save them separately](troubleshooting.md#preserve-work-before-upgrading) before continuing in the copy.
