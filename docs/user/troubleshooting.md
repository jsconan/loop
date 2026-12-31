# Troubleshooting

[User guide](README.md) · [Settings and access](settings.md)

If your shell can’t find `loop`, check the [installer and executable directory](README.md#install-and-connect). To open a conversation, run `loop`.

For diagnostics in a terminal, use `loop status` and `loop doctor --offline`. At `You:`, use `/app dirs`, `/app status` and `/app doctor offline=true`. Omit the offline option when ready to contact your configured endpoint. Storage totals use decimal units in the terminal. Use `loop status --json` for exact allocated byte counts.

Compare `/app dirs` with `loop status --json` before repairing anything. Host commands can select different directories when `LOOP_CONFIG_HOME`, `LOOP_DATA_HOME` or `LOOP_STATE_HOME` comes only from `.env`. Export matching paths in your shell and recheck.

| Symptom | What to check | Before retrying |
| --- | --- | --- |
| No model or a rejected request | Verify the full base URL and [how you supplied the key](settings.md#supply-an-api-key). Use `/models`, then `/model <id>` and `/check`. | Try a short, harmless question. A successful model lookup alone cannot confirm generation or storage behavior. |
| Context limit reached | Try `/compact` while idle or select a larger model. | Use `/continue` to keep the request. Avoid repeating a tool with an unknown outcome. [Recovery](../wiki/context.md) |
| A setting appears to revert | Compare `/config get <path>` with scoped values and the launch environment. | Reload clears temporary choices and retries unapplied changes. Restart for new environment values. |
| Startup reports an invalid setting | Repair the named source and retry, or select temporary defaults. | Check the default endpoint before sending data. Reset archives a verified invalid file. [Recovery choices](../wiki/configuration.md#edit-settings-while-loop-is-running) |
| File changed during generation | Review the new bytes and the proposed diff. | Request a fresh read and a revised edit. Rewinding a conversation cannot restore a file. |
| Linux search reports “Native search authority changed or is invalid” | Check `/sandbox status details=true`. Loop stops the search if it cannot verify the sandbox request. A custom temporary directory is supported. | Resolve any reported sandbox issue before retrying. For a [benchmark](../wiki/assessment.md#trial-execution), inspect the first `search_text` result before interpreting the score. |
| A command appears stuck | Check `/status` and any pending prompt. At idle use `/call inspect_command_jobs`, then `/call poll_command_job handle=<handle>` in the same session. | A wait can expire while the job continues. To request cancellation use `/call cancel_command_job handle=<handle>`. Confirm settlement and check effects before retrying. Handles expire. An agent cannot inspect a job you started directly. [Job lifetime](../wiki/jobs.md) |
| Interrupted tool has an unknown outcome | Check `/session` and inspect the affected files or service for changes. | Repeating the operation may duplicate an effect. Give new instructions if you want to proceed differently. [Recovery decisions](../wiki/sessions.md#replay-rules) |
| Sandbox unavailable | Retry in a regular terminal if you’re already inside another sandbox. On Linux use `/sandbox status details=true`. | Review any proposed repair with `/app doctor offline=true fix=true`. For `loop doctor --offline --fix` in a terminal, exit all your Loop instances first, including other profiles. Host commands require separate authorization. [Native prerequisites](../wiki/isolation.md#manage-the-linux-sandbox) |
| Linux refresh stopped after removal | Check `/sandbox status`. If the installation is absent, use `/sandbox install` in the interactive app and review the setup. | Refresh has separate removal and installation prompts. Wait for other users’ jobs to finish before removal. After replacement, resolve executables again if a previous grant no longer works. [Manage the sandbox](../wiki/isolation.md#manage-the-linux-sandbox) |
| Policy cannot load | Check the indicated file, workspace identity and any backup. | Repair and reload. An administrator must repair mandatory policy. [Recovery options](../wiki/permissions.md#policy-storage-and-recovery) |
| An empty checkout shows previous sessions | Check `/app dirs` and the registered workspace before using tools. | Startup can reuse a previous identity at the same active path. For unrelated work, start in a fresh, unregistered location and verify the selection. [Workspace identity](../wiki/workspace.md#catalog-resolution) |
| Saved work appears missing | Verify `/app dirs` and `/sessions` in the correct workspace. A new empty session may still be unsaved. | Preserve unsupported snapshots unchanged. [Supported data](../wiki/sessions.md#implementation-and-limits) |

## Gather diagnostics

Use `/app audit decisions.jsonl decision=deny` to investigate refusals in the active workspace. For operational errors, `/app logs errors.jsonl severity=ERROR` includes **all workspaces** by default. Add `workspace_id=<id>` to limit the export. **Inspect exports before sharing.** Even a denied operation can leave file changes or command arguments in the audit. Review the [filters and output](../wiki/reports.md#operational-exports) and [disclosure limits](../wiki/privacy.md#implementation-and-limits).

## Preserve work before upgrading

Save needed working files before moving, rekeying or cleaning a workspace. For example, if a command wrote `"$LOOP_OUTPUT_DIR/report.txt"`, look for `scratch.output_path` in its result. In the original session, ask Loop to copy `report.txt` from that directory to an unused path you control. Check the source, approve only the intended write and verify the copy before cleanup. Keep sensitive output out of shared projects.

Record the workspace and profile paths, then close Loop and back up the checkout including `.loop`, the configuration, data and state directories and any needed scratch files. A transcript or archive alone cannot restore the application. Use the original installer, for example `uv tool upgrade loop` or `pipx upgrade loop`. Check `loop status`, `loop doctor --offline` and the workspace identity before continuing. If a snapshot is unsupported, keep the original and a backup intact. Avoid a reset or cleanup while investigating.

## Review cleanup

Exit other Loop sessions first. In your terminal, check `loop status --json` and preview the operation you want. Review the paths and back up needed files before confirming anything.

| Goal | Preview | Effect if approved |
| --- | --- | --- |
| Restore workspace defaults | `loop reset --dry-run` | `loop reset` clears workspace settings and policy. It keeps sessions, working files and saved checks unless you add `--purge`. |
| Remove workspace data | `loop clean --dry-run` | `loop clean` also removes saved sessions, workspace registrations and verified scratch files in scope. |
| Remove the application | `loop uninstall --dry-run` | `loop uninstall` can remove shared native setup. Use `loop uninstall --keep-sandbox` to leave it in place. Stored data remains unless you add `--purge`. |

To finish uninstalling, remove the executable with the installer you used, either `uv tool uninstall loop` or `pipx uninstall loop`.

[Maintenance commands, exit codes and scratch recovery](../wiki/maintenance.md#application-maintenance) · [Usage and audit](../wiki/reports.md)
