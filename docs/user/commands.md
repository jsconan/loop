# Commands and sessions

[User guide](README.md) · [Settings and access](settings.md) · [Troubleshooting](troubleshooting.md)

Type `/help` at `You:` to see available commands. Replace values such as `<id>` with the actual ID, without the brackets. At an idle prompt, Tab completes commands and arguments. Use shell-like quotes for spaces. You can mix positional values and `name=value`. At the ordinary command prompt, unknown commands stay local. The examples use the default `/` marker. The [command reference](../wiki/commands.md#interactive-registry) lists arguments in order.

Use `/stop` to end the current run while keeping Loop open. At the ordinary `You:` prompt, Ctrl+C or end-of-file asks Loop to close. In an edit draft, Ctrl+C cancels the edit. At a tool review, use **N** or Ctrl+C to decline. During an active run, unmatched input at that review can go to the agent as a correction, even a number or command such as `/status`. `/respond` cannot bypass a scoped review, a masked question or a reserved terminal.

## While Loop works

| Intent | Input | What happens |
| --- | --- | --- |
| See progress | `/status` | Show activity and queue depth. A finished operation leaves its duration and any known failure. |
| Ask next | `/queue Check the examples` | Wait for the current work. Ordinary input queues by default. |
| Change direction | `/steer Skip the examples` | Request interruption and put the correction ahead of queued questions. Recalling it cannot undo the interruption. |
| Change priority | `/queue` or `/steer` | Reclassify the newest still-waiting message. With text, either command sends a message even if its first word starts with `/`. Use quotes to preserve spaces. |
| Revise | `/edit` | Open the latest waiting or started message. The original stays active until you press Enter. Ctrl+C cancels the draft. |
| Withdraw | `/recall` | Remove the newest waiting message or rewind a started one. The text returns to the ordinary prompt after settlement. To leave it withdrawn, clear the line and type `/status`. **Ctrl+C here closes Loop.** |
| Answer a question | Use the prompt that opens automatically | At a tool permission prompt a choice selects that option. Other nonblank text redirects the run without granting permission. `/respond <answer>` works only for pending questions that accept a direct reply. |
| Park temporarily | `/pause` | Keep the active run in memory at a safe boundary. |
| Stop for later | `/stop` | Settle the run and leave a recovery point. A [job with its own handle](troubleshooting.md) can keep running. |
| Cancel the run | `/interrupt` | Request cancellation. Already accepted follow-ups can resume the conversation. |
| Continue | `/continue` or `/retry` | Resume paused or incomplete work. Use `/retry` after declining a retry. New ordinary text incorporates a change before recovery. |
| Leave | `/exit`, `/quit` or `q` | Close the application. |

Up and Down recall input. Saved user messages return on resume. Commands stay in the current conversation’s editor history only. If the queue is full, wait or recall a message and resubmit. Recalling or replacing a started message removes that message and later conversation turns. **External effects survive.** The original input can survive in a ZIP’s event history or in a session name derived from that input. See [control and recovery](../wiki/conversation.md).

For plain text that changes direction after the current operation finishes, set `/config set conversation.input_mode steer scope=session` while idle. Switch back with `/config set conversation.input_mode queue scope=session`. During a pause, ordinary text resumes with your correction. To use an idle command such as export, use `/stop` and wait for settlement first.

## Models and context

- `/models` lists available models. `/check` checks the current selection. `/model` shows it. `/model <id>` changes it and tries to save the model and reasoning preference for the workspace. A different `LOOP_MODEL` keeps the change local to the conversation.
- Loop warns when it discovers that the selected model's effective context window is below 65,536 tokens (64K). You can continue using it. A configured ceiling can lower the effective window. [Selection rules](../wiki/providers.md#model-and-effort-commands)
- `/reasoning`, `/effort` and `/thinking` show the preference. Use Tab to find supported values. `/reasoning default` lets the provider choose. `/model <id> <effort>` selects both. [Selection rules](../wiki/providers.md#model-and-effort-commands)
- `/compact` requests a smaller model window while idle. After the rebuild, Loop displays the estimated context size and elapsed time. Your saved transcript remains available. A summary can miss details. Reattach important facts when needed. [Window limits](../wiki/context.md)
- `/usage last` shows the latest completed run and measured request. Try `/usage session <id>`, `/usage overall` or `/usage all`. Long times use minutes or larger units, and large token counts use suffixes such as `k` for thousands. A tilde marks an estimate. [Metric definitions](../wiki/reports.md)

## Save and reopen

Loop saves conversations automatically. `/new` starts an empty conversation. It won’t appear in `/sessions` until there’s work to save.

1. Use `/session` to see the current ID and any recovery required. Give it a name with `/rename "Design review"`.
2. Enter `/new`, then `/sessions` to list saved conversations in the active workspace.
3. Enter `/resume <id>` with the exact ID of a saved conversation. Tab excludes the current one. If switching is refused, check for an [active command job](troubleshooting.md) and wait for it to settle.

`/sessions show`, `/session rename "Design review"` and `/sessions resume <id>` are longer forms. Omit the name when renaming the current conversation to request a generated title. Use `/sessions rename <id> <name>` to rename another saved conversation.

## Export a conversation

Choose one command. The first two save the current conversation as Markdown. The third produces a ZIP archive. The last exports another saved conversation.

```text
/session export notes.md
/export destination=copy.md
/export format=archive
/sessions export <id> saved.md
```

The first positional argument of `/export` is a session ID. To give a filename for the current conversation, use `destination=` or `/session export`. Enter cancels a collision. You can also replace, save a numbered copy or choose another path. The default is Markdown in the process working directory. `format=archive` selects ZIP regardless of filename. A ZIP can include captured file bytes, provider state, proposed edits and even recalled messages. Loop cannot import it. Save needed files separately. Inspect reports for private content before sharing. [Formats and locations](../wiki/reports.md#session-destinations-and-contents)

## Other commands

| Task | Where to go |
| --- | --- |
| Inspect or change settings, policy or workspace | [`/config`, `/permissions`, `/workspace`](settings.md) |
| Run a registered operation or a saved check | [`/tools`, `/call`, `/verify`](settings.md#review-an-operation) |
| Load instructions | [`/skills` and `/use`](extensions.md) |
| Inspect installation and repair problems | [`/app` and Linux `/sandbox`](troubleshooting.md) |
| Compare models | [Run a benchmark](#run-a-benchmark) |

## Run a benchmark

This optional assessment sends real requests to your model and runs native commands in disposable copies of bundled projects. It can incur provider charges. To try one pass without saving a report, run this in your terminal.

```sh
loop benchmark --repeats 1 --no-export
```

To compare models without changing the conversation’s selection, enter `/benchmark model=<id> repeats=3 format=json` at an idle prompt for each model. Replace `<id>` with a model ID from `/models`. Keep the fixture version, settings and machine the same.

In a terminal, `loop benchmark --details --format json` uses your configured model. Check that the configured model matches the one you want to test. Repeats use stable attachment and command references. The JSON report retains original receipts. Keep it private when [comparing requests and tool calls](../wiki/assessment.md#comparing-requests). [Benchmark options and scoring](../wiki/assessment.md#model-benchmark)

Loop immediately shows and requests the exact ID you pass with `model=` or `--model`, including an ID picked with Tab. With no override, Loop uses your current selection when several models are listed. If your saved model is absent and the provider lists just one model, Loop uses it for this run. The score and automatic export filename use the model ID from completed responses when they identify a single model. Use `--output PATH` or `output=PATH` to choose an exact filename. [Benchmark report naming](../wiki/assessment.md#model-benchmark)
