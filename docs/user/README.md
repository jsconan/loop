# Your first session

Ask Loop about a file, check the answer and reopen the conversation. These examples use a POSIX shell. Run shell commands in your terminal and type slash commands at Loop’s `You:` prompt.

## Install and connect

Use Python 3.14 or newer and pick **one** installer. Already installed Loop? [Choose a server](#choose-a-server).

**Using `uv`**

```sh
uv tool install git+https://github.com/jsconan/loop.git
```

**Using `pipx`**

```sh
pipx install --python python3.14 git+https://github.com/jsconan/loop.git
```

If your shell can’t find `loop`, follow the installer’s instructions to add its executable directory to `PATH` and open a new terminal.

### Choose a server

Use a running OpenAI-compatible server that supports Responses or Chat Completions. Loop defaults to `http://localhost:8000/v1` and `nvidia/Qwen3.6-35B-A3B-NVFP4`. For another deployment, export `BASE_URL` with the full API path (often ending in `/v1`) and `LOOP_MODEL` with an available model ID. Supply `OPENAI_API_KEY` through the environment if required. Leave it unset for a local server that accepts a placeholder.

**Check the destination before starting.** Loop can send an authenticated model list request at startup. Review your [user settings](settings.md), any workspace `.loop/config.toml` and the nearest `.env` in the launch directory or its parents. Exported values take precedence over dotenv entries. Check the URL, headers and credentials together. A blank base URL can select the SDK endpoint. A custom endpoint can apply its own [storage defaults](../wiki/providers.md#openai-compatible-endpoints).

## Start a chat

Use a fresh directory with one harmless file. Check that the file was created successfully and keep the path printed by `pwd` so you can return to it later.

```sh
demo=$(mktemp -d) && cd "$demo" && printf '%s\n' 'Pickup: Gate B' > pickup.txt
pwd -P
```

Once you’re in that directory, start Loop.

```sh
loop
```

Loop creates missing settings on first use. To inspect settings before the first provider request, start with `LOOP_STARTUP_DIAGNOSTICS=false loop` instead. This skips the startup probe for that launch. Local sandbox checks and requests you initiate can still run.

## Read, redirect and resume

1. At `You:`, enter `/model` to see your selection. Use `/config get backend.base_url` to check the destination. For supervised work, verify that `/config get app.yolo` and `/config get app.allow_direct_host_execution` both show `No`. If a setting is unexpected, use `/exit` and [correct it](settings.md) before proceeding.
2. Ask `Which pickup gate is listed in @pickup.txt?` Look for the attachment notice and **Gate B** in the answer. The file can reach the provider. If the model is unavailable, use `/models` and `/check`. [Choosing a replacement](commands.md#models-and-context) can save a preference for this workspace.
3. During a long answer, try `/steer Reply with just the gate.` If Loop asks to run a tool, review the operation and paths. Choose **N** to deny an unwanted request.
4. Once idle, enter `/session` and note the saved session ID. Enter `/new`, then `/resume` followed by a space and that ID. Tab helps find it. The messages return. Past approvals in the transcript grant no access, but [temporary rules](settings.md#review-an-operation) can still apply.
5. Use `/exit` to leave. To return later, run `loop` in the same directory and use `/sessions` to find your conversation. A temporary directory can be cleaned up by your system.

When Loop compacts the conversation automatically or you run `/compact`, the completion line shows the estimated context size and how long the rebuild took. [Models and context commands](commands.md#models-and-context)

## Work in a project

Start `loop` in the directory where you want to work. A Git working tree shares a workspace. Outside Git, the launch directory selects the workspace. Check `/app dirs` to see the active paths.

For sandboxed commands, run `loop install` in your terminal and review the setup proposal. Linux may require administrator authentication in a real terminal. macOS uses Seatbelt. To initialize settings only, use `loop install --skip-sandbox`. For an optional installation report use `loop status`. `loop doctor --offline` can report missing native setup even when chat works.

## Find a task

- [Commands and sessions](commands.md) covers controls, models, export, usage and assessment.
- [Settings and access](settings.md) covers scope, confidential files, shell access and saved checks.
- [Extending Loop](extensions.md) covers project guidance, skills and Python entry points.
- [Troubleshooting](troubleshooting.md) covers recovery, interrupted tools and cleanup.

For precise defaults, safety boundaries or behavior under failure, open the relevant [engineering contract](../wiki/README.md).
