# loop

`loop` is a small, experimental Python conversation loop for learning about agentic loops with local or remote OpenAI-compatible servers. It keeps conversation history, supports streaming and asynchronous requests, and lets models call a few local tools.

The project defaults to a local server at `http://localhost:8000/v1` running `nvidia/Qwen3.6-35B-A3B-NVFP4`.

## Features

- Interactive, multi-turn conversations
- Responsive terminal input with queued follow-ups, active-run steering and interruption, and separate approval replies
- Agent-scoped instructions, tools, permissions, and bounded model/tool execution
- Live terminal indicator and lasting completion status for model requests and tools
- Streaming response and reasoning output
- Synchronous and asynchronous backend access
- Automatic use of Responses or Chat Completions with function calling and structured output
- A decorator-based registry for synchronous and asynchronous Python tools
- Built-in tools for filesystem access, shell commands, and the current date and time
- Native command confinement and separate [direct-host authorization](docs/permissions.md#direct-host-authorization), disabled by default and requiring a trusted setting plus exact consent
- Confirmation for file writes, destructive workspace commands, Git changes, and commands that expand the default workspace sandbox
- File edits checked against the source snapshots supplied to the model, with reread warnings when files change during generation
- Native commands and direct file tools deny environment-value files and trusted private designations while allowing public environment templates; cached file continuations recheck current policy
- Hierarchical project instructions from `AGENTS.md` files
- Progressive discovery and activation of Agent Skills from `SKILL.md` files

## Requirements

- Python 3.14 or later
- An OpenAI-compatible server that implements Responses or Chat Completions
- [`uv`](https://docs.astral.sh/uv/) (recommended), or another Python package manager

## Installation

To install the CLI in an isolated environment, use your preferred Python tool installer. For example, with `pipx`:

```bash
pipx install --python python3.14 git+https://github.com/jsconan/loop.git
```

Or with `uv`:

```bash
uv tool install git+https://github.com/jsconan/loop.git
```

The installation provides the `loop` command.

For development, clone the repository and install its dependencies:

```bash
git clone https://github.com/jsconan/loop.git
cd loop
uv sync
```

To install optional ripgrep for shell commands, include the `tools` extra:

```bash
uv sync --extra tools
```

Run `loop install` to initialize Loop's settings and set up its native sandbox. On Linux this can request administrator authentication in a real terminal. macOS uses the built-in Seatbelt sandbox. Run `loop status` for installation and storage information, or `loop doctor` to check configuration, permissions, native sandbox, and the configured backend. See [application maintenance](docs/using-loop.md#application-maintenance) for cleanup, reset, uninstall, and reviewed macOS scratch recovery.

Start your OpenAI-compatible server before running the examples. By default, `loop` uses the following base URL.

```text
http://localhost:8000/v1
```

If the server requires authentication, set its API key:

```bash
export OPENAI_API_KEY="your-api-key"
```

For local servers that do not require authentication, no environment variable is needed; the OpenAI backend supplies a placeholder key.

## Run Loop

Run Loop with your configured server.

```bash
uv run loop
```

If installed as a `uv` tool, run `loop` from any directory. Use `/stop` to settle an active run while keeping the conversation available, and send a message to resume with new instructions or use `/continue` to resume it. Use `/exit` or `/quit` to leave the application.

## Guides

- [Use the interactive app and Python backend](docs/using-loop.md)
- [Configure Loop](docs/configuration.md)
- [Review tool permissions](docs/permissions.md)
- [Use built-in tools and the command sandbox](docs/tools.md)
- [Use value holders from Python](docs/library.md)
- [Develop and test Loop](docs/development.md)

Ask Loop to run the tests from the project directory. It follows the project’s instructions and presents the command, its write scope and any declared additional access for approval. Commands use private scratch for writes by default. The owner can enable ordinary checkout writes or request specific output paths. Saved verification commands retain their declared scope. Supported macOS and Linux sandboxes provide private process synchronization by default. Host account lookup is a separate capability. [Saved verification tasks](docs/tools.md#saved-verification-tasks) · [Command permissions](docs/permissions.md#optional-sandbox-capabilities).
