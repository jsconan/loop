# Loop

Loop is an experimental Python application for working with a local or remote OpenAI-compatible model in a terminal. Ask a question, attach project files, review tool requests and redirect a running task. Return to the same conversation later.

## Start here

Use Python 3.14 or newer, `uv` and a running model server that supports Responses or Chat Completions.

**Before you run `loop`, check where it will connect.** Loop can request the model list with your credentials before you type anything. The defaults are `http://localhost:8000/v1` and model `nvidia/Qwen3.6-35B-A3B-NVFP4`. For a different server or model, set `BASE_URL` and `LOOP_MODEL` in your shell. [Check your settings and credentials](docs/user/README.md#install-and-connect) if the project supplies a `.env` or `.loop/config.toml`.

In the directory where you want to work, install Loop and start a conversation.

```sh
uv tool install git+https://github.com/jsconan/loop.git
loop
```

At `You:`, try `Explain what a working directory is in one sentence.` Use `/help` to explore commands and `/exit` to leave. Next time, just run `loop`.

**Optional installation check.** This prints the installation status and exits without opening a conversation.

```sh
loop status
```

Follow [the first-session guide](docs/user/README.md) to attach a file, resume a conversation or set up sandboxed commands on macOS or Linux.

| I want to…                                   | Start with                                               |
| -------------------------------------------- | -------------------------------------------------------- |
| Control a conversation or reopen work        | [Commands and sessions](docs/user/commands.md)           |
| Configure the application or authorize tools | [Settings and access](docs/user/settings.md)             |
| Add guidance, skills or Python tools         | [Extending Loop](docs/user/extensions.md)                |
| Diagnose a problem or remove data            | [Troubleshooting](docs/user/troubleshooting.md)          |
| Understand or rebuild a capability           | [Engineering wiki](docs/wiki/README.md)                  |
| Work on the checkout                         | [Development and verification](docs/wiki/development.md) |
