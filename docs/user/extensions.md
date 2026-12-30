# Extending Loop

[User guide](README.md) · [Settings and access](settings.md)

## Supply project guidance

Put local instructions in `AGENTS.md`. Loop checks the directories from the Git root to the active instruction directory. Outside Git it checks only that directory. Reading a nested project file can bring more specific instructions into scope while the command working directory stays put. Link supporting material by heading, for example `[Build](docs/guide.md#build)`, so the agent can read it on demand.

Type `@README.md` to attach a visible file, or `@README.md#start-here` for a section headed `Start here`. Use `@"design notes.md"` for spaces or when a missing path should produce an error. An unmatched bare name can remain ordinary text. Check pasted examples before sending. A Markdown link or even a marker inside a code block can attach content. A file or directory listing snapshot can occupy up to 10 MiB. For `#section` the whole source must fit in 1 MiB. Request a fresh read if the file changes later. [What gets attached](../wiki/instructions.md#mention-files-and-skills)

If your provider rejects a text attachment, try `/config set backend.file_input_mode text scope=session` before the first prompt of a fresh conversation. Binary mentions must fit in 4 KiB and require support for the [format sent to the model](../wiki/providers.md#attachment-projection). Text mode can still send binary media.

Create `.agents/skills/review-changes/SKILL.md` at the project root before starting Loop. For a personal skill shared across projects, use `~/.agents/skills/review-changes/SKILL.md`.

```markdown
---
name: review-changes
description: Review code changes for correctness, regressions, and missing tests.
---

Follow the repository's review workflow and report findings by severity.
```

Use `/skills` to check discovery. The nearest project definition wins a name collision. Check which definition is active after a move or resume. An old activation cannot transfer to a different file of the same name. `$review-changes` prioritizes the catalog entry for that request. `/use review-changes` explicitly activates it. Use `/skills deactivate review-changes` or `/skills deactivate-all` to unload instructions. A skill cannot grant tool permissions. [Discovery and resource rules](../wiki/instructions.md)

## Python interfaces

The terminal application has its own environment. To import `loop` from Python, start in an empty directory outside your projects and create a separate environment. Use the same directory for the example files below. Project instructions and files you reference in a conversation can reach the model.

```sh
uv venv --python 3.14
uv pip install git+https://github.com/jsconan/loop.git
```

For an offline first example, skip to [saving a session](#use-sessions-from-python) or [calling a tool](#declare-a-tool). Each runs on its own.

## Configure the backend from Python

For the three examples that contact a server, save this file as **`demo_backend.py`**. Set the URL and model here to match your server. These scripts pass settings directly to the constructor. The placeholder key works only if your server accepts it. For an authenticated service, import `os` and use `api_key=os.environ["OPENAI_API_KEY"]` after checking the destination.

```python
from loop import OpenAIBackend


def make_backend() -> OpenAIBackend:
    return OpenAIBackend(
        base_url="http://localhost:8000/v1",
        api_key="local-api-key",
        default_model="nvidia/Qwen3.6-35B-A3B-NVFP4",
    )
```

## Use the backend directly

Save as **`ask.py`** beside `demo_backend.py` and run `.venv/bin/python ask.py`. Expect the model’s answer on the terminal. The collector handles a final answer even when there were no text deltas.

```python
from contextlib import closing

from demo_backend import make_backend
from loop import ResponseCollector

with closing(make_backend()) as backend:
    collector = ResponseCollector()
    for event in backend.get_response(input="Why is the sky blue?"):
        collector.add(event)
    print(collector.finish().answer)
```

## Asynchronous requests

Save as **`stream.py`** and run `.venv/bin/python stream.py`. This sends the built-in tool definitions to the server. A bare backend returns proposed calls without running them, so the printed items can contain a tool call and no answer text. Close the stream and client on their owning event loop. [Response collection](../wiki/generation.md#input-presentation-and-response-collection)

```python
import asyncio
from contextlib import aclosing, closing

from demo_backend import make_backend
from loop import ResponseCollector, create_default_tool_registry


async def main() -> None:
    backend = make_backend()
    try:
        with closing(create_default_tool_registry()) as tools:
            events = backend.get_response_async(
                input="What time is it in UTC?",
                stream=True,
                tools=tools.definitions(),
            )
            collector = ResponseCollector()
            async with aclosing(events):
                async for event in events:
                    collector.add(event)
            print(collector.finish().items)
    finally:
        await backend.close_async()


asyncio.run(main())
```

## Use sessions from Python

Save as **`sessions.py`** and run `.venv/bin/python sessions.py`. This offline example saves a message to a disposable database, then loads it by session ID. Use an application-owned directory and stable workspace identity for real sessions.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from loop import Message, Session, SQLiteSessionStore

with TemporaryDirectory() as folder:
    store = SQLiteSessionStore(Path(folder) / "sessions.db", workspace_id="demo")
    original = Session(workspace_id="demo")
    original.add_message(Message(role="user", content="Hello"))
    store.save(original)
    restored = store.load(original.id)
    print(restored.messages[0].content)
```

Expect `Hello`. The temporary directory is removed at block exit. To resume in the [chat below](#responsive-conversation-execution), give `SessionManager` a persistent `session_store=store` and the matching `workspace_id`. Pass the saved ID as `session=` to `Loop.create_default` alongside that manager.

## Responsive conversation execution

Save as **`conversation.py`** beside `demo_backend.py` and run `.venv/bin/python conversation.py`. This starts an in-memory chat with a local greeting command. The factory can contact the provider for model metadata at startup. `Loop.create_default` starts with an empty tool registry unless you supply `tool_registry=`.

```python
import asyncio
from contextlib import AsyncExitStack

from demo_backend import make_backend
from loop import (
    CommandContext,
    ConsoleInteraction,
    Loop,
    SessionController,
    SessionManager,
    command,
)
from loop.conversation import ConversationCommands, ConversationRecoveryCommands


@command
def greet(context: CommandContext, name: str = "world") -> None:
    """Greet a person locally."""
    context.interaction.info(f"Hello, {name}!")


async def main() -> None:
    async with AsyncExitStack() as stack:
        backend = make_backend()
        stack.push_async_callback(backend.close_async)
        controller = SessionController(ConsoleInteraction())
        sessions = SessionManager(interaction=controller.interaction)
        conversation = Loop.create_default(
            backend,
            interaction=controller.interaction,
            run_control=controller.control,
            session_manager=sessions,
        )
        stack.callback(conversation.tool_registry.close)
        stack.callback(conversation.command_manager.close)
        controller.bind_session_manager(sessions)
        conversation.register_command_provider(ConversationCommands(controller))
        conversation.register_command_provider(ConversationRecoveryCommands(conversation))
        conversation.command_manager.register(greet)
        controller.bind_command_manager(conversation.command_manager)

        async def receive_messages(receive):
            await conversation.run_async(input_source=receive)

        await controller.run_async(receive_messages, route_idle_commands=True)


asyncio.run(main())
```

Use `/help` to see available commands and `/exit` to leave. The controller and conversation share one session manager and one run control so input, interruption and recovery reach the same run. Bind them before starting the controller. Each controller runs once. Wait for execution to settle before closing the services. Inside an existing event loop, use `await main()` in place of `asyncio.run(main())`. [Interactive controls and recovery](../wiki/conversation.md)

## Add a user command

Try `/greet "Ada Lovelace"` at the idle prompt in `conversation.py`. Expect `Hello, Ada Lovelace!` without a model request for the greeting. To add your own command, decorate a function with `@command` and register it on `conversation.command_manager` before starting the controller, as shown for `greet`. The decorator alone adds nothing to a running application. [Registration and arguments](../wiki/commands.md#registration-and-arguments)

## Declare a tool

Save as **`tool.py`** and run `.venv/bin/python tool.py`. Loop supplies `ToolContext` when dispatching a call. The model sees only the ordinary arguments.

```python
from loop import ToolContext, ToolRegistry, tool


@tool
def describe_tool(context: ToolContext, value: str) -> str:
    """Return a value labeled with its registered tool name."""
    return f"{context.tool_name} ({context.call_id}): {value}"


registry = ToolRegistry([describe_tool])
try:
    print(registry.call("describe_tool", '{"value":"hello"}', call_id="example"))
finally:
    registry.close()
```

Expect a JSON success result containing `describe_tool (example): hello`. To offer just this tool in a conversation, pass a fresh `tool_registry=ToolRegistry([describe_tool])` to the factory. For the bundled tools use `create_default_tool_registry()`, which also selects a command backend. Only register trusted code. A tool with side effects needs declared actions and an operation planner. [Tool interfaces](../wiki/tools.md#preflight-and-planning) covers registration, authorization and cancellation. [Shared values and paths](../wiki/values.md) describes the synchronized Python value APIs.
