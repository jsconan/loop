"""Inspect recognizable shell effects without treating source inspection as enforcement."""

from __future__ import annotations

import re
import shlex
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import islice, pairwise
from pathlib import Path
from typing import NamedTuple

from .models import CommandFinding, CommandReviewStatus

type CommandMatcher = Callable[[list[str]], CommandFinding | None]

_SHELL_TOKEN = re.compile(
    r"(?P<operator>&>>|<<-|>>|>\||<>|>&|<&|&>|<<|&&|\|\||[;&|()<>\n])"
    r"|(?P<word>(?:[^\s;&|()<>'\"\\]+|'[^']*'|\"(?:\\.|[^\"\\])*\"|\\[\s\S])+)",
)
_SCRATCH_REDIRECTION = re.compile(
    r'(?P<quote>"?)\$(?:TMPDIR|LOOP_OUTPUT_DIR|\{TMPDIR\}|\{LOOP_OUTPUT_DIR\})'
    r"/[A-Za-z0-9._/-]+(?P=quote)",
)
_BOUND_PATH_ARGUMENT = re.compile(
    r'(?P<quote>"?)\$(?:WORKSPACE_ROOT|TMPDIR|LOOP_OUTPUT_DIR|'
    r"\{(?:WORKSPACE_ROOT|TMPDIR|LOOP_OUTPUT_DIR)\})(?:/[A-Za-z0-9._/-]+)?(?P=quote)",
)
_READ_ONLY_BUILTINS = frozenset({":", "[", "cd", "echo", "false", "printf", "pwd", "test", "true"})
_COMMAND_LOOKUPS = frozenset({("command", "-v"), ("command", "-V")})
_ASSIGNMENT_PREFIX = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
_SIMPLE_COMMAND_SEPARATORS = frozenset({";", "&&", "||", "|", "\n"})
_MAX_COMMAND_WRAPPERS = 128


@dataclass(frozen=True)
class ShellToken:
    """Retain one shell word or operator and its location in the original source.

    Args:
        value (str): Decoded word or literal operator.
        raw (str): Exact source spelling, including quotes and escapes.
        operator (bool): Whether the token is a shell operator.
        start (int): Inclusive source character offset.
        end (int): Exclusive source character offset.
    """

    value: str
    raw: str
    operator: bool
    start: int
    end: int


def shell_tokens(source: str) -> list[ShellToken]:
    """Tokenize shell words without mistaking quoted punctuation for operators.

    Args:
        source (str): Shell source to inspect without executing it.

    Returns:
        list[ShellToken]: Ordered tokens with their decoded and original spellings.

    Raises:
        ValueError: Source contains an unsupported or incomplete shell word.
    """
    tokens = []
    position = 0
    while position < len(source):
        if source[position] in " \t\r":
            position += 1
            continue
        if source.startswith("\\\n", position):
            position += 2
            continue
        if source[position] == "#":
            position = source.find("\n", position)
            if position == -1:
                break
            continue
        match = _SHELL_TOKEN.match(source, position)
        if match is None:
            raise ValueError("Unsupported or incomplete shell word.")
        raw = match.group()
        operator = match.lastgroup == "operator"
        value = raw if operator else shlex.split(raw.replace("\\\n", ""), comments=False)[0]
        tokens.append(ShellToken(value, raw, operator, position, match.end()))
        position = match.end()
    return tokens


def literal_shell_word(raw: str) -> bool:
    """Identify a quoted or escaped shell word with no runtime expansion.

    Args:
        raw (str): Original word spelling as returned by ``shell_tokens``.

    Returns:
        bool: Whether the entire word is a literal without shell expansion.
    """
    quote = None
    index = 0
    while index < len(raw):
        char = raw[index]
        if quote == "'":
            if char == "'":
                quote = None
        elif char == "\\":
            if quote == '"' and raw[index + 1] not in '\\"\n':
                return False
            index += 1
        elif quote == '"':
            if char == '"':
                quote = None
            elif char in "$`":
                return False
        elif char in "'\"":
            quote = char
        elif char in "$`*?[{}" or (index == 0 and char == "~"):
            return False
        index += 1
    return True


def _path_mutating_expansion(raw: str) -> bool:
    """Detect unescaped shell expansions that can assign PATH before a command runs."""
    if "$" not in raw:
        return False
    quote = None
    index = 0
    while index < len(raw):
        char = raw[index]
        if quote == "'":
            if char == "'":
                quote = None
        elif char == "\\" and (quote is None or raw[index + 1] in '$`"\\\n'):
            index += 1
        elif char == '"':
            quote = None if quote == '"' else '"'
        elif char == "'" and quote is None:
            quote = "'"
        elif char == "$":
            if raw.startswith(("${PATH=", "${PATH:="), index):
                return True
            if raw.startswith("$((", index):
                end = raw.find("))", index + 3)
                if end < 0:
                    return True
                expression = raw[index + 3 : end]
                expression = re.sub(
                    r"(?<![A-Za-z0-9_])(?:0[xX][0-9a-fA-F]+|[0-9]+#[0-9A-Za-z@_]+)",
                    "0",
                    expression,
                )
                if re.fullmatch(r"[0-9\s+\-*/%<>=&|^~!?:(),]*", expression) is None:
                    return True
                index = end + 1
        index += 1
    return False


def _set_enables_keyword(arguments: list[str]) -> bool:
    """Recognize the shell option that changes where assignment words are applied."""
    position = 0
    while position < len(arguments):
        option = arguments[position]
        if option == "--" or not option.startswith(("-", "+")) or option in {"-", "+"}:
            break
        if option in {"-o", "+o"}:
            position += 1
            if position < len(arguments) and option == "-o" and arguments[position] == "keyword":
                return True
        elif option.startswith("-") and ("k" in option[1:] or option[1:].endswith("okeyword")):
            return True
        position += 1
    return False


@dataclass(frozen=True)
class CommandAnalysis:
    """Hold advisory findings, Git-read intent, and literal invocation candidates.

    Args:
        findings (tuple[CommandFinding, ...]): Recognized effects requiring review.
        git_read (bool): Whether a recognized Git command may read repository metadata.
        executables (tuple[str, ...]): Bounded command names for tool resolution.
        path_arguments (tuple[str, ...]): Bounded literal path and name hints, not authority.
        first_executable_literal (bool): Whether the first parsed executable is a literal word.
        first_executable_initial (bool): Whether it is in the initial simple command.
        first_path_inherited (bool): Whether supported prefixes preserve inherited PATH lookup.
        inherited_path_executables (tuple[tuple[str, bool], ...]): Literal executables with known
            inherited PATH, paired with whether their working directory is unchanged.
        first_executable_arguments (tuple[str, ...]): Literal argument prefix before any
            expansion, bounded independently of later shell commands.
        first_only_path_arguments (frozenset[str]): Path hints occurring only in that prefix.
        literal_invocations (tuple[tuple[str, tuple[str, ...]], ...]): Bounded top-level
            executable and argument prefixes with known inherited PATH and working directory.
        has_pipeline (bool): Whether a simple top-level shell command list contains a pipeline.
    """

    findings: tuple[CommandFinding, ...]
    git_read: bool
    executables: tuple[str, ...]
    path_arguments: tuple[str, ...] = ()
    first_executable_literal: bool = False
    first_executable_initial: bool = False
    first_path_inherited: bool = False
    inherited_path_executables: tuple[tuple[str, bool], ...] = ()
    first_executable_arguments: tuple[str, ...] = ()
    first_only_path_arguments: frozenset[str] = frozenset()
    literal_invocations: tuple[tuple[str, tuple[str, ...]], ...] = ()
    has_pipeline: bool = False

    def stable_executables(self, *, absolute_path: bool) -> tuple[str, ...]:
        """Return unique executable names still selectable from the original directory.

        Args:
            absolute_path (bool): Whether every directory on the inherited PATH is absolute.

        Returns:
            tuple[str, ...]: Literal candidates in order. After a directory change, an absolute
            PATH preserves bare names, but cannot preserve a relative executable path.
        """
        return tuple(
            dict.fromkeys(
                name
                for name, unchanged in self.inherited_path_executables
                if unchanged or (absolute_path and "/" not in name) or Path(name).is_absolute()
            ),
        )


class CommandScanResult(NamedTuple):
    """Carry one shell level's provisional findings and invocation hints.

    Args:
        findings (list[CommandFinding | None]): Matcher-aligned provisional findings.
        git_read (bool): Whether this level may read Git metadata.
        executables (list[str]): Candidate executable spellings.
        path_arguments (dict[str, bool]): Path hints and whether they occur only in the
            first executable's literal argument prefix.
        first_literal (bool): Whether the first executable is literal.
        first_initial (bool): Whether it belongs to the initial simple command.
        first_path_inherited (bool): Whether the first command retains inherited PATH lookup.
        inherited_executables (list[tuple[str, bool]]): Literal inherited-PATH candidates and
            whether their working directory is unchanged.
        first_arguments (list[str]): Literal argument prefix of the first command.
        literal_invocations (list[tuple[str, tuple[str, ...]]]): Stable top-level selections.
        has_pipeline (bool): A pipe operator is visible in a simple shell command list.
    """

    findings: list[CommandFinding | None]
    git_read: bool
    executables: list[str]
    path_arguments: dict[str, bool]
    first_literal: bool
    first_initial: bool
    first_path_inherited: bool
    inherited_executables: list[tuple[str, bool]]
    first_arguments: list[str]
    literal_invocations: list[tuple[str, tuple[str, ...]]]
    has_pipeline: bool


def match_destructive_command(command: list[str]) -> CommandFinding | None:
    """Return a finding for a recognizable direct file mutation.

    Args:
        command (list[str]): Normalized shell command segment.

    Returns:
        CommandFinding | None: Fresh destructive-command finding when recognized, otherwise None.
    """
    name = Path(command[0]).name
    arguments = command[1:]
    if (
        name in {"rm", "rmdir", "unlink", "shred", "truncate"}
        or (name in {"cp", "mv", "install", "tee"} and arguments)
        or (name == "dd" and any(argument.startswith("of=") for argument in arguments))
        or (
            name in {"sed", "perl"}
            and any(
                argument == "--in-place" or argument.startswith(("-i", "--in-place="))
                for argument in arguments
            )
        )
        or (name == "find" and "-delete" in arguments)
    ):
        return CommandFinding(
            policy_id="destructive_command",
            status=CommandReviewStatus.FRESH,
            context="Review a destructive workspace command",
            reason="delete or overwrite files in this workspace",
        )
    return None


def match_git_mutation(command: list[str]) -> CommandFinding | None:
    """Return a finding unless a Git command is known to be read-only.

    Args:
        command (list[str]): Normalized shell command segment.

    Returns:
        CommandFinding | None: Fresh Git-change finding when recognized, otherwise None.
    """
    if Path(command[0]).name != "git":
        return None
    arguments = command[1:]
    while arguments:
        if arguments[0] in {"--no-optional-locks", "--no-pager"}:
            arguments = arguments[1:]
        elif arguments[0] == "-C" and len(arguments) > 1:
            arguments = arguments[2:]
        else:
            break
    if not arguments:
        return None
    read_only = {
        "--version",
        "version",
        "help",
        "status",
        "diff",
        "log",
        "show",
        "rev-parse",
        "ls-files",
        "ls-tree",
        "grep",
        "shortlog",
        "describe",
        "cat-file",
        "merge-base",
        "for-each-ref",
    }
    verb, *options = arguments
    if verb == "branch" and options in ([], ["--show-current"], ["--list"]):
        return None
    effect_options = {"--output", "--ext-diff", "--open-files-in-pager"}
    if verb not in read_only or any(
        argument in effect_options
        or any(argument.startswith(f"{option}=") for option in effect_options)
        for argument in options
    ):
        # Ambiguous Git invocations still get review without proposing a metadata grant.
        needs_metadata = verb in {"add", "checkout", "commit", "restore", "reset", "switch"}
        if verb == "branch":
            needs_metadata = not options[0].startswith("-") or options[0] in {
                "-d",
                "-D",
                "-m",
                "-M",
                "-c",
                "-C",
                "--delete",
                "--move",
                "--copy",
            }
        elif verb == "config":
            config = options[1:] if options[:1] == ["set"] else options
            config = config[1:] if config[:1] == ["--local"] else config
            needs_metadata = (
                len(config) == 2
                and "." in config[0]
                and not any(argument.startswith("-") for argument in config)
            )
        return CommandFinding(
            policy_id="git_change",
            status=CommandReviewStatus.FRESH,
            context="Review a Git state-changing command",
            reason="change repository state",
            requests_git_write=needs_metadata,
        )
    return None


class CommandInspection:
    """Inspect shell source with registered finding-producing matchers.

    The default matchers recognize Git state changes and direct destructive workspace commands.
    Inspection is lexical and bounded to two nested ``sh -c`` calls. Excessive wrapper nesting
    requests fresh review. Use ``with_matcher`` to extend the built-ins or pass an explicit
    sequence to replace them.

    Args:
        matchers (Iterable[CommandMatcher]): Matchers to evaluate in caller-selected order.
            Defaults to the built-in Git and destructive-command matchers; an empty iterable
            disables them.
    """

    SHELLS = frozenset({"sh", "bash", "zsh"})
    SEPARATORS = _SIMPLE_COMMAND_SEPARATORS | {"&", "(", ")"}
    PATH_CONTEXT_MUTATORS = frozenset(
        {
            ".",
            "builtin",
            "declare",
            "enable",
            "eval",
            "export",
            "fc",
            "getopts",
            "hash",
            "let",
            "local",
            "mapfile",
            "read",
            "readarray",
            "readonly",
            "source",
            "shopt",
            "trap",
            "typeset",
            "unset",
        },
    )
    SHELL_BUILTINS = frozenset(
        {
            ":",
            "[",
            "break",
            "cd",
            "command",
            "continue",
            "echo",
            "exec",
            "exit",
            "false",
            "getopts",
            "hash",
            "popd",
            "printf",
            "pushd",
            "pwd",
            "return",
            "set",
            "shift",
            "test",
            "true",
            "umask",
            "wait",
        },
    )
    SHELL_KEYWORDS = frozenset(
        {
            "if",
            "then",
            "else",
            "elif",
            "fi",
            "for",
            "while",
            "until",
            "do",
            "done",
            "case",
            "esac",
            "in",
            "{",
            "}",
        },
    )
    WRITE_REDIRECTIONS = frozenset({">", ">|", ">>", "<>", "&>", "&>>", ">&"})
    REDIRECTIONS = WRITE_REDIRECTIONS | frozenset({"<", "<&", "<<", "<<-"})
    DEFAULT_COMMAND_MATCHERS = (match_git_mutation, match_destructive_command)

    _matchers: tuple[CommandMatcher, ...]

    def __init__(self, matchers: Iterable[CommandMatcher] = DEFAULT_COMMAND_MATCHERS) -> None:
        self._matchers = tuple(matchers)

    def with_matcher(self, matcher: CommandMatcher) -> CommandInspection:
        """Return an inspection extended with one matcher.

        Args:
            matcher (CommandMatcher): Matcher to append after existing entries.

        Returns:
            CommandInspection: New inspection retaining the current matcher order.
        """
        return CommandInspection((*self._matchers, matcher))

    def inspect(
        self,
        source: str,
        *,
        temporary_roots: tuple[Path, ...] = (),
        scratch_only: bool = False,
    ) -> tuple[CommandFinding, ...]:
        """Collect all applicable findings in matcher registration order.

        Args:
            source (str): Opaque POSIX shell source to inspect heuristically.
            temporary_roots (tuple[Path, ...]): Bound, managed temporary roots whose literal
                destinations need no destructive review. Defaults to no temporary exemptions.
            scratch_only (bool): The native boundary allows only private scratch writes. Defaults
                to False, which requires review of variable-based destinations.

        Returns:
            tuple[CommandFinding, ...]: Applicable findings; absence does not prove safety.
        """
        return self.analyze(
            source,
            temporary_roots=temporary_roots,
            scratch_only=scratch_only,
        ).findings

    def uses_only_scratch_writes(
        self,
        source: str,
        *,
        temporary_roots: tuple[Path, ...],
        read_only_program: Callable[[tuple[str, ...]], bool],
    ) -> bool:
        """Recognize simple commands that can keep the workspace read-only.

        Args:
            source (str): Shell source, inspected without execution.
            temporary_roots (tuple[Path, ...]): Bound private scratch roots.
            read_only_program (Callable[[tuple[str, ...]], bool]): Check a literal external argv.

        Returns:
            bool: Whether every segment is a recognized read or scratch-only operation. A
                negative result leaves the write requirements uncertain and never grants access.
        """
        try:
            tokens = shell_tokens(source)
        except ValueError:
            return False
        start = 0
        for end in range(len(tokens) + 1):
            if end < len(tokens) and not (
                tokens[end].operator and tokens[end].value in _SIMPLE_COMMAND_SEPARATORS
            ):
                continue
            words, writes = self.strip_redirections(
                tokens[start:end],
                temporary_roots,
                scratch_only=True,
            )
            start = end + 1
            if writes or any(
                token.operator
                or not (
                    token.raw == "["
                    or literal_shell_word(token.raw)
                    or _BOUND_PATH_ARGUMENT.fullmatch(token.raw)
                )
                for token in words
            ):
                return False
            argv = tuple(token.value for token in words)
            if (
                argv
                and argv[0] not in _READ_ONLY_BUILTINS
                and argv[:2] not in _COMMAND_LOOKUPS
                and not read_only_program(argv)
            ):
                return False
        return True

    @staticmethod
    def timed_child_index(command: list[str]) -> int | None:
        """Locate the child of a supported timing or timeout command.

        Args:
            command (list[str]): Decoded command words, including the wrapper.

        Returns:
            int | None: Child position or None for missing or ambiguous operands.
        """
        if len(command) < 2:
            return None
        wrapper, argument = command[:2]
        if wrapper in {"time", "/usr/bin/time"}:
            index = 2 if argument == "-p" else 1
        elif wrapper in {"timeout", "gtimeout"} and re.fullmatch(
            r"[0-9]+(?:\.[0-9]+)?[smhd]?",
            argument,
        ):
            index = 2
        else:
            return None
        if len(command) <= index or not command[index] or command[index].startswith("-"):
            return None
        return index

    @classmethod
    def _review_child_index(cls, command: list[str], offset: int, omitted: set[int]) -> int | None:
        """Find a possible child when unquoted substitutions produce no words."""
        if not omitted:
            return cls.timed_child_index(command)
        # Skip empty words only when locating the program and timing options.
        # Preserve the child's operands, including those of env -u and git -C.
        visible = (i for i in range(len(command)) if offset + i not in omitted)
        prefix = list(islice(visible, 3))
        if not prefix:
            return None
        if prefix[0] != 0:
            return prefix[0]
        child = cls.timed_child_index([command[i] for i in prefix])
        return prefix[child] if child is not None else None

    def analyze(
        self,
        source: str,
        *,
        temporary_roots: tuple[Path, ...] = (),
        scratch_only: bool = False,
    ) -> CommandAnalysis:
        """Inspect source once for effects and candidate executables.

        Args:
            source (str): Opaque POSIX shell source to inspect heuristically.
            temporary_roots (tuple[Path, ...]): Bound, managed temporary roots whose literal
                destinations need no destructive review. Defaults to no temporary exemptions.
            scratch_only (bool): The native boundary allows only private scratch writes. Defaults
                to False, which requires review of variable-based destinations.

        Returns:
            CommandAnalysis: Bounded advisory classification; absence never proves safety.
        """
        scan = self._scan(source, temporary_roots, scratch_only)
        paths = tuple(sorted(scan.path_arguments, key=lambda word: "/" not in word)[:128])
        return CommandAnalysis(
            tuple(finding for finding in scan.findings if finding is not None),
            scan.git_read,
            tuple(dict.fromkeys(scan.executables))[:128],
            paths,
            scan.first_literal,
            scan.first_initial,
            scan.first_path_inherited,
            tuple(dict.fromkeys(scan.inherited_executables))[:128],
            tuple(scan.first_arguments),
            frozenset(word for word in paths if scan.path_arguments[word]),
            tuple(scan.literal_invocations),
            scan.has_pipeline,
        )

    @classmethod
    def _command_segments(
        cls,
        tokens: list[ShellToken],
    ) -> tuple[list[tuple[int, list[ShellToken]] | ShellToken], set[int]]:
        """Group command words, retaining shell parentheses and joined suffix offsets."""
        segments = []
        parents = []
        words = []
        suffixes = set()

        def assignment(word: ShellToken) -> bool:
            """Recognize a leading assignment even across successive substitutions."""
            return word.start in suffixes or _ASSIGNMENT_PREFIX.match(word.raw) is not None

        for index, token in enumerate(tokens):
            if not token.operator or token.value not in cls.SEPARATORS:
                if not words:
                    segments.append((index, words))
                words.append(token)
                continue
            if token.value == "(":
                # The unexpanded '$' stays in the parent word. Inspect the inner command
                # separately, then resume the parent to retain later arguments and redirects.
                interrupted = words and words[-1].raw.endswith("$") and words[-1].end == token.start
                parents.append(words if interrupted else None)
                segments.append(token)
            elif token.value == ")" and parents:
                segments.append(token)
                parent = parents.pop()
                if parent:
                    # A joined suffix continues the same argument, assignment or redirect.
                    if (
                        index + 1 < len(tokens)
                        and not tokens[index + 1].operator
                        and tokens[index + 1].start == token.end
                    ):
                        suffixes.add(token.end)
                    if not all(map(assignment, parent)):
                        words = parent
                        continue
            words = []
        return segments, suffixes

    def _scan(
        self,
        source: str,
        temporary_roots: tuple[Path, ...],
        scratch_only: bool,
        depth: int = 0,
    ) -> CommandScanResult:
        """Scan one shell level and merge bounded nested command classifications."""
        findings = [None] * len(self._matchers)
        git_read = False
        executables = []
        path_arguments = {}
        first_literal = False
        first_initial = False
        first_arguments = []
        first_path_inherited = False
        inherited_executables = []
        literal_invocations = []
        path_stable = True
        cwd_stable = True
        try:
            tokens = shell_tokens(source)
        except ValueError:
            return CommandScanResult(
                findings,
                git_read,
                executables,
                path_arguments,
                first_literal,
                first_initial,
                first_path_inherited,
                inherited_executables,
                first_arguments,
                literal_invocations,
                False,
            )
        operators = {token.value for token in tokens if token.operator}
        has_heredoc = bool(operators.intersection({"<<", "<<-"}))
        simple_source = not has_heredoc and not operators.intersection({"(", ")"})
        # Arithmetic can change PATH in the enclosing shell before command lookup.
        arithmetic_starts = {
            token.start
            for token in tokens
            if token.raw == "(" and source.startswith("((", token.start)
        }
        # Only an unquoted command substitution can disappear. Arithmetic produces a value.
        substitutions = {
            token.start
            for token in tokens
            if token.raw == "$"
            and token.end not in arithmetic_starts
            and source.startswith("(", token.end)
        }
        segments, suffixes = self._command_segments(tokens)
        scopes = []
        for item in segments:
            if isinstance(item, ShellToken):
                # Restore lookup state at subshell exit, keeping all review findings.
                if item.value == "(":
                    if item.start in arithmetic_starts:
                        path_stable = False
                    scopes.append((path_stable, cwd_stable))
                else:
                    path_stable, cwd_stable = scopes.pop()
                continue
            start, segment = item
            initial = start == 0
            top_level = not scopes and not has_heredoc
            word_tokens, review = self.strip_redirections(
                [word for word in segment if word.start not in suffixes] if suffixes else segment,
                temporary_roots,
                scratch_only=scratch_only,
            )
            if review:
                self._add_destructive_finding(findings, redirection=True)
            words = [word.value for word in word_tokens]
            command, ambiguous = self._strip_shell_prefixes(words)
            if ambiguous:
                self._add_destructive_finding(findings)
                path_stable = False
                continue
            if any(
                token.end in arithmetic_starts or _path_mutating_expansion(token.raw)
                for token in segment
                if not token.operator
            ):
                path_stable = False
            if not command:
                if any(token.value.startswith("PATH=") for token in word_tokens):
                    path_stable = False
                continue
            prefixes = word_tokens[: -len(command)]
            valid_prefixes = all(
                token.value in {"command", "exec"} or _ASSIGNMENT_PREFIX.match(token.raw)
                for token in prefixes
            )
            inherited = (
                path_stable
                and segment[0].start not in suffixes
                and valid_prefixes
                and not any(token.value.startswith("PATH=") for token in prefixes)
            )
            literal = literal_shell_word(word_tokens[-len(command)].raw)
            end = start + len(segment)
            # Resumed words can straddle a nested command with its own parentheses.
            function_syntax = (
                end + 1 < len(tokens)
                and tokens[end - 1] is segment[-1]
                and tokens[end].raw == "("
                and tokens[end + 1].raw == ")"
            )
            inherited_executable = (
                inherited
                and literal
                and not function_syntax
                and command[0]
                not in self.PATH_CONTEXT_MUTATORS | self.SHELL_KEYWORDS | self.SHELL_BUILTINS
            )
            if inherited_executable:
                inherited_executables.append((command[0], cwd_stable))
            identify_invocation = (
                depth == 0
                and (initial or top_level)
                and inherited_executable
                and cwd_stable
                and len(literal_invocations) < 128
            )
            argument_start = len(word_tokens) - len(command) + 1
            first = not executables
            if first or identify_invocation:
                prefix = []
                for token in word_tokens[argument_start : argument_start + 128]:
                    if not literal_shell_word(token.raw):
                        break
                    prefix.append(token.value)
                if identify_invocation:
                    literal_invocations.append((command[0], tuple(prefix)))
            if first:
                first_literal = literal
                first_initial = initial and not function_syntax and valid_prefixes
                first_path_inherited = inherited
                first_arguments = prefix
            executables.append(command[0])
            # A substitution can leave a joined suffix or remove an entire unquoted
            # word. Keep the original positions for matching arguments and discovery.
            remainders = {}
            if suffixes:
                for suffix, previous in pairwise(reversed(segment)):
                    if suffix.start in suffixes and previous.start in substitutions:
                        remainders[previous.start] = remainders.get(suffix.start, suffix)
            omitted = {
                index
                for index, word in enumerate(word_tokens)
                if remainders.get(word.start, word).start in substitutions
            }
            if remainders:
                command, ambiguous = self._strip_shell_prefixes(
                    [
                        remainders.get(word.start, word).value
                        for word in word_tokens[-len(command) :]
                    ],
                )
                if ambiguous:
                    self._add_destructive_finding(findings)
                if not command:
                    path_stable = False
                    continue
            for _ in range(_MAX_COMMAND_WRAPPERS + 1):
                original = words[-len(command) :] if remainders else command
                candidates = (original, command) if original != command else (command,)
                for candidate in candidates:
                    for position, matcher in enumerate(self._matchers):
                        if findings[position] is None:
                            findings[position] = matcher(candidate)
                child_index = self._review_child_index(command, len(words) - len(command), omitted)
                if child_index is None:
                    break
                child, ambiguous = self._strip_shell_prefixes(command[child_index:])
                if ambiguous:
                    self._add_destructive_finding(findings)
                if not child:
                    break
                inherited = False
                command = child
            else:
                self._add_destructive_finding(findings)
                path_stable = False
                continue
            name = Path(command[0]).name
            shell_source = (
                len(word_tokens) - len(command) + command.index("-c") + 1
                if name in self.SHELLS and "-c" in command
                else -1
            )
            while shell_source in omitted:
                shell_source += 1
            # A later use of the same word is independent of the first launcher's selection.
            prefix_end = argument_start + len(first_arguments) if first else 0
            for position, token in enumerate(word_tokens[argument_start:], argument_start):
                if (
                    position != shell_source
                    and token.value
                    and not token.value.startswith(("-", "~"))
                    and not any(char in token.value for char in "$`*?[")
                ):
                    path_arguments[token.value] = position < prefix_end
            if name == "git" and len(command) > 1:
                git_read = git_read or original[1] not in {"--version", "version", "help"}
            if depth < 2 and 0 <= shell_source < len(word_tokens):
                script = word_tokens[shell_source]
                nested = self._scan(
                    remainders.get(script.start, script).value,
                    temporary_roots,
                    scratch_only,
                    depth + 1,
                )
                git_read = git_read or nested.git_read
                # A speculative shell invocation supplies effects only.
                if not any(
                    word.start in substitutions
                    for word in word_tokens[argument_start - 1 : shell_source + 1]
                ):
                    executables.extend(nested.executables)
                    path_arguments.update(dict.fromkeys(nested.path_arguments, False))
                    if (
                        inherited
                        and literal
                        and literal_shell_word(word_tokens[shell_source - 1].raw)
                        and literal_shell_word(script.raw)
                    ):
                        inherited_executables.extend(
                            (name, cwd_stable and nested_cwd_stable)
                            for name, nested_cwd_stable in nested.inherited_executables
                        )
                for nested_position, finding in enumerate(nested.findings):
                    if findings[nested_position] is None:
                        findings[nested_position] = finding
            if (
                not literal
                or function_syntax
                or command[0] in self.PATH_CONTEXT_MUTATORS | self.SHELL_KEYWORDS
            ):
                path_stable = False
            if command[0] == "printf" and len(command) > 1 and command[1].startswith("-v"):
                path_stable = False
            if command[0] == "set" and _set_enables_keyword(command[1:]):
                path_stable = False
            if command[0] in {"cd", "pushd", "popd"} and command[1:] != ["."]:
                cwd_stable = False
        return CommandScanResult(
            findings,
            git_read,
            executables,
            path_arguments,
            first_literal,
            first_initial,
            first_path_inherited,
            inherited_executables,
            first_arguments,
            literal_invocations,
            simple_source and "|" in operators,
        )

    def _add_destructive_finding(
        self,
        findings: list[CommandFinding | None],
        *,
        redirection: bool = False,
    ) -> None:
        """Record a redirection or ambiguous-wrapper destructive finding when enabled."""
        for position, matcher in enumerate(self._matchers):
            if matcher is match_destructive_command and findings[position] is None:
                findings[position] = CommandFinding(
                    policy_id="destructive_command",
                    status=CommandReviewStatus.FRESH,
                    context=(
                        "Review an output destination" if redirection else "Review a shell wrapper"
                    ),
                    reason=(
                        "write to an output destination that may overwrite or modify files"
                        if redirection
                        else "run a shell wrapper whose effects could not be determined"
                    ),
                )

    def strip_redirections(
        self,
        tokens: list[ShellToken],
        temporary_roots: tuple[Path, ...],
        *,
        scratch_only: bool = False,
    ) -> tuple[list[ShellToken], bool]:
        """Separate command words from redirects and identify unproven write destinations.

        Args:
            tokens (list[ShellToken]): Tokens for one shell command segment.
            temporary_roots (tuple[Path, ...]): Canonical temporary directories approved for writes.
            scratch_only (bool): The native boundary allows only private scratch writes. Defaults
                to False, which requires review of variable-based destinations.

        Returns:
            tuple[list[ShellToken], bool]: Remaining words and whether a write needs review.
        """
        words = []
        last_word_position = -1
        review = False
        position = 0
        while position < len(tokens):
            token = tokens[position]
            if not token.operator or token.value not in self.REDIRECTIONS:
                words.append(token)
                last_word_position = position
                position += 1
                continue
            if (
                last_word_position == position - 1
                and position > 0
                and tokens[position - 1].end == token.start
                and tokens[position - 1].raw.isdecimal()
            ):
                words.pop()
            position += 1
            destination = tokens[position] if position < len(tokens) else None
            if token.value in self.WRITE_REDIRECTIONS:
                descriptor = (
                    token.value == ">&"
                    and destination is not None
                    and (destination.value.isdecimal() or destination.value == "-")
                )
                review = review or not (
                    descriptor
                    or self._managed_destination(destination, temporary_roots, scratch_only)
                )
            if destination is not None:
                position += 1
        return words, review

    @staticmethod
    def _managed_destination(
        token: ShellToken | None,
        temporary_roots: tuple[Path, ...],
        scratch_only: bool,
    ) -> bool:
        """Recognize literal managed destinations and simple scratch-only redirections."""
        if token is None or token.operator:
            return False
        path = Path(token.value)
        if scratch_only and _SCRATCH_REDIRECTION.fullmatch(token.raw):
            # Shell variables can change. Only native confinement makes the write scratch-only.
            return ".." not in path.parts
        if any(char in token.raw for char in "$`*?[\n"):
            return False
        if token.value == "/dev/null":
            return True
        if not path.is_absolute() or ".." in path.parts:
            return False
        try:
            resolved = path.resolve(strict=False)
            return any(resolved.is_relative_to(root) for root in temporary_roots)
        except OSError, RuntimeError:
            return False

    def _strip_shell_prefixes(self, command: list[str]) -> tuple[list[str], bool]:
        """Remove supported shell prefixes; flag ambiguous wrappers for fresh review."""
        while command:
            token = command[0]
            if tuple(command[:2]) in _COMMAND_LOOKUPS:
                return [], False
            if _ASSIGNMENT_PREFIX.match(token) or token in {"command", "exec"}:
                command = command[1:]
            elif token == "env":
                command = command[1:]
                while command:
                    option = command[0]
                    if option == "--":
                        command = command[1:]
                        break
                    if option in {"-i", "--ignore-environment", "-0", "--null"}:
                        command = command[1:]
                    elif option in {"-u", "--unset"}:
                        if len(command) < 2 or not command[1] or command[1].startswith("-"):
                            return [], True
                        command = command[2:]
                    elif (
                        (option.startswith("--unset=") and option[8:])
                        or (option.startswith("-u") and len(option) > 2)
                        or _ASSIGNMENT_PREFIX.match(option)
                    ):
                        command = command[1:]
                    elif option.startswith("-"):
                        return [], True
                    else:
                        break
            else:
                break
        return command, False
