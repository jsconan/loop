"""Tests for composable, advisory shell command findings."""

from pathlib import Path

import pytest

from loop.permissions import (
    CommandFinding,
    CommandInspection,
    CommandReviewStatus,
    literal_shell_word,
    match_destructive_command,
    match_git_mutation,
    shell_tokens,
)


def test_shell_inspection_exposes_exact_tokens_and_literal_classification():
    """Discovery can inspect source offsets and literals through the shared public boundary."""
    tokens = shell_tokens("tool 'two words' $VALUE > /dev/null")
    assert [(token.value, token.raw, token.operator) for token in tokens] == [
        ("tool", "tool", False),
        ("two words", "'two words'", False),
        ("$VALUE", "$VALUE", False),
        (">", ">", True),
        ("/dev/null", "/dev/null", False),
    ]
    assert literal_shell_word(tokens[1].raw)
    assert not literal_shell_word(tokens[2].raw)
    words, review = CommandInspection().strip_redirections(tokens, ())
    assert [token.value for token in words] == ["tool", "two words", "$VALUE"]
    assert not review
    with pytest.raises(ValueError, match="Unsupported or incomplete shell word"):
        shell_tokens("tool 'unfinished")


@pytest.mark.parametrize(
    ("source", "read_only"),
    [
        ('printf report > "$TMPDIR/report"; cat "$TMPDIR/report"', True),
        ("cat source | cat", True),
        ("printf report > report", False),
        ("printf 'unfinished", False),
        ("printf $(task)", False),
        ("printf $value", False),
        ("test -e '$TMPDIR/report'", True),
        ("[ -e source ]", True),
        ("command -v tool; command -V other", True),
        ("command -v tool > report", False),
        ("command tool", False),
        ("./build", False),
    ],
)
def test_workspace_write_review_recognizes_only_literal_reads_and_scratch(source, read_only):
    """Opaque invocations and checkout redirects need scope preparation before approval."""
    assert (
        CommandInspection().uses_only_scratch_writes(
            source,
            temporary_roots=(),
            read_only_program=lambda argv: argv[0] == "cat",
        )
        is read_only
    )


def test_command_inspection_collects_every_default_finding_from_nested_shell():
    """Default matchers classify nested Git and destructive effects in stable order."""
    findings = CommandInspection().inspect("sh -c 'rm file && git add file'")

    assert [finding.policy_id for finding in findings] == ["git_change", "destructive_command"]
    assert [finding.reason for finding in findings] == [
        "change repository state",
        "delete or overwrite files in this workspace",
    ]
    assert all(finding.status is CommandReviewStatus.FRESH for finding in findings)
    assert [finding.requests_git_write for finding in findings] == [True, False]


@pytest.mark.parametrize(
    "source",
    [
        "time rm file && time -p git add file",
        "time -p env DEBUG=1 rm file && time command git add file",
        "cd . && /usr/bin/time -p sh -c 'rm file && git add file'",
        "timeout 3s ./bin/rm file && gtimeout 2 /usr/bin/git add file",
        "time -p timeout 3 sh -c 'rm file && git add file'",
        "timeout 3 env FLAG=1 time -p rm file && time gtimeout 2 git add file",
        "time env -u $(name) rm file && time -p env -u $(name) git add file",
    ],
)
def test_timed_operations_keep_their_normal_review_requirements(source):
    """Timing a command must preserve Git metadata and fresh destructive review."""
    inspection = CommandInspection()
    analysis = inspection.analyze(source)

    assert analysis.git_read
    assert analysis.findings == inspection.inspect("rm file && git add file")


def test_command_analysis_retains_literal_path_arguments_without_granting_authority():
    """Literal path hints exclude redirects and paths requiring shell expansion."""
    analysis = CommandInspection().analyze(
        "./launcher task './tools/job with space' $WORKSPACE_ROOT/dynamic ./glob* ~/dynamic "
        "--option=./value > ./output; sh -c 'other ../nested/task'",
    )

    assert analysis.executables == ("./launcher", "sh", "other")
    assert analysis.path_arguments == ("./tools/job with space", "../nested/task", "task")


def test_path_hints_distinguish_the_first_literal_prefix_from_other_uses():
    """Keep names used by another command or beyond the launcher's literal prefix."""
    analysis = CommandInspection().analyze(
        "launcher first repeated nested $option later; reader repeated; sh -c 'readfile nested'",
    )

    assert analysis.path_arguments == ("first", "repeated", "nested", "later")
    assert analysis.first_only_path_arguments == {"first"}


@pytest.mark.parametrize(
    "source",
    [
        "runner $(pwd)/input",
        "runner prefix$(clock)mid$(other)/input",
        "runner <$(pwd)/input",
    ],
)
def test_substitution_suffix_is_not_a_literal_argument(source):
    """A fragment of an expanded argument or redirect cannot identify a launcher."""
    analysis = CommandInspection().analyze(source)

    assert analysis.path_arguments == ()
    assert analysis.literal_invocations == (("runner", ()),)


@pytest.mark.parametrize(
    "prefix",
    ["git -C $(pwd)/src", "time git -C prefix$(clock)dir", "<$(pwd)/input git"],
)
def test_substitution_suffix_preserves_git_review(prefix):
    """One expanded path must not shift the verb used for Git review and metadata scope."""
    inspection = CommandInspection()

    assert not inspection.inspect(f"{prefix} status")
    assert inspection.inspect(f"{prefix} add file") == inspection.inspect("git add file")


@pytest.mark.parametrize("source", ["git $(value)status", "time git $(value)--version"])
def test_unknown_git_verb_cannot_be_classified_by_its_suffix(source):
    """A read-only suffix cannot remove fresh review of an expanded Git verb."""
    analysis = CommandInspection().analyze(source)

    assert analysis.git_read
    assert analysis.findings == CommandInspection().inspect("git $VERB")


def test_timing_preserves_script_path_hints_and_excludes_shell_source():
    """Keep the original launcher path available for alias binding after effect inspection."""
    analysis = CommandInspection().analyze("time ./tools/check; time sh -c 'cat ./input'")

    assert analysis.path_arguments == ("./tools/check", "./input", "sh")


@pytest.mark.parametrize(
    "source",
    [
        "$(true)sh -c 'cp ./a ./b; git add ./b'",
        "sh $(true)-c 'cp ./a ./b; git add ./b'",
        "sh -c $(true)'cp ./a ./b; git add ./b'",
        "time -p sh -c $(true)$(true)'cp ./a ./b; git add ./b'",
        "$(true) sh -c 'cp ./a ./b; git add ./b'",
        "$(true)$(true) sh -c 'cp ./a ./b; git add ./b'",
        "sh -c $(true) 'cp ./a ./b; git add ./b'",
        "time -p sh -c $(true)$(true) 'cp ./a ./b; git add ./b'",
    ],
)
def test_expanded_shell_invocation_supplies_review_but_no_nested_tool_hints(source):
    """Review possible effects without selecting tools or paths from speculative shell source."""
    inspection = CommandInspection()
    analysis = inspection.analyze(source)

    assert analysis.findings == inspection.inspect("cp ./a ./b; git add ./b")
    assert analysis.git_read
    assert not {"cp", "git"}.intersection(analysis.executables)
    assert not {"cp", "git"}.intersection(analysis.stable_executables(absolute_path=True))
    assert not {"./a", "./b"}.intersection(analysis.path_arguments)


def test_command_analysis_prioritizes_explicit_paths_with_many_arguments():
    """Bare-name hints cannot crowd explicit paths out of bounded discovery."""
    names = " ".join(f"item{index}" for index in range(150))
    analysis = CommandInspection().analyze(f"launcher {names} ./selected ''")

    assert len(analysis.path_arguments) == 128
    assert analysis.path_arguments[0] == "./selected"
    assert "" not in analysis.path_arguments


@pytest.mark.parametrize(
    ("source", "literal"),
    [
        ("./tool", True),
        ("$NAME/tool", False),
        ('"$NAME/tool"', False),
        ("'$NAME/tool'", True),
        (r"\$NAME/tool", True),
        (r"./tool\ with\ space", True),
        ("./'tool with space'", True),
        (r"./to\?l", True),
        ("./to?l", False),
        ("'./to?l'", True),
        ('"./to?l"', True),
        (r'"./\$NAME/tool"', False),
        ("./{one,two}", False),
        ("~/tool", False),
        ("'~/tool'", True),
        ("exec './tool with space'", True),
        ("VALUE=literal command './tool with space'", True),
        (">/dev/null './tool with space'", True),
        ("2>/dev/null exec './tool with space'", True),
        ("VALUE=literal", False),
        ("$NAME/tool; '$NAME/tool'", False),
        ("'$NAME/tool'; $NAME/tool", True),
        ("'", False),
    ],
)
def test_command_analysis_identifies_literal_first_executable(source, literal):
    """Quoted literals and escaped characters differ from shell-expanded command words."""
    assert CommandInspection().analyze(source).first_executable_literal is literal


@pytest.mark.parametrize(
    ("source", "initial"),
    [
        ("exec ./task; :", True),
        ("OPTION=value ./task && :", True),
        ("OPTION='value with space' ./task && :", True),
        ("'OPTION=value' ./task", False),
        ("env ./task", False),
        (">/dev/null ./task; :", True),
        (":; ./task", True),
        ("; ./task", False),
        ("( ./task )", False),
        ("./task() { :; }", False),
        ("'", False),
    ],
)
def test_command_analysis_identifies_initial_simple_command(source, initial):
    """Only the initial simple command can drive first-call interpreter preparation."""
    assert CommandInspection().analyze(source).first_executable_initial is initial


@pytest.mark.parametrize(
    ("source", "arguments"),
    [
        ("./launcher ./task", ("./task",)),
        ("./launcher './task with space'", ("./task with space",)),
        ("./launcher $TASK", ()),
        ('./launcher "$TASK"', ()),
        ("./launcher ./task*", ()),
        ("./launcher '$TASK'", ("$TASK",)),
        ("./launcher >/dev/null ./task", ("./task",)),
        ("./launcher '' ./task", ("", "./task")),
        ("./outer ./inner ./tool --flag", ("./inner", "./tool", "--flag")),
        ("./outer './inner with space' '$NAME'", ("./inner with space", "$NAME")),
        ("./outer ./inner $TOOL ./later", ("./inner",)),
        ("./outer $INNER ./tool", ()),
        ("./outer ./inner ./tool* ./later", ("./inner",)),
        ("./outer >/dev/null ./inner ./tool; other", ("./inner", "./tool")),
        ("./outer", ()),
        ("'", ()),
    ],
)
def test_command_analysis_retains_the_literal_argument_prefix(source, arguments):
    """Only literal arguments before the first expansion can identify selected files."""
    assert CommandInspection().analyze(source).first_executable_arguments == arguments


def test_command_analysis_bounds_the_literal_argument_prefix():
    """Argument discovery remains bounded even for very long command lines."""
    analysis = CommandInspection().analyze("./outer " + " ".join(f"item{n}" for n in range(140)))

    assert analysis.first_executable_arguments == tuple(f"item{n}" for n in range(128))


@pytest.mark.parametrize(
    ("source", "inherited"),
    [
        ("fixture", True),
        ("VALUE=one fixture", True),
        ("exec fixture", True),
        ("PATH=/other fixture", False),
        ("VALUE=one PATH=/other fixture", False),
        ("env fixture", False),
        ("env -i fixture", False),
        ("'", False),
    ],
)
def test_command_analysis_identifies_inherited_path_lookup(source, inherited):
    """Only supported prefixes that preserve PATH can use inherited lookup for discovery."""
    assert CommandInspection().analyze(source).first_path_inherited is inherited


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("first; second", (("first", True), ("second", True))),
        ("command -v tool; command -V other; command second", (("second", True),)),
        ("echo $(clock) argument; second", (("clock", True), ("second", True))),
        ("here=$(cd sub && first); second", (("first", False), ("second", True))),
        ("(cd sub && first); second", (("first", False), ("second", True))),
        ("echo $(PATH=/other; hidden) $(second)", (("second", True),)),
        ("(PATH=/other; hidden); second", (("second", True),)),
        ("cd sub; value=$(cd /; pwd); second", (("second", False),)),
        ("PATH=/other; value=$(pwd); second", ()),
        (
            "echo $(cd sub; echo $(PATH=/other; hidden); first); second",
            (("first", False), ("second", True)),
        ),
        ("VAR=$(clock) runner check", (("clock", True), ("runner", True))),
        ("VAR=$(clock)runner check", (("clock", True),)),
        ("start=$((PATH = 1)); runner check", ()),
        ("runner $((PATH = 1)); second", ()),
        ("value=$(echo $((PATH = 1)); hidden); second", (("second", True),)),
        ("(count=$((PATH = 1)); hidden); second", (("second", True),)),
        ("first; ((PATH = 1)); runner check", (("first", True),)),
        ("echo '(('; runner check", (("runner", True),)),
        ("time env -i sh -c 'other'", (("time", True),)),
        ("$(true)sh -c 'other'", ()),
        ("sh $(true)-c 'other'", (("sh", True),)),
        ("PATH=/other first; second", (("second", True),)),
        ("first; PATH=/other second", (("first", True),)),
        ("PATH=/other; second", ()),
        ("export PATH=/other; second", ()),
        (': "${PATH:=/other}"; second', ()),
        ('VALUE="${PATH:=/other}"; second', ()),
        (': "$((PATH=1))"; second', ()),
        (': "$((PATH[0]=1))"; second', ()),
        (': "$((1+$((PATH=1))))"; second', ()),
        (': "$((PATH=1)"; second', ()),
        (': "$((1+2))"; second', (("second", True),)),
        (': "$((0xff+1))"; second', (("second", True),)),
        (': "$((16#ff+1))"; second', (("second", True),)),
        (': "$((VALUE))"; second', ()),
        (': "$((1+$VALUE))"; second', ()),
        (": '${PATH:=/other}'; second", (("second", True),)),
        (r': "\${PATH:=/other}"; second', (("second", True),)),
        (r': "\\${PATH:=/other}"; second', ()),
        ("printf -v PATH value; second", ()),
        ("set -e; second", (("second", True),)),
        ("set -k; second", ()),
        ("set -o keyword; second", ()),
        ("set -ek; second", ()),
        ("set -okeyword; second", ()),
        ("set +o keyword; second", (("second", True),)),
        ("set -o; second", (("second", True),)),
        ("set -; second", (("second", True),)),
        ("set +; second", (("second", True),)),
        ("set -- -k; second", (("second", True),)),
        ("set value -k; second", (("second", True),)),
        ("pushd somewhere; second", (("second", False),)),
        ("env -i first; second", (("second", True),)),
        ('"$COMMAND"; second', ()),
        ("cd somewhere; second", (("second", False),)),
        ("cd .; second", (("second", True),)),
        ("if first; then second; fi", ()),
        ("fixture() { :; }; fixture", ()),
        ("sh -c 'first; second'", (("sh", True), ("first", True), ("second", True))),
        ('sh -c "$SOURCE"', (("sh", True),)),
    ],
)
def test_command_analysis_tracks_inherited_path_candidates(source, expected):
    """Known PATH changes never authorize lookup using an unrelated inherited search path."""
    assert CommandInspection().analyze(source).inherited_path_executables == expected


@pytest.mark.parametrize("absolute_path", [False, True])
def test_stable_executables_distinguish_search_names_from_relative_paths(absolute_path):
    """Changing directory invalidates relative paths even with a fully absolute PATH."""
    analysis = CommandInspection().analyze(
        "first; cd sub; ./relative; helper; /bin/tool; first; PATH=/other; unknown",
    )

    selected = analysis.stable_executables(absolute_path=absolute_path)

    expected = ("first", "helper", "/bin/tool") if absolute_path else ("first", "/bin/tool")
    assert selected == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("start=$(clock now); runner check; end=$(clock now)", (("runner", ("check",)),)),
        ("start=$(clock $(other)); runner check", (("runner", ("check",)),)),
        ("value=$(PATH=/other; clock); runner check", (("runner", ("check",)),)),
        ("value=$(cd sub && pwd); ./runner check", (("./runner", ("check",)),)),
        ("PATH=$(cd sub && pwd); runner check", ()),
        ("cd sub; value=$(pwd); ./runner check", ()),
        ("runner $(clock() { :; }; clock) a b", (("runner", ()),)),
        ("PATH=$(lookup); runner check", ()),
        ("start=$((PATH = 1)); runner check", ()),
        ("cd $(location); runner check", ()),
        ("out=$(runner check)", ()),
        ("out=$(clock)runner check", ()),
        ("out=$(clock; runner check", ()),
        ("out=$(clock); runner check <<EOF\nother\nEOF", ()),
    ],
)
def test_literal_invocations_after_command_substitution(source, expected):
    """Only independent top-level invocations with stable cwd and PATH suggest project tools."""
    assert CommandInspection().analyze(source).literal_invocations == expected


@pytest.mark.parametrize(
    "source",
    [
        "printf '%s' $(clock) git add file",
        "echo $(clock) rm file",
        "echo $(true)$(true) git add file",
        "sh -c $((1)) 'git add file'",
        "sh -c $((1))'git add file'",
        "sh -c $(true)$((1)) 'git add file'",
        """sh -c "$(true)" 'git add file'""",
        "echo $(clock $(other) git add file) rm file",
        "echo $(clock) cd other; runner tool",
    ],
)
def test_command_substitution_keeps_trailing_arguments_in_their_command(source):
    """Arguments after expansions cannot cause Git access or change the working directory."""
    analysis = CommandInspection().analyze(source)

    assert not analysis.findings
    assert not analysis.git_read
    assert "git" not in analysis.executables
    if "runner" in source:
        assert analysis.literal_invocations == (("runner", ("tool",)),)


@pytest.mark.parametrize(
    "source",
    [
        "rm -rf build",
        "time -p find $(location) -delete",
        "echo $(rm file) done",
        "value=$(PATH=/other; rm file); runner check",
        "echo $(clock) >file",
        "FLAG=$(clock) git add file",
        "FLAG=$(clock)suffix git add file",
        "FLAG=$(clock)mid$(other)suffix git add file",
        "dd if=$(location) of=file",
        "printf done $(clock); git add file",
        "echo $(clock) $(rm file)",
        "$(true) rm file",
        "$(true)$(true) cp source target",
        "time -p $(true)$(true) git add file",
        "time $(true) -p cp source target",
        "$(true) env -u $(name) cp source target",
        "case x in x)rm file;; esac",
        "command $(true) rm file",
        "time $(true) rm file",
        "echo $(clock; rm file) done",
        "env VALUE=$(clock) rm file",
        "env VALUE=$(clock)suffix rm file",
        "time -p env VALUE=prefix$(clock)mid$(other)suffix git add file",
        "$(true)rm file",
        "time $(true)$(true)rm file",
        "find . $(true)-delete",
        "time sed $(true)-i x file",
        "git diff $(true)--output=report",
        "$(true)env -i rm file",
        "$(true)env --unsupported tool",
        "sh $(true)-c 'rm file'",
        "<$(pwd)/input rm file",
        "command <$(pwd)/input rm file",
        "echo $(clock) $(git add file)",
        "NOTE='a\nb' git add file",
        "time env NOTE='a\nb' rm file",
        "time $(true) git add file",
        "cd $WORKSPACE_ROOT && /bin/rm -rf build",
        "command rm build",
        "exec rmdir empty",
        "unlink obsolete",
        "shred old-key",
        "truncate -s 0 report",
        "find . -name '*.tmp' -delete",
        "git reset --hard HEAD",
        "git clean -fd",
        "git branch -D obsolete",
        "git add file",
        "git commit -m change",
        "git checkout other-branch",
        "git switch other-branch",
        "git restore file",
        "git apply patch.diff",
        "git merge other-branch",
        "git rebase main",
        "git cherry-pick HEAD~1",
        "git stash pop",
        "git tag release",
        "git push origin main",
        "git diff --output=changes.patch",
        "git diff --ext-diff",
        "git grep --open-files-in-pager=vim needle",
        "command git add file",
        "cd $WORKSPACE_ROOT && env git add file",
        "env GIT_CONFIG_NOSYSTEM=1 git add file",
        "sh -c 'git add file'",
        "sh -c 'rm -rf build'",
        "env rm -f victim",
        "env -i /bin/rm victim",
        "env -u HOME -- /bin/rm victim",
        "env --unset=HOME /bin/rm victim",
        "env -i /usr/bin/git clean -fd",
        "env -u HOME -- /usr/bin/git clean -fd",
        "env --unset=HOME /usr/bin/git clean -fd",
        "env --unknown /bin/rm victim",
        "time env --unknown /bin/rm victim",
        "env -u",
        "FOO=1 rm -f victim",
        "cp source existing",
        "mv source existing",
        "install source existing",
        "dd if=source of=existing",
        "tee existing < source",
        "sed -i.bak s/old/new/ existing",
        "perl -i -pe 's/old/new/' existing",
        "env cp source existing && echo done",
        "FOO=1 command mv source existing",
        "sh -c 'install source existing'",
        ": > victim",
        "printf text > victim",
        "printf text &> victim",
        "printf text >& victim",
        "printf text 1>& victim",
        "printf text 2&> victim",
        "env FOO=1 git add file",
        "FOO=1 git add file; echo done",
    ],
)
def test_destructive_shell_syntax_is_classified_for_fresh_review(source):
    """Recognized shell spellings request a fresh Git or destructive decision."""
    findings = CommandInspection().inspect(source)
    assert findings
    assert all(finding.status is CommandReviewStatus.FRESH for finding in findings)


def test_excessive_timing_wrappers_require_review():
    """Unbounded wrapper nesting cannot exhaust inspection or pass as a recognized read."""
    inspection = CommandInspection()
    analysis = inspection.analyze("time " * 129 + "echo done; runner tool")
    (finding,) = analysis.findings

    assert not inspection.inspect("time " * 128 + "echo done")
    assert finding.status is CommandReviewStatus.FRESH
    assert finding.context == "Review a shell wrapper"
    assert analysis.inherited_path_executables == (("time", True),)


@pytest.mark.parametrize(
    "source",
    [
        "printf '%s' 'rm -rf build'",
        "$(true)$(true)",
        "$(true)command -v rm",
        "env VALUE=$(clock)rm printf done",
        "VALUE=$(clock)$(other)rm printf done",
        "time -p",
        "timeout 2 --help",
        "printf text 2>&1",
        "printf text >&1",
        "; printf ok",
        "exec",
        "env",
        "echo '",
    ],
)
def test_non_destructive_or_invalid_syntax_has_no_finding(source):
    """Literal output and invalid shell text do not imply a file mutation."""
    assert not CommandInspection().inspect(source)


@pytest.mark.parametrize(
    "source",
    [
        "echo '>'",
        'echo ">"',
        r"echo \>",
        "echo 'a; rm victim'",
        "printf text 2>&-",
        "printf text <&0",
        "printf text >&'1'",
        "printf text >/dev/null",
        "printf text >|/dev/null",
        "printf text >>/dev/null",
        "printf text &>/dev/null",
        "printf text &>>/dev/null",
        "printf text <>/dev/null",
        "printf text 2> '/dev/null'",
        ">/dev/null printf text",
        "sh -c 'printf text >/dev/null'",
        "printf text # >victim",
        "printf text\n# >victim",
        "printf text # >victim\nprintf done",
        "\\\nprintf text >/dev/null",
        "printf \\\ntext >/dev/null",
        "printf te\\\nxt >/dev/null",
        "cat <input >/dev/null",
        (
            "ls src/loop/utils src/loop/tools 2>/dev/null | head -40; "
            'echo "=== counts"; find src/loop -name "*.py" -not -name "__init__.py" | wc -l; '
            'find tests/unit -name "test_*.py" | wc -l; echo "=== collect"; '
            "PYTHONDONTWRITEBYTECODE=1 uv run --no-sync pytest tests/unit -q --co 2>&1 | tail -5"
        ),
    ],
)
def test_safe_redirections_and_quoted_operators_require_no_review(source):
    """Literal output sinks and descriptor operations do not imply workspace mutation."""
    assert not CommandInspection().inspect(source)


@pytest.mark.parametrize(
    "source",
    [
        "printf text >/dev/null >victim",
        "printf text >victim >/dev/null",
        "printf text >>victim",
        "printf text >|victim",
        "printf text <>victim",
        "printf text &>>victim",
        'printf text >"$OUTPUT"',
        'printf text >"$TMPDIR/report"',
        "printf text >/tmp/report",
        "printf text >/dev/null-other",
        "printf text >",
        "printf text >&",
        "printf text >1>victim",
        "printf text >; rm victim",
        "rm victim >/dev/null",
        ">/dev/null rm victim",
        "2>/dev/null git add victim",
        "printf text\nrm victim",
    ],
)
def test_safe_redirect_cannot_hide_other_mutation_or_unknown_output(source):
    """Every output destination and direct executable retains its independent review gate."""
    assert CommandInspection().inspect(source)


@pytest.mark.parametrize(
    ("destination", "needs_review"),
    [
        ('"$TMPDIR/report"', False),
        ('"${LOOP_OUTPUT_DIR}/report.txt"', False),
        ("$LOOP_OUTPUT_DIR/reports/status", False),
        ("'$TMPDIR/report'", True),
        ('"$TMPDIR/../outside"', True),
        ('"$LOOP_OUTPUT_DIR/$FILE"', True),
    ],
)
def test_scratch_only_redirections_use_supported_variable_spellings(destination, needs_review):
    """Only simple scratch variable redirections qualify under native scratch-only writes."""
    inspection = CommandInspection()
    source = f"printf report > {destination}"
    assert bool(inspection.inspect(source, scratch_only=True)) is needs_review
    assert inspection.inspect(source)


@pytest.mark.parametrize("operator", [">", ">>", ">|", "<>", "&>", "&>>"])
def test_literal_managed_temporary_outputs_need_no_review(tmp_path, operator):
    """Bound temporary destinations are exempt for each destination-bearing write form."""
    inspection = CommandInspection()
    source = f"printf text {operator}'{tmp_path}/report'"
    assert not inspection.analyze(source, temporary_roots=(tmp_path,)).findings
    assert not inspection.inspect(f'sh -c "{source}"', temporary_roots=(tmp_path,))


@pytest.mark.parametrize("suffix", ["../victim", "link/victim", "report*", "$(echo report)"])
def test_temporary_exemption_rejects_escape_or_dynamic_destinations(tmp_path, suffix):
    """Traversal, symlinks outside scratch and runtime destinations retain output review."""
    (tmp_path / "link").symlink_to(tmp_path.parent, target_is_directory=True)
    assert CommandInspection().inspect(
        f"printf text >{tmp_path}/{suffix}",
        temporary_roots=(tmp_path,),
    )


def test_destination_resolution_failure_retains_review(monkeypatch):
    """Unresolvable temporary paths do not receive an exemption."""

    def fail_resolution(*_args, **_kwargs):
        """Model an unreadable or cyclic destination path."""
        raise OSError("unreadable")

    monkeypatch.setattr(Path, "resolve", fail_resolution)
    assert CommandInspection().inspect("printf text >/tmp/report", temporary_roots=(Path("/tmp"),))


def test_command_inspection_does_not_claim_safety_from_no_findings():
    """An inspection reports no finding for unrecognized, invalid, or incomplete shell text."""
    inspection = CommandInspection()

    assert not inspection.inspect("printf safe")
    assert not inspection.inspect("echo '")
    assert not inspection.inspect("sh -c")


def test_command_inspection_keeps_the_first_finding_from_repeated_nested_effects():
    """Nested findings do not replace a finding already produced by the same matcher."""
    findings = CommandInspection().inspect("git add file && sh -c 'git commit -m change'")

    assert [finding.policy_id for finding in findings] == ["git_change"]


def test_analysis_carries_git_reads_and_tool_names_from_nested_commands():
    """One inspection supplies linked Git reads and candidates across shell segments."""
    analysis = CommandInspection().analyze(
        "env FOO=1 git -C repo status --short && sh -c 'git log -1 --format=%s; rg x'",
    )

    assert analysis.git_read
    assert analysis.executables == ("git", "sh", "rg")
    assert not analysis.findings


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("git status", False),
        ("git status && echo done", False),
        ("git --no-optional-locks status --short", False),
        ("git --no-pager diff --check", False),
        ("git --no-optional-locks -C repository diff --cached", False),
        ("git -C repository --no-optional-locks status", False),
        ("git --no-optional-locks", False),
        ("cd $WORKSPACE_ROOT && git diff --cached", False),
        ("git --version", False),
        ("git", False),
        ("git branch", False),
        ("git branch --show-current", False),
        ("git branch --list", False),
        ("git branch -v", False),
        ("git branch fixes/tests", True),
        ("git branch -d fixes/tests", True),
        ("git checkout -b fixes/tests", True),
        ("git -C repository add file", True),
        ("git --no-optional-locks add file", True),
        ("git --no-optional-locks diff --output=changes.patch", False),
        ("git --no-pager diff --ext-diff", False),
        ("git --no-optional-locks -c alias.status=!touch status", False),
        ("git add file", True),
        ("command git add file", True),
        ("cd $WORKSPACE_ROOT && env git add file", True),
        ("env GIT_CONFIG_NOSYSTEM=1 git add file", True),
        ("git commit -m change", True),
        ("git config --local user.name 'Fixture User'", True),
        ("git config user.email fixture@example.test", True),
        ("git config set --local core.abbrev 9", True),
        ("git config --local checkout.defaultRemote upstream", True),
        ("git config --global user.name 'Fixture User'", False),
        ("git config set --global core.abbrev 9", False),
        ("git config set --file alternate.config checkout.defaultRemote upstream", False),
        ("git config user.name", False),
        ("git config --get checkout.defaultRemote", False),
        ("git config section value", False),
        ("git config user.name --global", False),
        ("git clean -fd", False),
        ("env -i /usr/bin/git add file", True),
        ("env -u HOME -- /usr/bin/git add file", True),
        ("env --unset=HOME /usr/bin/git add file", True),
        ("env --unknown /usr/bin/git clean -fd", False),
        ("git diff --output=changes.patch", False),
        ("git diff --output changes.patch", False),
        ("git diff --ext-diff", False),
        ("git grep --open-files-in-pager=vim needle", False),
        ("sh -c 'git add file'", True),
        ("bash -c 'cd $WORKSPACE_ROOT && git commit -m change'", True),
        ("echo 'git add file'", False),
        ("echo '", False),
    ],
)
def test_git_write_intent_preserves_reads_and_flags_repository_changes(source, expected):
    """Only recognized repository mutations propose Git metadata authority."""
    analysis = CommandInspection().analyze(source)
    assert any(finding.requests_git_write for finding in analysis.findings) is expected


@pytest.mark.parametrize(
    "source",
    ["git clean -fd", "git diff --ext-diff", "git -c alias.status=!touch status"],
)
def test_ambiguous_git_effects_still_require_fresh_review(source):
    """Git side effects can require fresh review without proposing metadata writes."""
    (finding,) = CommandInspection().inspect(source)
    assert finding.status is CommandReviewStatus.FRESH
    assert not finding.requests_git_write


def test_public_matchers_return_findings_for_their_respective_command_types():
    """Each public default matcher exposes its own recognition behavior."""
    git_finding = match_git_mutation(["git", "add", "file"])
    destructive_finding = match_destructive_command(["rm", "file"])

    assert git_finding is not None
    assert git_finding.policy_id == "git_change"
    assert destructive_finding is not None
    assert destructive_finding.policy_id == "destructive_command"


def test_command_inspection_composes_and_replaces_matchers():
    """A caller can extend built-ins or supply an independent ordered matcher set."""

    def match_special(command: list[str]) -> CommandFinding | None:
        """Request reusable review for the chosen command."""
        if command != ["special"]:
            return None
        return CommandFinding(
            policy_id="custom",
            status=CommandReviewStatus.REVIEW,
            context="Review a special command",
            reason="run a special command",
        )

    default = CommandInspection()
    extended = default.with_matcher(match_special)
    assert [finding.policy_id for finding in default.inspect("git add file")] == ["git_change"]
    assert [finding.policy_id for finding in extended.inspect("git add file; special")] == [
        "git_change",
        "custom",
    ]
    assert extended.inspect("time timeout 3 special") == extended.inspect("special")
    assert [
        finding.policy_id for finding in CommandInspection((match_special,)).inspect("special")
    ] == ["custom"]
    assert not CommandInspection(()).inspect("git add file")
