"""Verify bound AppArmor authority, protected names and literal policy rendering."""

from dataclasses import replace
from fnmatch import fnmatchcase
from pathlib import Path

import pytest

from loop.execution.sandbox.contracts import SandboxRequest
from loop.execution.sandbox.linux import paths as linux_paths
from loop.execution.sandbox.linux import policy as linux_policy
from loop.execution.sandbox.linux.constants import NATIVE_RUNTIME_PATH
from loop.execution.sandbox.linux.host import MAX_SOURCE_BYTES, RUNTIME_READ_FILES
from loop.execution.sandbox.linux.outputs import OutputRole
from loop.execution.sandbox.linux.policy import (
    _literal,
    environment_value_patterns,
    payload_policy,
    payload_profile,
)
from loop.permissions.protection import is_environment_value

from ..helpers import logical_private_name

_TEST_NATIVE_SCRATCH = Path("/test-native-scratch")


@pytest.fixture
def bound(monkeypatch, tmp_path):
    """Bind real request paths and a separate simulated inner namespace destination."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    scratch = tmp_path / "scratch"
    scratch.mkdir(mode=0o700)
    monkeypatch.setattr(
        "loop.execution.sandbox.contracts.tempfile.gettempdir",
        lambda: str(tmp_path),
    )
    monkeypatch.setattr(linux_paths, "NATIVE_SCRATCH_PATH", _TEST_NATIVE_SCRATCH)
    monkeypatch.setattr(linux_policy, "NATIVE_SCRATCH_PATH", _TEST_NATIVE_SCRATCH)
    monkeypatch.setattr(
        linux_paths,
        "NATIVE_CONVENTIONAL_TMP_PATH",
        Path("/unit-conventional-temp"),
    )
    monkeypatch.setattr(
        linux_policy,
        "NATIVE_CONVENTIONAL_TMP_PATH",
        Path("/unit-conventional-temp"),
    )
    monkeypatch.setattr(
        linux_policy,
        "is_protected_external_read",
        lambda path: logical_private_name(path, tmp_path.parent),
    )

    def create(**changes):
        """Create a fresh approved authority with controlled environment and deadline."""
        values = {
            "source": "printf ok",
            "cwd": workspace,
            "workspace": workspace,
            "read_roots": (),
            "write_roots": (workspace,),
            "network": False,
            "environment": {"TMPDIR": str(scratch), "PATH": "/usr/bin:/bin"},
            "policy_version": "policy-test",
            "deadline": 1000,
            "workspace_id": "workspace-test",
        }
        values.update(changes)
        return SandboxRequest.create(**values)

    return create, workspace, scratch


def render(request, scratch, **changes):
    """Render a complete policy with a fixed trusted cache-lock binding."""
    return payload_policy(
        request,
        scratch,
        **{"cache_lock": Path("/run/cache.lock"), "profile": "payload", **changes},
    )


def test_payload_policy_retains_native_composition_denials(bound):
    """Rendering never grants capabilities, namespace mutation or cache-control access."""
    create, _, scratch = bound
    policy = render(create(), scratch)
    assert policy.startswith("abi <abi/4.0>,\nprofile payload flags=(attach_disconnected) {\n")
    assert policy.endswith("}\n")
    for rule in (
        "audit deny capability,",
        "audit deny userns,",
        "deny mount,",
        "deny umount,",
        "deny /sys/kernel/security/{,**} rwkl,",
        'deny "/\\x72\\x75\\x6e/\\x63\\x61\\x63\\x68\\x65\\x2e\\x6c\\x6f\\x63\\x6b" rwkl,',
    ):
        assert rule in policy
    assert "change_profile" not in policy
    assert "allow file" not in policy
    assert 'link subset "/dev/shm/sem.*" -> "/dev/shm/sem.*",' in policy


def test_working_view_keeps_raw_workspace_guards_on_the_filesystem_worker(bound):
    """Keep raw control mutations denied while the projected path reaches only its worker."""
    create, _, scratch = bound
    request = create()
    worker = render(request, scratch, output_role=OutputRole.WORKER)
    command = render(request, scratch, output_role=OutputRole.COMMAND)
    skills = _literal(".agents/skills")
    instructions = _literal("AGENTS.md")
    ignore_file = _literal(".agentignore")

    assert skills in worker and instructions in worker
    assert skills not in command and instructions not in command
    assert ignore_file in worker and ignore_file in command
    assert "deny /dev/fuse rwklmx," in command
    routes = _literal(str(linux_policy.NATIVE_OUTPUT_PATH))
    lock = _literal("/run/outputs.lock")
    assert f'allow rwlkmix "{routes}/{{,**}}"' in worker
    assert f'deny "{routes}/{{,**}}" rwklmx' in command
    assert f'allow rwk "{lock}"' in worker
    assert f'deny "{lock}" lmx' in worker
    assert f'deny "{lock}" rwklmx' in command
    for role in (OutputRole.WORKER, OutputRole.COMMAND):
        assert payload_profile(
            request,
            scratch,
            Path("/run/cache.lock"),
            (Path("/usr"),),
            output_role=role,
        )


def test_payload_policy_limits_conventional_temporary_to_fresh_session_scratch(bound, monkeypatch):
    """Only an eligible private subtree receives conventional temporary-path policy."""
    create, _, scratch = bound
    destination = Path("/unit-conventional-temp")
    monkeypatch.setattr(linux_paths, "NATIVE_CONVENTIONAL_TMP_PATH", destination)
    monkeypatch.setattr(linux_policy, "NATIVE_CONVENTIONAL_TMP_PATH", destination)
    fresh = render(create(scratch_root=scratch, scratch_data=True), scratch)
    restricted = render(create(scratch_root=scratch), scratch)

    assert f'allow rwlkmix "{_literal(str(destination))}/{{,**}}"' in fresh
    assert _literal(str(destination)) not in restricted


def test_payload_policy_limits_ca_listing_to_the_synthetic_directory(bound):
    """The directory listing rule grants no descendant reads or writes and retains hard denials."""
    create, _, scratch = bound
    store = Path("/etc/ssl/certs")
    bundle = store / "ca-certificates.crt"
    policy = render(create(hard_denied_paths=(store,)), scratch)
    rules = [line.strip() for line in policy.splitlines() if _literal(str(store)) in line]

    assert set(rules) == {
        f'allow r "{_literal(str(store))}/",',
        f'allow r "{_literal(str(bundle))}",',
        f'deny "{_literal(str(store))}{{,/**}}" rwklmx,',
    }


def test_explicit_conventional_path_keeps_private_name_guards(bound, monkeypatch, tmp_path):
    """An overlapping approved root retains its ordinary private-name restrictions."""
    create, _, scratch = bound
    destination = tmp_path / "conventional"
    destination.mkdir()
    monkeypatch.setattr(linux_paths, "NATIVE_CONVENTIONAL_TMP_PATH", destination)
    monkeypatch.setattr(linux_policy, "NATIVE_CONVENTIONAL_TMP_PATH", destination)
    policy = render(
        create(scratch_root=scratch, scratch_data=True, read_roots=(destination,)),
        scratch,
    )

    assert any(
        line.strip().startswith(f'deny "{_literal(str(destination))}/')
        for line in policy.splitlines()
    )


def test_payload_policy_read_only_changes_only_authorized_workspace_writes(bound):
    """Read-only requests retain private scratch writes without granting workspace writes."""
    create, _, scratch = bound
    writable = render(create(), scratch)
    readonly = render(create(write_roots=()), scratch)
    writable_rules = [line for line in writable.splitlines() if "allow rwlkmix" in line]
    readonly_rules = [line for line in readonly.splitlines() if "allow rwlkmix" in line]
    runtime_rule = f'  allow rwlkmix "{_literal(str(NATIVE_RUNTIME_PATH))}/{{,**}}",'
    assert runtime_rule in writable_rules
    assert runtime_rule in readonly_rules
    assert len(writable_rules) == 5
    assert len(readonly_rules) == 3
    assert sum('/{,**/}*",' in line for line in writable_rules) == 2
    assert sum('/{,**/}*",' in line for line in readonly_rules) == 1
    assert writable.count("allow rmix") == readonly.count("allow rmix")


@pytest.mark.parametrize("case", ["output", "instruction", "source_budget"])
def test_payload_policy_protects_existing_ignore_rules_and_controls(bound, monkeypatch, case):
    """Render exact and recursive denials or retain the workspace-wide ignore guard."""
    create, workspace, scratch = bound
    existing = workspace / "existing"
    existing.mkdir()
    guards = linux_paths.OutputIgnoreGuards((workspace,), (existing,))
    if case == "source_budget":
        monkeypatch.setattr(linux_policy, "MAX_SOURCE_BYTES", 1)
    request = create(protected_instruction_names=(".gitignore",) if case == "instruction" else ())
    policy = render(request, scratch, ignore_guards=guards)
    root = _literal(str(workspace))
    ignore_file = _literal(".gitignore")
    assert f'deny "{root}/{{,**/}}{_literal(".agentignore")}" wkl,' in policy
    if case == "output":
        assert f'deny "{root}/{ignore_file}" wkl,' in policy
        assert f'deny "{_literal(str(existing))}/{{,**/}}{ignore_file}" wkl,' in policy
        assert f'deny "{root}/{{,**/}}{ignore_file}" wkl,' not in policy
    else:
        assert f'deny "{root}/{{,**/}}{ignore_file}" wkl,' in policy


def test_payload_policy_grants_exact_file_without_parent_or_link_permissions(bound):
    """Bind native writes to the file spelling and retain existing protected-path denials."""
    create, workspace, scratch = bound
    target = workspace / "artifact [out]"
    policy = render(create(write_roots=(), write_files=(target,)), scratch)
    allow_lines = [line for line in policy.splitlines() if "allow rwk" in line]
    assert allow_lines == [f'  allow rwk "{_literal(str(target))}",']
    assert len([line for line in policy.splitlines() if "allow rwlkmix" in line]) == 3
    assert 'deny "' + _literal(str(workspace)) + "/{,**/}" + _literal("AGENTS.md") in policy


def test_payload_policy_deduplicates_only_exact_authorized_roots(bound):
    """Repeated roots do not widen authority or change the resulting policy bytes."""
    create, workspace, scratch = bound
    assert render(create(), scratch) == render(
        create(read_roots=(workspace,), write_roots=(workspace, workspace)),
        scratch,
    )


def test_payload_profile_reuses_only_identical_policy_across_fresh_scratch(bound):
    """Fresh host scratch and command source reuse one exact stable-path policy profile."""
    create, workspace, scratch = bound
    second_scratch = scratch.parent / "second-scratch"
    second_scratch.mkdir(mode=0o700)
    cache = Path("/run/cache.lock")
    runtime_roots = (Path("/usr"),)
    first = create(source="printf first")
    second = create(
        source="printf second",
        environment={"TMPDIR": str(second_scratch), "PATH": "/usr/bin:/bin"},
    )

    first_profile = payload_profile(first, scratch, cache, runtime_roots)
    second_profile = payload_profile(second, second_scratch, cache, runtime_roots)

    assert first_profile == second_profile
    assert payload_policy(
        first,
        scratch,
        cache,
        first_profile,
        runtime_roots=runtime_roots,
    ) == payload_policy(second, second_scratch, cache, second_profile, runtime_roots=runtime_roots)

    extra = workspace.parent / "extra-read"
    extra.mkdir()
    changed = create(read_roots=(extra,))
    assert payload_profile(changed, scratch, cache, runtime_roots) != first_profile


def test_payload_profile_reuses_reordered_roots_without_merging_roles(bound):
    """Equivalent root orderings share a profile; different scopes and roles do not."""
    create, workspace, scratch = bound
    first_read = workspace.parent / "first-read"
    second_read = workspace.parent / "second-read"
    writable = workspace.parent / "writable"
    for root in (first_read, second_read, writable):
        root.mkdir()
    cache = Path("/run/cache.lock")
    runtime_roots = (Path("/usr"),)
    first = create(read_roots=(first_read, second_read), write_roots=(workspace, writable))
    reordered = create(read_roots=(second_read, first_read), write_roots=(writable, workspace))
    narrowed = create(read_roots=(first_read,), write_roots=(workspace, writable))
    changed_role = create(read_roots=(first_read, second_read, writable), write_roots=(workspace,))

    profile = payload_profile(first, scratch, cache, runtime_roots)
    assert payload_profile(reordered, scratch, cache, runtime_roots) == profile
    assert render(first, scratch) == render(reordered, scratch)
    assert payload_profile(narrowed, scratch, cache, runtime_roots) != profile
    assert payload_profile(changed_role, scratch, cache, runtime_roots) != profile


def test_payload_policy_grants_stable_namespace_scratch_not_host_spelling(bound):
    """A profile cannot read or write a command's unique host scratch path directly."""
    create, _, scratch = bound
    policy = render(create(), scratch)

    assert str(scratch) not in policy
    assert _literal(str(_TEST_NATIVE_SCRATCH)) in policy


def test_payload_profile_reuses_selected_workspace_with_fresh_private_backing(bound):
    """Selected snapshots share stable policy while retaining distinct host directories."""
    create, workspace, _ = bound
    profiles = []
    for name in ("first-search", "second-search"):
        scratch = workspace.parent / name
        scratch.mkdir(mode=0o700)
        selected = scratch / "selected"
        selected.mkdir()
        request = create(
            cwd=selected,
            workspace=selected,
            write_roots=(),
            environment={"TMPDIR": str(scratch)},
        )
        profiles.append(payload_profile(request, scratch, Path("/run/cache.lock"), (Path("/usr"),)))
        assert _literal(str(selected)) not in render(request, scratch)
        assert _literal(str(_TEST_NATIVE_SCRATCH / "selected")) in render(request, scratch)
    assert profiles[0] == profiles[1]


def test_payload_profile_refuses_a_noncanonical_policy_template(bound, monkeypatch):
    """Profile naming fails closed if the renderer omits its exact placeholder header."""
    create, _, scratch = bound
    monkeypatch.setattr(linux_policy, "payload_policy", lambda *_args, **_kwargs: "profile other")

    with pytest.raises(ValueError, match="one exact profile name"):
        payload_profile(create(), scratch, Path("/run/cache.lock"), (Path("/usr"),))


def test_payload_policy_preserves_manual_reads_and_writes_separately(bound):
    """An additional approved read root cannot obtain a native write allowance."""
    create, workspace, scratch = bound
    external = workspace.parent / "external"
    external.mkdir()
    policy = render(create(read_roots=(external,)), scratch)
    assert policy.count("allow rmix") == 6
    assert policy.count("allow rwlkmix") == 5


def test_payload_policy_allows_only_the_bound_external_executable_file(bound):
    """A discovered PATH command gets exact-file execution without a directory read grant."""
    create, workspace, scratch = bound
    tools = workspace.parent / "tools"
    tools.mkdir()
    executable = tools / "uv"
    executable.write_text("tool", encoding="utf-8")
    executable.chmod(0o755)
    details = executable.stat()
    request = create(
        environment={"TMPDIR": str(scratch), "PATH": str(tools)},
        executable_identities=(("uv", executable, executable, details.st_dev, details.st_ino),),
    )

    policy = render(request, scratch)

    assert f'allow rmix "{_literal(str(executable))}",' in policy
    assert f'allow rmix "{_literal(str(tools))}/{{,**}}",' not in policy
    assert f'allow rwlkmix "{_literal(str(tools))}/{{,**}}",' not in policy


def test_payload_policy_does_not_duplicate_executable_inside_approved_root(bound):
    """A workspace executable uses its existing root grant without another file rule."""
    create, workspace, scratch = bound
    tools = workspace / "bin"
    tools.mkdir()
    executable = tools / "uv"
    executable.write_text("tool", encoding="utf-8")
    executable.chmod(0o755)
    details = executable.stat()
    request = create(
        environment={"TMPDIR": str(scratch), "PATH": str(tools)},
        executable_identities=(("uv", executable, executable, details.st_dev, details.st_ino),),
    )

    policy = render(request, scratch)

    assert f'allow rmix "{_literal(str(executable))}",' not in policy
    assert f'allow rmix "{_literal(str(workspace))}/{{,**}}",' in policy


def test_payload_policy_rejects_private_executable_identities(bound):
    """A private component cannot become executable authority through a forged identity."""
    create, workspace, scratch = bound
    tools = workspace.parent / ".ssh" / "bin"
    tools.mkdir(parents=True)
    executable = tools / "tool"
    executable.write_text("tool", encoding="utf-8")
    executable.chmod(0o755)
    details = executable.stat()
    request = create(
        environment={"TMPDIR": str(scratch), "PATH": str(tools)},
        executable_identities=(("tool", executable, executable, details.st_dev, details.st_ino),),
    )

    with pytest.raises(ValueError, match="cannot be an executable"):
        render(request, scratch)


def test_payload_policy_preserves_bound_aliases_without_writable_parent_grants(bound):
    """Approved target and read aliases never grant their parent directory writes."""
    create, workspace, scratch = bound
    target = workspace.parent / "target"
    target.mkdir()
    mappings = workspace.parent / "mappings"
    mappings.mkdir(mode=0o700)
    read_alias = mappings / "read"
    read_alias.symlink_to(target, target_is_directory=True)
    policy = render(
        create(
            read_roots=(target,),
            read_aliases=(read_alias,),
        ),
        scratch,
    )
    assert policy.count("allow rmix") == 7
    assert policy.count("allow rwlkmix") == 5
    metadata_rules = {line.strip() for line in policy.splitlines() if 'allow r "' in line}
    assert metadata_rules == {
        *(f'allow r "{_literal(str(path))}",' for path in RUNTIME_READ_FILES),
        f'allow r "{_literal("/etc/ssl/certs")}/",',
    }


@pytest.mark.parametrize("name", ['RULES [*]? "é"\nline.md', "} profile injected {", "@{HOME}.md"])
def test_payload_policy_encodes_instruction_names_without_policy_injection(bound, name):
    """Operator, newline, Unicode and variable syntax in filenames stays literal."""
    create, _, scratch = bound
    policy = render(create(protected_instruction_names=(name,)), scratch)
    assert name not in policy
    assert policy.count("profile ") == 1
    assert policy.count('" wkl,') == 11


@pytest.mark.parametrize("git_mode", ["none", "create", "write"])
def test_payload_policy_git_exception_preserves_nested_git_and_other_controls(bound, git_mode):
    """Only an explicit top-level Git grant changes that name's write protection."""
    create, workspace, scratch = bound
    git = workspace / ".git"
    if git_mode == "write":
        git.mkdir()
    request = create(
        git_create=git_mode == "create",
        write_roots=(workspace, git) if git_mode == "write" else (workspace,),
    )
    policy = render(request, scratch)
    prefix = "*/{,**/}" if git_mode != "none" else "{,**/}"
    assert prefix + "\\x2e\\x67\\x69\\x74" in policy
    assert "{,**/}\\x2e\\x6c\\x6f\\x6f\\x70" in policy
    assert "{,**/}\\x41\\x47\\x45\\x4e\\x54\\x53\\x2e\\x6d\\x64" in policy


def test_payload_policy_denies_private_names_in_every_granted_root(bound):
    """Runtime and request grants protect private data without blocking new scratch fixtures."""
    create, workspace, scratch = bound
    external = workspace.parent / "external"
    external.mkdir()
    runtime_roots = (Path("/usr"), Path("/usr/lib64"), Path("/lib64"))
    policy = render(
        create(read_roots=(external,), write_roots=(workspace, external)),
        scratch,
        runtime_roots=runtime_roots,
    )
    private = r".{[sS],\xc5\xbf}{[sS],\xc5\xbf}[hH]"
    for root in (*runtime_roots, workspace, external):
        prefix = _literal(str(root))
        assert f'deny "{prefix}/{{,**/}}{private}" rwklmx,' in policy
        assert f'deny "{prefix}/{{,**/}}.[cC][oO][nN][fF][iI][gG]/{{,**}}" rwklmx,' in policy
    assert f'deny "/{{,**/}}{private}" rwklmx,' not in policy
    assert f'deny "{_literal(str(_TEST_NATIVE_SCRATCH))}/{{,**/}}{private}" rwklmx,' not in policy
    assert _literal(str(scratch)) not in policy


def test_payload_policy_root_workspace_preserves_protected_name_scope(bound):
    """Root spelling cannot introduce a double separator that skips protected basenames."""
    create, _, scratch = bound
    policy = render(create(workspace=Path("/"), write_roots=()), scratch)
    assert 'deny "/{,**/}\\x41\\x47\\x45\\x4e\\x54\\x53\\x2e\\x6d\\x64" wkl,' in policy
    assert '"//{,**/}' not in policy


@pytest.mark.parametrize("root_kind", ["read", "write"])
def test_payload_policy_refuses_private_roots_before_rendering(bound, root_kind):
    """A protected private path cannot become an authorized policy subtree."""
    create, workspace, scratch = bound
    private = workspace / ".AWS"
    private.mkdir()
    request = create(**{root_kind + "_roots": (private,)})
    with pytest.raises(ValueError, match="Protected private data"):
        render(request, scratch)


@pytest.mark.parametrize("profile", ["", "bootstrap", "payload/child", "payload {", "é", "a" * 129])
def test_payload_policy_refuses_invalid_profile_names(bound, profile):
    """Names cannot inject attachment/profile syntax or reuse bootstrap identity."""
    create, _, scratch = bound
    with pytest.raises(ValueError, match="Invalid payload profile name"):
        render(create(), scratch, profile=profile)


def test_payload_policy_accepts_boundary_length_profile_name(bound):
    """The longest supported simple profile name renders without truncation."""
    create, _, scratch = bound
    profile = "p" * 128
    assert f"profile {profile} " in render(create(), scratch, profile=profile)


def test_payload_policy_refuses_replaced_authority(bound):
    """A directory replaced after binding prevents policy generation."""
    create, workspace, scratch = bound
    request = create()
    workspace.rename(workspace.with_name("old"))
    workspace.mkdir()
    with pytest.raises(ValueError, match="Policy request authority changed"):
        render(request, scratch)


def test_payload_policy_refuses_unbound_scratch(bound):
    """A caller cannot substitute an unapproved writable scratch directory."""
    create, _, scratch = bound
    with pytest.raises(ValueError, match="scratch is not bound"):
        render(create(), scratch.with_name("other"))


@pytest.mark.parametrize("lock", [Path("relative"), Path("/run/../cache.lock"), Path("/")])
def test_payload_policy_refuses_ambiguous_lock_names(bound, lock):
    """Cache-control denial requires an absolute unambiguous file spelling."""
    create, _, scratch = bound
    with pytest.raises(ValueError, match="cache lock must be absolute"):
        render(create(), scratch, cache_lock=lock)


def test_payload_policy_refuses_nul_in_trusted_paths(bound):
    """A malformed literal cannot terminate the parser's path token."""
    create, _, scratch = bound
    with pytest.raises(ValueError, match="cannot contain NUL"):
        render(create(), scratch, cache_lock=Path("/run/bad\x00lock"))


def test_payload_policy_ignores_source_environment_and_network_in_filename_authority(bound):
    """Opaque source, unrelated variables and network choices cannot inject file rules."""
    create, _, scratch = bound
    request = create()
    changed = replace(request, source="} profile injected {", network=True)
    assert render(request, scratch) == render(changed, scratch)


def test_payload_policy_accepts_bound_runtime_aliases_without_duplicates(bound):
    """The production runtime layout can include lib64 while retaining literal encoding."""
    create, _, scratch = bound
    policy = payload_policy(
        create(),
        scratch,
        Path("/cache"),
        "payload",
        runtime_roots=(Path("/usr"), Path("/lib64"), Path("/lib64")),
    )
    assert policy.count("allow rmix") == 4
    assert '"/\\x6c\\x69\\x62\\x36\\x34/{,**}"' in policy


@pytest.mark.parametrize(
    "roots",
    [(), (Path("/"),), (Path("relative"),), (Path("/usr/../home"),), (Path("/home/.ssh"),)],
)
def test_payload_policy_rejects_invalid_runtime_roots(bound, roots):
    """Malformed, whole-host and protected-private runtime grants cannot be rendered."""
    create, _, scratch = bound
    with pytest.raises(ValueError, match="Invalid native runtime roots"):
        payload_policy(create(), scratch, Path("/cache"), "payload", runtime_roots=roots)


@pytest.mark.parametrize(
    "directory,generation",
    [
        (Path("/"), "test"),
        (Path("/bad path"), "test"),
        (Path("/safe/../bad"), "test"),
        (Path("/safe"), "bad:name"),
        (Path("/safe"), "test"),
    ],
)
def test_runtime_policy_sources_bind_only_fixed_trusted_setup(directory, generation):
    """Trusted setup source has literal attachment and payload stacking, without loading policy."""
    from loop.execution.sandbox.linux.policy import runtime_policy_sources

    if directory != Path("/safe") or generation != "test":
        with pytest.raises(ValueError, match="trusted runtime"):
            runtime_policy_sources(directory, generation)
    else:
        policies, attachment = runtime_policy_sources(directory, generation)
        assert set(policies) == {""}
        assert set(policies[""]) == {"bootstrap"}
        assert b"change_profile -> &payload_*," in policies[""]["bootstrap"]
        assert b'profile loopgen_test "/safe/helper" flags=(attach_disconnected) {' in attachment
        assert b"change_profile -> &:test:bootstrap," in attachment


def test_session_scratch_policy_guards_future_private_names(bound):
    """Session scratch retains private-name denials even before those entries exist."""
    create, _, scratch = bound
    value = create(scratch_root=scratch)
    policy = render(value, scratch)

    assert _literal(str(_TEST_NATIVE_SCRATCH)) + "/{,**/}" in policy


def test_fresh_session_data_policy_keeps_private_guards_outside_scratch(bound):
    """Only the bound fresh scratch loses basename denials; workspace private rules remain."""
    create, workspace, scratch = bound
    value = create(scratch_root=scratch, scratch_data=True)
    policy = render(value, scratch)
    assert 'deny "' + _literal(str(_TEST_NATIVE_SCRATCH)) + "/{,**/}" not in policy
    assert _literal(str(workspace)) + "/{,**/}[lL][iI][bB][rR][aA][rR][yY]" in policy


def test_payload_hard_policy_refuses_runtime_overlap_and_denies_scratch_aliases(bound):
    """Exact hard policy dominates every data grant and refuses unaccounted baseline aliases."""
    create, workspace, scratch = bound
    with pytest.raises(ValueError, match="encompassing runtime root"):
        render(create(hard_denied_paths=(Path("/usr/share/secret"),)), scratch)
    conventional = scratch / linux_policy.SESSION_CONVENTIONAL_TMP_NAME
    protected = conventional / "secret"
    policy = render(
        create(
            scratch_root=scratch,
            scratch_data=True,
            hard_denied_paths=(protected, workspace / "secret"),
        ),
        scratch,
    )
    assert (
        f'deny "{_literal(str(linux_policy.NATIVE_CONVENTIONAL_TMP_PATH / "secret"))}{{,/**}}"'
        in policy
    )
    assert (
        f'deny "{_literal(str(_TEST_NATIVE_SCRATCH / protected.relative_to(scratch)))}{{,/**}}"'
        in policy
    )
    assert ".[eE][nN][vV]." in policy
    assert _literal(str(workspace)) in policy


@pytest.mark.parametrize("agent_data", [False, True])
@pytest.mark.parametrize("placement", ["parent", "scratch", "child"])
def test_application_protection_keeps_control_state_outside_agent_scratch(
    bound,
    agent_data,
    placement,
):
    """Physical application parents stay denied while only fresh scratch gets its own mount."""
    create, _, scratch = bound
    protected = {"parent": scratch.parent, "scratch": scratch, "child": scratch / "child"}[
        placement
    ]
    value = create(scratch_root=scratch, scratch_data=agent_data, protected_host_roots=(protected,))
    policy = render(value, scratch)
    native = _literal(str(_TEST_NATIVE_SCRATCH))
    assert f'deny "{native}{{,/**}}" rwklmx' not in policy
    assert f'deny "{native}/{{,**}}" rwklmx' not in policy
    explicit = render(replace(value, hard_denied_paths=(scratch.parent,)), scratch)
    assert f'deny "{native}{{,/**}}" rwklmx' in explicit
    if agent_data:
        assert (
            f'deny "{_literal(str(linux_policy.NATIVE_CONVENTIONAL_TMP_PATH))}{{,/**}}"' in explicit
        )


def test_environment_policy_compaction_retains_the_native_source_bound(bound, tmp_path):
    """Several long runtime roots remain representable without raising the compiler ceiling."""
    create, workspace, scratch = bound
    roots = tuple(tmp_path / (f"runtime-{index}-" + "x" * 48) for index in range(4))
    for root in roots:
        root.mkdir()
    # Compilation capacity is measured against fixed logical native path lengths, not the
    # enclosing test runner's potentially long application-data scratch ancestry.
    logical = Path("/fixture") / ("parent-" + "x" * 80)
    value = replace(
        create(read_roots=roots),
        workspace=logical,
        cwd=logical,
        read_roots=tuple(logical / root.name for root in roots),
        write_roots=(logical,),
        environment=(("TMPDIR", str(logical / "scratch")), ("PATH", "/usr/bin:/bin")),
    )
    source = render(value, logical / "scratch")
    assert len(source.encode()) <= MAX_SOURCE_BYTES
    assert 'deny "/{' in source
    assert 'deny "{/' not in source
    single = render(
        create(scratch_root=scratch, scratch_data=True),
        scratch,
        runtime_roots=(workspace,),
    )
    assert f'deny "{_literal(str(workspace))}/{{,**/}}{{.[eE][nN][vV],' in single


@pytest.mark.parametrize(
    "name",
    [
        ".env",
        ".env.",
        ".env.local",
        ".ENV.PRODUCTION",
        ".env.example",
        ".env.production.example",
        ".env.sample",
        ".env.template",
        ".env.ſample",
        ".env.Ŀample",
        ".env.\nexample",
        ".env.éexample",
        ".env.\texample",
        ".env.template.local",
        ".env.xsample",
        ".env.examplex",
        ".env.sampl",
        "ordinary",
    ],
)
def test_native_value_patterns_preserve_the_shared_basename_language(name):
    """Native suffix partitions preserve exact templates, including UTF-8 case-fold edges."""
    patterns = environment_value_patterns()
    matched = any(
        fnmatchcase(
            name.encode("utf-8").decode("latin1"),
            pattern.encode("ascii").decode("unicode_escape").replace("[^", "[!"),
        )
        for pattern in patterns
    )
    assert bool(matched) is is_environment_value(name)
