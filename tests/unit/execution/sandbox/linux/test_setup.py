"""Verify setup intent, exact input review and reuse of fixed native lifecycle owners."""

import hashlib
import importlib.util
import json
import os
import subprocess
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from loop.execution.sandbox.linux import setup as module
from loop.execution.sandbox.linux.host import HostFile

_PYTHON_FILES = {"loop-python": b"launcher", "python-path": b"/usr/bin/python3.14\n"}


def install_reviewed(action, generation, uid, gid, digest, contents):
    """Provide the complete interpreter selection for synthetic installation input."""
    catalog = {**_PYTHON_FILES, **contents} if action == "install" else contents
    return module.install_reviewed(action, generation, uid, gid, digest, catalog)


def bound(path, data=b"seed", mode=0o444):
    """Bind isolated collaborator authority without host discovery."""
    return SimpleNamespace(
        path=path,
        digest=hashlib.sha256(data).hexdigest(),
        identity=(1, 2, mode, 0, len(data), 1, 1),
        open_verified=lambda: nullcontext(10),
    )


@pytest.fixture
def terminal(monkeypatch, tmp_path):
    """Provide fixed ordinary terminal collaborators without launching system processes."""
    monkeypatch.setattr(
        module,
        "sys",
        SimpleNamespace(
            platform="linux",
            stdin=Mock(isatty=Mock(return_value=True)),
            stdout=Mock(isatty=Mock(return_value=True)),
        ),
    )
    monkeypatch.setattr(module.os, "getuid", lambda: 1000)
    monkeypatch.setattr(module.os, "getgid", lambda: 1000)
    root = tmp_path / "native"
    root.mkdir()
    (root / "management.json").write_bytes(b"record")
    monkeypatch.setattr(module, "_DIRECTORY", root)
    monkeypatch.setattr(
        module,
        "runtime_catalog",
        Mock(return_value=({"helper": b"helper"}, {"helper"}, {}, b"")),
    )
    monkeypatch.setattr(
        module,
        "bind_host_file",
        Mock(side_effect=lambda path, **options: bound(path)),
    )
    monkeypatch.setattr(module, "protected_path", lambda path, **_: path)
    original = (
        bound(Path("/original/management.json")),
        bound(Path("/original/loop_uninstall.py")),
    )
    monkeypatch.setattr(module, "uninstall_authority", Mock(return_value=original))
    monkeypatch.setattr(module, "selected_bubblewrap_bytes", Mock(return_value=b"helper"))
    monkeypatch.setattr(module, "partial_bubblewrap_bytes", Mock(return_value=b"helper"))
    monkeypatch.setattr(module, "require_reviewed_bubblewrap_bytes", Mock())
    monkeypatch.setattr(
        module,
        "select_setup_python",
        Mock(return_value=module.SetupPython(bound(Path("/usr/bin/python3.14")), {})),
    )
    process = Mock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(module.subprocess, "run", process)
    return process


@pytest.mark.parametrize("action", ["install", "uninstall"])
@pytest.mark.parametrize("decision", [True, False, None])
def test_manage_setup_exact_review_terminal_and_cleanup(terminal, action, decision):
    """Consent binds loader/input/original identity and cleans only its ordinary input afterward."""
    reviewed = []

    def review(description):
        """Inspect the concise user summary without exposing bound implementation details."""
        reviewed.append(description)
        expected = "Linux sandbox installation" if action == "install" else "Linux sandbox removal"
        assert description.startswith(expected)
        assert "Administrator authentication may be requested next." in description
        assert "SHA256" not in description
        assert "Command:" not in description
        assert "/usr/bin/" not in description
        if action == "install":
            assert "No system packages are installed." in description
        else:
            assert "Sandboxed commands will stay unavailable" in description
        return decision

    assert module.manage_setup(action, review, main_app=True) is (decision is True)
    assert module.selected_bubblewrap_bytes.call_count == (1 if action == "install" else 0)
    assert module.runtime_catalog.call_args.kwargs == {
        "helper_bytes": b"helper" if action == "install" else None,
        "management_only": action == "uninstall",
    }
    if decision is True:
        argv = terminal.call_args.args[0]
        assert argv[:4] == ["/usr/bin/sudo", "--", "/bin/sh", "-c"]
        assert argv[6] == "/usr/bin/python3.14"
        assert terminal.call_args.kwargs["env"] == {"PATH": "/usr/bin:/bin", "LC_ALL": "C"}
        assert terminal.call_args.kwargs["check"] is False
        assert terminal.call_args.kwargs["timeout"] == 120
        assert "stderr" not in terminal.call_args.kwargs
        assert terminal.call_args.kwargs["stdin"].closed
    else:
        terminal.assert_not_called()
    assert module.bind_host_file.call_args_list[0].kwargs == {"system_elevation": True}
    assert module.bind_host_file.call_args_list[1].kwargs == {}
    assert len(reviewed) == 1


def test_manage_setup_import_namespace_does_not_follow_app_name(terminal, monkeypatch):
    """An app rename cannot redirect the authenticated setup package snapshot."""
    monkeypatch.setattr(module.constants, "APP_NAME", "renamed-app")
    package_files = Mock(wraps=module.files)
    monkeypatch.setattr(module, "files", package_files)

    assert module.manage_setup("uninstall", Mock(return_value=False), main_app=True) is False

    package_files.assert_called_once_with(module.PACKAGE_NAMESPACE)
    terminal.assert_not_called()


def test_manage_setup_rejects_unavailable_bubblewrap_before_consent(terminal):
    """An unsupported host cannot approve setup without a fixed selected helper."""
    module.selected_bubblewrap_bytes.side_effect = OSError("No qualified Bubblewrap")
    review = Mock()
    with pytest.raises(OSError, match="No qualified Bubblewrap"):
        module.manage_setup("install", review, main_app=True)
    review.assert_not_called()
    module.runtime_catalog.assert_not_called()
    terminal.assert_not_called()


def test_manage_setup_reuses_prefetched_helper_for_refresh(terminal):
    """A prepared replacement is checked but never downloaded after old removal."""
    assert module.manage_setup(
        "install",
        Mock(return_value=True),
        main_app=True,
        helper_bytes=b"helper",
    )
    module.selected_bubblewrap_bytes.assert_not_called()
    module.require_reviewed_bubblewrap_bytes.assert_called_once_with(b"helper")


def test_manage_setup_reviews_exact_managed_runtime_bytes(terminal):
    """Consent sees the runtime choice and binds both sidecars to the protected request."""
    runtime = {name: b"python" for name in module.MANAGED_PYTHON_LIMITS}
    review = Mock(return_value=True)

    def run(argv, **kwargs):
        stream = kwargs["stdin"]
        executable = stream.read(int(argv[8]))
        library = stream.read(int(argv[10]))
        request = stream.read()
        assert hashlib.sha256(executable).hexdigest() == argv[7]
        assert hashlib.sha256(library).hexdigest() == argv[9]
        assert hashlib.sha256(request).hexdigest() == argv[11]
        contents = json.loads(request)["contents"]
        for name, data in runtime.items():
            assert hashlib.sha256(data).hexdigest() == contents[name]
        return SimpleNamespace(returncode=0)

    terminal.side_effect = run

    assert module.manage_setup(
        "install",
        review,
        main_app=True,
        interpreter=module.SetupPython(None, runtime),
    )
    assert "verified Loop-managed Python 3.14" in review.call_args.args[0]


def test_manage_setup_refuses_incomplete_managed_runtime(terminal):
    """A missing interpreter member is refused before review."""
    review = Mock()

    with pytest.raises(ValueError, match="managed Python inventory"):
        module.manage_setup(
            "install",
            review,
            main_app=True,
            interpreter=module.SetupPython(None, {}),
        )

    review.assert_not_called()
    terminal.assert_not_called()


@pytest.mark.parametrize(
    ("action", "selected"),
    [("uninstall", False), ("install", False), ("install", True)],
)
def test_manage_setup_preserves_partial_managed_receiver_until_checked_cleanup(
    terminal,
    monkeypatch,
    action,
    selected,
):
    """Use the same reviewed runtime for partial removal before a system-only install."""
    (module._DIRECTORY / "management.json").unlink()
    reservations = module._DIRECTORY / "reservations"
    reservations.mkdir()
    (reservations / "native_saved").write_bytes(b"capacity")
    (module._DIRECTORY / module.MANAGED_PYTHON_DIRECTORY).mkdir()
    monkeypatch.setattr(module, "protected_path", lambda path, **kwargs: path)
    monkeypatch.setattr(module, "generation_limits", Mock(return_value=(1, 1)))
    runtime = {name: b"python" for name in module.MANAGED_PYTHON_LIMITS}
    prepare = Mock(return_value=runtime)
    monkeypatch.setattr(module, "prepare_receiver_python", prepare)
    review = Mock(return_value=True)

    if action == "uninstall":
        assert module.manage_setup(action, review, main_app=True)
        prepare.assert_called_once_with(recovery=True)
    elif selected:
        assert module.manage_setup(
            action,
            review,
            main_app=True,
            interpreter=module.SetupPython(None, runtime),
        )
        prepare.assert_not_called()
    else:
        with pytest.raises(ValueError, match="/sandbox refresh"):
            module.manage_setup(action, review, main_app=True)
        terminal.assert_not_called()


def test_manage_setup_refuses_aliased_python_bootstrap_parent(terminal, monkeypatch):
    """Do not stage privileged data under an untrusted parent."""
    monkeypatch.setattr(module, "protected_path", lambda path, **_: path / "alias")
    review = Mock()

    with pytest.raises(ValueError, match="bootstrap parent aliases"):
        module.manage_setup("install", review, main_app=True)

    review.assert_not_called()
    terminal.assert_not_called()


def test_partial_uninstall_uses_staged_helper_without_archive(terminal, monkeypatch):
    """A retained partial generation can be reviewed for removal while offline."""
    (module._DIRECTORY / "management.json").unlink()
    reservations = module._DIRECTORY / "reservations"
    reservations.mkdir()
    (reservations / "native_saved").write_bytes(b"capacity")
    monkeypatch.setattr(module, "protected_path", lambda path, **kwargs: path)
    monkeypatch.setattr(module, "generation_limits", Mock(return_value=(1, 1)))
    module.selected_bubblewrap_bytes.side_effect = OSError("archive unavailable")
    assert module.manage_setup("uninstall", Mock(return_value=True), main_app=True)
    module.selected_bubblewrap_bytes.assert_not_called()
    module.partial_bubblewrap_bytes.assert_called_once_with(module._DIRECTORY)


@pytest.mark.parametrize(
    "case",
    ["library", "stdin", "stdout", "platform", "action", "root", "group"],
)
def test_manage_setup_refuses_before_review(terminal, monkeypatch, case):
    """Library, headless, unsupported and privileged identities cannot request elevation."""
    main_app = case != "library"
    if case in {"stdin", "stdout"}:
        monkeypatch.setattr(getattr(module.sys, case), "isatty", lambda: False)
    if case == "platform":
        monkeypatch.setattr(module.sys, "platform", "darwin")
    if case in {"root", "group"}:
        monkeypatch.setattr(module.os, "getuid" if case == "root" else "getgid", lambda: 0)
    review = Mock()
    with pytest.raises((ValueError, OSError), match="terminal|unavailable|ordinary"):
        module.manage_setup("invalid" if case == "action" else "install", review, main_app=main_app)
    review.assert_not_called()
    terminal.assert_not_called()


@pytest.mark.parametrize("decision", [True, False, None])
def test_manage_uninstall_reviews_current_package_instead_of_retained_entry(terminal, decision):
    """Start authenticated uninstall code with the original record decision bound."""
    review = Mock(return_value=decision)
    assert module.manage_setup("uninstall", review, main_app=True) is (decision is True)
    description = review.call_args.args[0]
    assert description.startswith("Linux sandbox removal")
    assert "SHA256" not in description
    assert "Command:" not in description
    if decision is True:
        argv = terminal.call_args.args[0]
        assert argv[-5] == "uninstall"
        assert argv[-1] == module.uninstall_authority.return_value[0].digest
        assert argv[3] == "-c"
    else:
        terminal.assert_not_called()


@pytest.mark.parametrize("action", ["install", "uninstall"])
def test_manage_setup_reviews_retained_partial_generation(terminal, monkeypatch, action):
    """Review binds the original reserved generation for partial setup or removal."""
    record = module._DIRECTORY / "management.json"
    record.unlink()
    reservations = module._DIRECTORY / "reservations"
    reservations.mkdir()
    (reservations / ("native_" + "a" * 32)).write_bytes(b"capacity")
    monkeypatch.setattr(module, "protected_path", lambda path, **kwargs: path)
    monkeypatch.setattr(module, "generation_limits", Mock(return_value=(1, 1)))
    assert module.manage_setup(action, lambda description: True, main_app=True)
    assert terminal.call_args.args[0][-4] == "native_" + "a" * 32


def test_manage_setup_uses_fresh_generation_with_empty_capacity(terminal, monkeypatch):
    """An empty retained capacity directory does not supply stale generation identity."""
    (module._DIRECTORY / "management.json").unlink()
    (module._DIRECTORY / "reservations").mkdir()
    monkeypatch.setattr(module, "protected_path", lambda path, **kwargs: path)
    assert module.manage_setup("install", Mock(return_value=True), main_app=True)
    assert terminal.call_args.args[0][-4].startswith("native_")


@pytest.mark.parametrize("case", ["alias", "multiple"])
def test_manage_setup_refuses_ambiguous_partial_capacity(terminal, monkeypatch, case):
    """Review cannot proceed when pre-record capacity is aliased or ambiguous."""
    (module._DIRECTORY / "management.json").unlink()
    reservations = module._DIRECTORY / "reservations"
    reservations.mkdir()
    (reservations / ("native_" + "a" * 32)).write_bytes(b"capacity")
    if case == "alias":
        monkeypatch.setattr(module, "protected_path", lambda path, **kwargs: path.parent)
    else:
        monkeypatch.setattr(module, "protected_path", lambda path, **kwargs: path)
        (reservations / ("native_" + "b" * 32)).write_bytes(b"capacity")
    with pytest.raises(ValueError, match="aliases|Ambiguous"):
        module.manage_setup("uninstall", Mock(return_value=True), main_app=True)
    terminal.assert_not_called()


@pytest.mark.parametrize("case", ["changed", "timeout", "nonzero", "size"])
def test_manage_setup_changed_or_failed_handoff(terminal, monkeypatch, case):
    """Decision drift and bounded system failures never retry or claim setup success."""
    if case == "changed":
        original = module.uninstall_authority.return_value
        module.uninstall_authority.side_effect = [original, (bound(Path("/changed")), original[1])]
    elif case == "timeout":
        terminal.side_effect = subprocess.TimeoutExpired("sudo", 120)
    elif case == "nonzero":
        terminal.return_value.returncode = 1
    else:
        monkeypatch.setattr(module.json, "dumps", lambda *a, **k: "x" * (34 * 1024 * 1024 + 1))
    with pytest.raises((ValueError, OSError), match="changed|expired|failed|exceeds"):
        module.manage_setup("install", lambda text: True, main_app=True)
    assert terminal.call_count <= 1


@pytest.fixture
def administrator(tmp_path, monkeypatch, logical_admission_sources):
    """Provide an isolated fixed-root lifecycle with public collaborators and real file effects."""
    root = tmp_path / "libexec/loop/native"
    (tmp_path / "libexec").mkdir()
    (tmp_path / "libexec").chmod(0o755)
    monkeypatch.setattr(module, "_DIRECTORY", root)
    monkeypatch.setattr(module, "SYSTEM_RUNTIME_DIRECTORY", tmp_path)
    render_policy = module.runtime_policy_sources
    monkeypatch.setattr(
        module,
        "runtime_policy_sources",
        lambda directory, generation: render_policy(
            logical_admission_sources(directory),
            generation,
        ),
    )
    monkeypatch.setattr(module.os, "getuid", lambda: 0)
    read_text = Path.read_text
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda path, *a, **k: (
            "0 0 4294967295" if str(path) == "/proc/self/uid_map" else read_text(path, *a, **k)
        ),
    )
    monkeypatch.setattr(module, "protected_path", lambda path, **k: path)
    monkeypatch.setattr(module, "_remove_boot_unit", Mock())
    monkeypatch.setattr(module, "validate_generation_catalog", Mock())
    monkeypatch.setattr(module, "partial_bubblewrap_bytes", Mock(return_value=b"helper"))

    def reviewed(data):
        """Model an exact selected helper digest at the privileged boundary."""
        if data != b"helper":
            raise ValueError("Reviewed system helper changed.")

    monkeypatch.setattr(module, "require_reviewed_bubblewrap_bytes", Mock(side_effect=reviewed))

    def bind(path):
        """Read real isolated bytes through a pinned descriptor for scaffold validation."""
        data = path.read_bytes()
        return SimpleNamespace(
            path=path,
            digest=hashlib.sha256(data).hexdigest(),
            identity=(1, 2, path.stat().st_mode, 0, len(data), 1, 1),
            open_verified=lambda: path.open("rb"),
        )

    # HostFile descriptors are integers; keep only their public contract in this collaborator.
    from contextlib import contextmanager

    def bind_integer(path):
        """Expose the normal integer descriptor contract for real isolated scaffold files."""
        value = bind(path)

        @contextmanager
        def opened():
            """Close each isolated file descriptor after use."""
            with path.open("rb") as stream:
                yield stream.fileno()

        value.open_verified = opened
        return value

    monkeypatch.setattr(module, "bind_host_file", bind_integer)

    def reserve(directory, lock, generation):
        """Publish a disposable reservation through the mocked public reservation boundary."""
        path = directory / generation
        path.write_bytes(b"reservation")
        return bind_integer(path)

    monkeypatch.setattr(module, "reserve_generation", Mock(side_effect=reserve))

    def stage(directory, contents, executable, lock):
        """Return bound requested slice through the public immutable staging boundary."""
        return {name: HostFile(directory / name, (), "") for name in contents}

    monkeypatch.setattr(module, "stage_generation_files", Mock(side_effect=stage))
    monkeypatch.setattr(module, "install_generation", Mock())
    monkeypatch.setattr(module, "verify_uninstalled", Mock())
    monkeypatch.setattr(
        module,
        "uninstall_authority",
        Mock(return_value=(bound(root / "management.json"), bound(root / "loop_uninstall.py"))),
    )
    return root


def test_install_reviewed_requires_the_protected_python_launcher(administrator):
    """The privileged owner refuses an incomplete runtime before publishing native files."""
    with pytest.raises(ValueError, match="lacks its protected Python launcher"):
        module.install_reviewed("install", "generation", 1000, 1000, "", {"helper": b"helper"})

    assert not administrator.exists()


def test_install_reviewed_rechecks_fixed_helper_before_mutation(administrator):
    """Privileged setup refuses a helper changed since the ordinary user's review."""
    module.require_reviewed_bubblewrap_bytes.side_effect = ValueError("Bubblewrap is unfixed")
    with pytest.raises(ValueError, match="unfixed"):
        install_reviewed("install", "generation", 1000, 1000, "", {"helper": b"helper"})
    assert not administrator.exists()
    module.install_generation.assert_not_called()


def test_install_reviewed_stages_only_the_managed_interpreter_as_executable(administrator):
    """Publish the reviewed interpreter with execute permission and the library as data."""
    runtime = {name: b"python" for name in module.MANAGED_PYTHON_LIMITS}

    install_reviewed("install", "generation", 1000, 1000, "", {"helper": b"helper", **runtime})

    contents, executables = module.install_generation.call_args.args[3:5]
    assert {name: contents[name] for name in runtime} == runtime
    assert executables & runtime.keys() == {module.MANAGED_PYTHON_EXECUTABLE}


@pytest.mark.parametrize("projected", [False, True])
def test_install_reviewed_stages_portable_sources(administrator, projected):
    """Retain reviewed sources and stage checked bytecode for the installing interpreter."""
    name = "loop/example.py"
    contents = {"helper": b"helper", name: b"VALUE = 42\n", "loop/policy.toml": b"enabled = true\n"}
    if projected:
        contents["workspace-view"] = b"reviewed native helper"
    install_reviewed("install", "generation", 1000, 1000, "", contents)

    staged = module.install_generation.call_args.args[3]
    cache_name = importlib.util.cache_from_source(name, optimization="")
    assert set(staged) - set(contents) - _PYTHON_FILES.keys() == {
        "loopgen_generation.slice",
        "management.lock",
        "compiler.lock",
        "reservations/generation",
        "python-bytecode.json",
        cache_name,
    }
    assert all(staged[name] == data for name, data in contents.items())
    bytecode = staged[cache_name]
    assert bytecode[:4] == importlib.util.MAGIC_NUMBER
    assert int.from_bytes(bytecode[4:8], "little") == 3
    assert bytecode[8:16] == importlib.util.source_hash(contents[name])
    assert next(iter(staged)) == "python-bytecode.json"
    assert module.install_generation.call_args.args[0].output_view is projected


def test_install_reviewed_fixed_scaffolding_and_repeat(administrator):
    """Fresh setup composes the existing owners and only exact shared scaffolding can be reused."""
    install_reviewed("install", "generation", 1000, 1000, "", {"helper": b"helper"})
    assert (administrator / "management.lock").read_bytes() == b"Loop native management\n"
    assert module.install_generation.call_count == 1
    assert module.install_generation.call_args.args[0].uid == 1000
    # Model completed removal while retaining the protected shared scaffolding.
    (administrator / "reservations/generation").unlink()
    install_reviewed("install", "generation", 1000, 1000, "", {"helper": b"helper"})
    assert module.install_generation.call_count == 2


def test_install_reviewed_cleans_unrecorded_partial_generation(administrator, monkeypatch):
    """An existing reviewed reservation triggers cleanup before a fresh reservation."""
    install_reviewed("install", "generation", 1000, 1000, "", {"helper": b"helper"})
    partial = administrator / "reservations/generation"
    monkeypatch.setattr(module, "generation_limits", Mock(return_value=(1, 1)))

    def cleanup(*args):
        """Model completed checked cleanup of the exact retained reservation."""
        assert args[0].generation == "generation"
        assert args[0].reservation.path == partial
        partial.unlink()

    owner = Mock(side_effect=cleanup)
    monkeypatch.setattr(module, "clean_unrecorded_installation", owner)
    install_reviewed("install", "generation", 1000, 1000, "", {"helper": b"helper"})
    owner.assert_called_once()
    assert module.install_generation.call_count == 2


def test_install_reviewed_refuses_a_different_retained_reservation(administrator):
    """Fresh setup cannot silently replace another generation's held capacity."""
    install_reviewed("install", "generation", 1000, 1000, "", {"helper": b"helper"})
    with pytest.raises(ValueError, match="reservation differs from reviewed generation"):
        install_reviewed("install", "other", 1000, 1000, "", {"helper": b"helper"})
    assert module.install_generation.call_count == 1


def test_install_reviewed_cleans_recorded_partial_state(administrator, monkeypatch):
    """Install checks the reviewed original record and removes it before staging."""
    administrator.mkdir(parents=True)
    administrator.parent.chmod(0o755)
    administrator.chmod(0o755)
    record = administrator / "management.json"
    entry = administrator / "loop_uninstall.py"
    record.write_bytes(b"record")
    entry.write_bytes(b"entry")
    record.chmod(0o444)
    entry.chmod(0o555)
    authority = module.bind_host_file(record)
    exported = module.bind_host_file(entry)
    monkeypatch.setattr(module, "uninstall_authority", Mock(return_value=(authority, exported)))

    def uninstall(path, deadline, **kwargs):
        """Model completion of the checked native teardown collaborator."""
        assert path == record
        record.unlink()
        entry.unlink()

    monkeypatch.setattr(module, "uninstall_generation", Mock(side_effect=uninstall))
    install_reviewed("install", "generation", 1000, 1000, authority.digest, {"helper": b"helper"})
    module.uninstall_generation.assert_called_once()
    module.install_generation.assert_called_once()


def test_install_reviewed_refuses_changed_recorded_partial_authority(administrator, monkeypatch):
    """Install refuses a saved record that differs from the reviewed removal decision."""
    administrator.mkdir(parents=True)
    record = administrator / "management.json"
    record.write_bytes(b"record")
    record.chmod(0o444)
    monkeypatch.setattr(
        module,
        "uninstall_authority",
        Mock(return_value=(module.bind_host_file(record), module.bind_host_file(record))),
    )
    owner = Mock()
    monkeypatch.setattr(module, "uninstall_generation", owner)
    with pytest.raises(ValueError, match="Reviewed partial installation authority changed"):
        install_reviewed("install", "generation", 1000, 1000, "wrong", {"helper": b"helper"})
    owner.assert_not_called()


def test_uninstall_retry_verifies_absence_after_record_removal(administrator, monkeypatch):
    """A repeated uninstall proves final absence when its record is already gone."""
    verified = Mock()
    monkeypatch.setattr(module, "verify_uninstalled", verified)
    monkeypatch.setattr(module.time, "monotonic", lambda: 10)
    install_reviewed("uninstall", "ignored", 1000, 1000, "", {})
    verified.assert_called_once_with(administrator, 15)
    module.uninstall_authority.assert_not_called()
    with pytest.raises(ValueError, match="authority disappeared"):
        install_reviewed("uninstall", "ignored", 1000, 1000, "digest", {})
    install_reviewed("install", "generation", 1000, 1000, "", {"helper": b"helper"})
    (administrator / "reservations/generation").unlink()
    install_reviewed("uninstall", "ignored", 1000, 1000, "", {})
    assert verified.call_count == 3


def test_uninstall_cleans_reviewed_unrecorded_installation(administrator, monkeypatch):
    """Uninstall removes an authenticated reserved stage even before record publication."""
    install_reviewed("install", "generation", 1000, 1000, "", {"helper": b"helper"})
    partial = administrator / "reservations/generation"
    monkeypatch.setattr(module, "generation_limits", Mock(return_value=(1, 1)))

    def cleanup(config, *args):
        """Model checked removal of the exact reviewed generation."""
        assert config.generation == "generation"
        assert config.reservation.path == partial
        partial.unlink()

    owner = Mock(side_effect=cleanup)
    monkeypatch.setattr(module, "clean_unrecorded_installation", owner)
    install_reviewed("uninstall", "generation", 1000, 1000, "", {"helper": b"helper"})
    owner.assert_called_once()
    module.verify_uninstalled.assert_called()
    assert not partial.exists()


@pytest.mark.parametrize(
    "case",
    [
        "previous-interpreter",
        "incorrect-mode",
        "aliased-record",
        "oversized-record",
        "wrong-schema",
        "missing-fields",
        "non-text-tag",
        "unsafe-tag",
        "different-source",
        "wrong-bytecode-map",
        "missing-bytecode",
        "non-text-bytecode",
        "invalid-bytecode",
    ],
)
def test_unrecorded_setup_recovers_the_original_python_cache(administrator, monkeypatch, case):
    """Recover the exact recorded bytes without recompiling for the current Python."""
    source = "loop/example.py"
    contents = {"helper": b"helper", source: b"VALUE = 42\n"}
    install_reviewed("install", "generation", 1000, 1000, "", contents)
    created = module.install_generation.call_args.args[3]
    record = administrator / "python-bytecode.json"
    value = json.loads(created[record.name])
    value["tag"] = "cpython-previous"
    updates = {
        "non-text-tag": {"tag": 1},
        "unsafe-tag": {"tag": "../other"},
        "different-source": {"sources": {}},
        "wrong-bytecode-map": {"bytecode": []},
        "missing-bytecode": {"bytecode": {}},
        "non-text-bytecode": {"bytecode": {source: 42}},
        "invalid-bytecode": {"bytecode": {source: "bad hex"}},
    }
    value.update(updates.get(case, {}))
    if case == "missing-fields":
        del value["tag"]
    data = json.dumps([] if case == "wrong-schema" else value).encode()
    record.write_bytes(data)
    record.chmod(0o400 if case == "incorrect-mode" else 0o444)
    if case == "oversized-record":
        monkeypatch.setattr(module, "MAX_RETAINED_BYTES", 1)
    if case == "aliased-record":
        original = module.bind_host_file

        def rebind(path):
            """Model a protected spelling resolving to a different role."""
            bound_file = original(path)
            if path == record:
                bound_file.path = record.with_name("different.json")
            return bound_file

        monkeypatch.setattr(module, "bind_host_file", rebind)
    monkeypatch.setattr(module, "generation_limits", Mock(return_value=(1, 1)))
    cleanup = Mock()
    monkeypatch.setattr(module, "clean_unrecorded_installation", cleanup)

    if case == "previous-interpreter":
        install_reviewed("uninstall", "generation", 1000, 1000, "", contents)
        recovered = cleanup.call_args.args[3]
        cache_name = "loop/__pycache__/example.cpython-previous.pyc"
        assert recovered == {
            **contents,
            record.name: data,
            cache_name: bytes.fromhex(value["bytecode"][source]),
        }
    else:
        with pytest.raises(ValueError, match="Python cache record|non-hexadecimal"):
            install_reviewed("uninstall", "generation", 1000, 1000, "", contents)
        cleanup.assert_not_called()


@pytest.mark.parametrize("case", ["record-conflict", "cache-conflict", "invalid-source", "no-tag"])
def test_install_reviewed_rejects_invalid_generated_bytecode_inputs(
    administrator,
    monkeypatch,
    case,
):
    """Build only derived cache data and support interpreters without a cache tag."""
    name = "loop/example.py"
    contents = {"helper": b"helper", name: b"VALUE = 42\n"}
    if case == "record-conflict":
        contents["python-bytecode.json"] = b"unexpected"
    elif case == "cache-conflict":
        contents[importlib.util.cache_from_source(name, optimization="")] = b"unexpected"
    elif case == "invalid-source":
        contents[name] = b"VALUE =\n"
    else:
        monkeypatch.setattr(module.sys.implementation, "cache_tag", None)
        install_reviewed("install", "generation", 1000, 1000, "", contents)
        assert "python-bytecode.json" not in module.install_generation.call_args.args[3]
        return

    with pytest.raises(ValueError, match="conflicts with|could not be compiled"):
        install_reviewed("install", "generation", 1000, 1000, "", contents)
    assert not administrator.exists()


@pytest.mark.parametrize("case", ["alias", "multiple", "generation", "helper"])
def test_uninstall_refuses_changed_unrecorded_reservation(administrator, monkeypatch, case):
    """A pre-record uninstall refuses changed capacity, identity, or reviewed helper bytes."""
    install_reviewed("install", "generation", 1000, 1000, "", {"helper": b"helper"})
    reservations = administrator / "reservations"
    monkeypatch.setattr(module, "generation_limits", Mock(return_value=(1, 1)))
    if case == "alias":
        monkeypatch.setattr(
            module,
            "protected_path",
            lambda path, **kwargs: path.parent if path == reservations else path,
        )
    elif case == "multiple":
        (reservations / "another").write_bytes(b"capacity")
    elif case == "helper":
        module.partial_bubblewrap_bytes.return_value = b"changed"
    with pytest.raises(ValueError, match="aliases|Ambiguous|generation changed|helper changed"):
        install_reviewed(
            "uninstall",
            "other" if case == "generation" else "generation",
            1000,
            1000,
            "",
            {"helper": b"helper"},
        )


@pytest.mark.parametrize(
    "case",
    [
        "uid",
        "mapping",
        "action",
        "user",
        "group",
        "helper",
        "record",
        "directory",
        "inventory",
        "lock",
        "writable",
        "reservation",
    ],
)
def test_install_reviewed_refuses_changed_fixed_authority(administrator, monkeypatch, case):
    """Root setup refuses privilege, input and scaffold drift without weakening lifecycle checks."""
    if case == "uid":
        monkeypatch.setattr(module.os, "getuid", lambda: 1000)
    elif case == "mapping":
        monkeypatch.setattr(Path, "read_text", lambda *a, **k: "0 1000 1")
    elif case in {"directory", "reservation"}:
        target = administrator if case == "directory" else administrator / "reservations"
        monkeypatch.setattr(
            module,
            "protected_path",
            lambda path, **k: Path("/alias") if path == target else path,
        )
    elif case in {"inventory", "lock", "writable"}:
        administrator.mkdir(parents=True)
        administrator.parent.chmod(0o755)
        administrator.chmod(0o755)
        if case == "inventory":
            (administrator / "unknown").write_bytes(b"x")
        else:
            path = administrator / "management.lock"
            path.write_bytes(b"changed" if case == "lock" else b"Loop native management\n")
            path.chmod(0o444 if case == "lock" else 0o644)
    with pytest.raises(
        (PermissionError, ValueError),
        match="administrator|identity|helper|replacement|alias|partial|private files|lock",
    ):
        install_reviewed(
            "bad" if case == "action" else "install",
            "generation",
            0 if case == "user" else 1000,
            0 if case == "group" else 1000,
            "digest" if case == "record" else "",
            {"helper": b"drift" if case == "helper" else b"helper"},
        )
    module.install_generation.assert_not_called()


@pytest.mark.parametrize("changed", [False, True])
def test_install_reviewed_uninstall_uses_exact_original_record(administrator, monkeypatch, changed):
    """Authenticated current owner removes only the freshly reviewed original generation."""
    administrator.mkdir(parents=True)
    (administrator / "management.json").write_bytes(b"original")
    retire = Mock()
    monkeypatch.setattr(module, "uninstall_generation", retire)
    monkeypatch.setattr(module.time, "monotonic", lambda: 10)
    digest = module.uninstall_authority.return_value[0].digest
    if changed:
        with pytest.raises(ValueError, match="uninstall authority changed"):
            install_reviewed("uninstall", "ignored", 1000, 1000, "changed", {})
        retire.assert_not_called()
    else:
        install_reviewed("uninstall", "ignored", 1000, 1000, digest, {})
        retire.assert_called_once_with(administrator / "management.json", 15)
    module.reserve_generation.assert_not_called()


def test_install_reviewed_restrictive_umask_and_parent_alias(administrator, monkeypatch):
    """Grant fresh files fixed reads and reject aliased parents before creation."""
    previous = os.umask(0o077)
    try:
        install_reviewed("install", "generation", 1000, 1000, "", {"helper": b"helper"})
    finally:
        os.umask(previous)
    assert administrator.stat().st_mode & 0o777 == 0o755
    assert (administrator / "management.lock").stat().st_mode & 0o777 == 0o444
    monkeypatch.setattr(module, "protected_path", lambda path, **k: Path("/alias"))
    with pytest.raises(ValueError, match="parent aliases"):
        install_reviewed("install", "other", 1000, 1000, "", {"helper": b"helper"})


def test_install_reviewed_refuses_inaccessible_existing_runtime(administrator):
    """Preexisting private directory permissions cannot produce inaccessible receiver authority."""
    administrator.mkdir(parents=True, mode=0o700)
    with pytest.raises(ValueError, match="read/traversal"):
        install_reviewed("install", "generation", 1000, 1000, "", {"helper": b"helper"})
    assert administrator.stat().st_mode & 0o777 == 0o700
    module.reserve_generation.assert_not_called()


@pytest.mark.parametrize(
    "payload",
    [
        {"errors": ["live state", "live state", "closure refused"]},
        {"errors": []},
        {"errors": ["control\x1b"]},
        {"errors": [1]},
        {"errors": ["x" * 161]},
        {"errors": ["x"] * 17},
        {"errors": "wrong"},
        {"extra": []},
        [],
        None,
        b"not json",
        b"x" * 4097,
        b"\xff",
    ],
)
def test_manage_setup_transports_only_bounded_owner_diagnostics(terminal, payload):
    """Preserve failure owners and generalize malformed or excessive output."""

    def fail(argv, **options):
        """Write the privileged result to its inherited stdout descriptor."""
        options["stdout"].write(
            payload if isinstance(payload, bytes) else json.dumps(payload).encode(),
        )
        return SimpleNamespace(returncode=1)

    terminal.side_effect = fail
    if isinstance(payload, dict) and payload.get("errors") == [
        "live state",
        "live state",
        "closure refused",
    ]:
        with pytest.raises(ExceptionGroup) as raised:
            module.manage_setup("install", lambda text: True, main_app=True)
        assert [str(error) for error in raised.value.exceptions] == [
            "live state",
            "closure refused",
            "Inspect /sandbox status; resolve the refusal, then retry the action.",
        ]
    else:
        with pytest.raises(OSError, match="Administrator setup failed"):
            module.manage_setup("install", lambda text: True, main_app=True)
