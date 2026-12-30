# Shared values and paths

[Wiki](README.md) · [Workspace](workspace.md)

## Contract

A holder has stable object identity and a replaceable value. `from_value` returns an existing instance of the requested class, including subclasses, or constructs that class. Individual reads, assignments and replacements synchronize on the holder. Equality and ordering compare independently obtained snapshots. Holders are unhashable.

`update(fn)` transforms and coerces under one reentrant lock and returns the stored replacement. `compare_and_set(expected, value)` snapshots a holder supplied as `expected` before locking the target. It compares by value, coerces only on a match and reports success as a Boolean. A failed comparison leaves the value untouched. A failing transformation or coercion must not publish the candidate. Keep callbacks short. A separate read and write, including `holder.value += 1`, cannot implement an atomic increment.

## Acceptance

| Scenario | Required observation | Enforcement | Checks |
| --- | --- | --- | --- |
| `values.atomic` | Increment a shared integer with concurrent updates. Keep every increment. Fail a conditional replacement and retain the old value. | [value holder](../../src/loop/utils/value_holder.py) | [integration · value holder](../../tests/integration/utils/test_value_holder.py "test_update_is_atomic_across_concurrent_workers"), [unit · value holder](../../tests/unit/utils/test_value_holder.py) |
| `values.path` | Retarget a holder during path I/O. Complete the original operation against its snapshot and use the new path for the next operation. | [value holder](../../src/loop/utils/value_holder.py) | [unit · value holder](../../tests/unit/utils/test_value_holder.py "test_path_holder_derived_paths_are_path_snapshots"), [integration · value holder](../../tests/integration/utils/test_value_holder.py) |

## Implementation and limits

Import the holders from `loop.utils`. The `value` property, `get()` and `set(value)` access the same stored object. A snapshot of a mutable value is a reference. The lock protects access to the slot and cannot undo in-place changes by a callback. Ordinary assignment coerces and validates before acquiring the lock for publication. Copies and restored pickles use independent locks.

`ValueHolder` preserves its input. `StrValueHolder`, `IntValueHolder`, `FloatValueHolder` and `BoolValueHolder` apply the corresponding built-in conversion before validation, including at construction. Thus `"false"` becomes true. Integers also support the index protocol. Holders do not implement general arithmetic. For example, `IntValueHolder(1) == True` follows Python value equality. Ordering unlike types can raise `TypeError`. String conversion and truth testing use the current value. The representation wraps its repr in the concrete class name, as in `IntValueHolder(1)`. The structural `ValueReference` interface requires only `get()`. `PathReference` additionally requires the filesystem path protocol, `resolve(strict=False)` and `exists(*, follow_symlinks=True)`.

`PathHolder` stores a `Path` from a string or text path-like input. Use `get()` for general path operations. The holder also supports `os.fspath`, `resolve`, `exists` and joining. `holder / child` returns the joined path. In the reverse operator, `"parent" / PathHolder("/old/file")` gives `Path("parent/old/file")` by stripping the root. A relative held path raises `ValueError` there. A left operand such as `Path` may handle a path-like value itself using ordinary path rules.

Release the holder lock before filesystem I/O. Snapshotting the name cannot prevent a concurrent replacement on disk. The linked checks show retained derived paths and concurrent value operations. They do not force a retarget during an in-flight filesystem call.

## Example

```python
from loop.utils import IntValueHolder, PathHolder

count = IntValueHolder(0)
count.update(lambda n: n + 1)
logs = PathHolder("current.log")
opened_path = logs.get()
logs.set("next.log")
# opened_path.read_text() still selects current.log
```
