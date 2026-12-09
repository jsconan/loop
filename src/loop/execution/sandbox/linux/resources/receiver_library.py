"""Prepare checked standard-library bytecode using the reviewed receiver interpreter."""

import py_compile
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def cache_library(source: Path, destination: Path) -> None:
    """Write a deterministic import archive beside the reviewed source archive.

    Args:
        source (Path): Private standard-library source archive.
        destination (Path): Fresh archive for the original sources and checked bytecode.

    Raises:
        OSError: An input or output cannot be read or written.
        py_compile.PyCompileError: A reviewed library member cannot be compiled.
    """
    with (
        TemporaryDirectory(dir=source.parent) as scratch,
        ZipFile(source) as library,
        ZipFile(destination, "x") as cached,
    ):
        module = Path(scratch) / "module.py"
        bytecode = module.with_suffix(".pyc")
        for name in library.namelist():
            contents = library.read(name)
            cached.writestr(ZipInfo(name), contents, ZIP_DEFLATED)
            if name.endswith(".py"):
                module.write_bytes(contents)
                py_compile.compile(
                    module,
                    cfile=bytecode,
                    dfile=name,
                    doraise=True,
                    optimize=0,
                    invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH,
                )
                cached.writestr(ZipInfo(name + "c"), bytecode.read_bytes(), ZIP_DEFLATED)


if __name__ == "__main__":
    cache_library(Path(sys.argv[1]), Path(sys.argv[2]))
