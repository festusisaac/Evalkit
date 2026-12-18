"""Load user code (scorer plugins, custom task loaders) from files or modules."""

import importlib
import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType


def load_plugin(ref: str | Path) -> ModuleType:
    """Import a .py file path or a dotted module name. Each file is imported only once."""
    ref = str(ref)
    if not ref.endswith(".py"):
        return importlib.import_module(ref)
    path = Path(ref).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Plugin file not found: {ref}")
    name = "evalkit_plugin_" + "".join(c if c.isalnum() else "_" for c in str(path))
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def split_ref(ref: str) -> tuple[str, str]:
    """'path/to/file.py:func' or 'package.module:func' -> (module part, function name)."""
    module, sep, attr = ref.rpartition(":")
    if not sep or not module or not attr or attr.startswith("\\") or attr.startswith("/"):
        raise ValueError(f"Expected 'file.py:function' or 'module:function', got {ref!r}")
    return module, attr


def resolve(ref: str | Callable) -> Callable:
    """Turn a 'file.py:function' / 'module:function' reference into the function."""
    if callable(ref):
        return ref
    module, attr = split_ref(ref)
    fn = getattr(load_plugin(module), attr, None)
    if not callable(fn):
        raise AttributeError(f"{module} has no function named {attr!r}")
    return fn
