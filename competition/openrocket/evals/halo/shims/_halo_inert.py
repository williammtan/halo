"""Inert stand-ins for GPU-only packages that Halo imports at load time, for an inference-only eval on macOS.

Every attribute, call, index, decoration, comparison, and arithmetic on an inert object yields another
inert object (or a neutral value), so module-level kernel registration code runs without a GPU stack.
Kernels are never executed in an eval. Never use this for training.
"""

import importlib.abc
import importlib.machinery
import sys
import types


class Inert:
    """Accept any use and return another inert object."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return Inert()

    def __call__(self, *args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return Inert()

    def __getitem__(self, key):
        return Inert()

    def __iter__(self):
        return iter(())

    def __mro_entries__(self, bases):
        return (object,)

    def __bool__(self):
        return False

    def __int__(self):
        return 0

    def __index__(self):
        return 0

    def __float__(self):
        return 0.0

    def __hash__(self):
        return 0

    def __eq__(self, other):
        return isinstance(other, Inert)


def _binary(self, other):
    return Inert()


for _name in (
    "add",
    "radd",
    "sub",
    "rsub",
    "mul",
    "rmul",
    "truediv",
    "rtruediv",
    "floordiv",
    "rfloordiv",
    "mod",
    "pow",
    "and",
    "rand",
    "or",
    "ror",
    "lshift",
    "rshift",
):
    setattr(Inert, f"__{_name}__", _binary)
for _name in ("lt", "le", "gt", "ge"):
    setattr(Inert, f"__{_name}__", lambda self, other: False)


class _Module(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return Inert()


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, prefix):
        self.prefix = prefix

    def find_spec(self, fullname, path, target=None):
        if fullname.startswith(self.prefix + "."):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        module = _Module(spec.name)
        module.__path__ = []
        return module

    def exec_module(self, module):
        return None


def inert_package(name, namespace, version="3.5.0"):
    """Make a package and all its submodules inert."""
    sys.meta_path.insert(0, _Finder(name))
    namespace["__version__"] = version

    def module_getattr(attribute):
        """Return an inert object for any public attribute of the package."""
        if attribute.startswith("__"):
            raise AttributeError(attribute)
        return Inert()

    namespace["__getattr__"] = module_getattr
