# Taken from: keras/src/utils/python_utils.py
# Original authors: François Chollet et al. (Keras Team)
# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

import binascii
import codecs
import functools
import inspect
import marshal
import os
import types as python_types

import docstring_parser


def default(method):
    """Decorates a method to detect overrides in subclasses."""
    method._is_default = True
    return method


def docstring_summary(obj):
    """Return the first line of `obj`'s docstring, or `""` without one."""
    return docstring_parser.parse(obj.__doc__ or "").short_description or ""


def is_default(method):
    """Check if a method is decorated with the `default` wrapper."""
    return getattr(method, "_is_default", False)


def func_dump(func):
    """Serializes a user-defined function.

    Args:
        func: the function to serialize.

    Returns:
        A tuple `(code, defaults, closure)`.
    """
    if os.name == "nt":
        raw_code = marshal.dumps(func.__code__).replace(b"\\", b"/")
        code = codecs.encode(raw_code, "base64").decode("ascii")
    else:
        raw_code = marshal.dumps(func.__code__)
        code = codecs.encode(raw_code, "base64").decode("ascii")
    defaults = func.__defaults__
    if func.__closure__:
        closure = tuple(c.cell_contents for c in func.__closure__)
    else:
        closure = None
    return code, defaults, closure


def func_load(code, defaults=None, closure=None, globs=None):
    """Deserializes a user defined function.

    Args:
        code: bytecode of the function.
        defaults: defaults of the function.
        closure: closure of the function.
        globs: dictionary of global objects.

    Returns:
        A function object.
    """
    if isinstance(code, (tuple, list)):  # unpack previous dump
        code, defaults, closure = code
        if isinstance(defaults, list):
            defaults = tuple(defaults)

    def ensure_value_to_cell(value):
        """Ensures that a value is converted to a python cell object.

        Args:
            value: Any value that needs to be casted to the cell type

        Returns:
            A value wrapped as a cell object (see function "func_load")
        """

        def dummy_fn():
            value  # just access it so it gets captured in .__closure__

        cell_value = dummy_fn.__closure__[0]
        if not isinstance(value, type(cell_value)):
            return cell_value
        return value

    if closure is not None:
        closure = tuple(ensure_value_to_cell(_) for _ in closure)
    try:
        raw_code = codecs.decode(code.encode("ascii"), "base64")
    except (UnicodeEncodeError, binascii.Error):
        raw_code = code.encode("raw_unicode_escape")
    code = marshal.loads(raw_code)
    if globs is None:
        globs = globals()
    return python_types.FunctionType(
        code, globs, name=code.co_name, argdefs=defaults, closure=closure
    )


def to_list(x):
    """Normalizes a list/tensor into a list.

    If a tensor is passed, we return
    a list of size 1 containing the tensor.

    Args:
        x: target object to be normalized.

    Returns:
        A list.
    """
    if isinstance(x, list):
        return x
    return [x]


def remove_long_seq(maxlen, seq, label):
    """Removes sequences that exceed the maximum length.

    Args:
        maxlen: Int, maximum length of the output sequences.
        seq: List of lists, where each sublist is a sequence.
        label: List where each element is an integer.

    Returns:
        new_seq, new_label: shortened lists for `seq` and `label`.
    """
    new_seq, new_label = [], []
    for x, y in zip(seq, label):
        if len(x) < maxlen:
            new_seq.append(x)
            new_label.append(y)
    return new_seq, new_label


def removeprefix(x, prefix):
    """Backport of `removeprefix` from PEP-616 (Python 3.9+)"""

    if len(prefix) > 0 and x.startswith(prefix):
        return x[len(prefix) :]
    else:
        return x


def removesuffix(x, suffix):
    """Backport of `removesuffix` from PEP-616 (Python 3.9+)"""

    if len(suffix) > 0 and x.endswith(suffix):
        return x[: -len(suffix)]
    else:
        return x


def remove_by_id(lst, value):
    """Remove a value from a list by id."""
    for i, v in enumerate(lst):
        if id(v) == id(value):
            del lst[i]
            return


def pythonify_logs(logs):
    """Flatten and convert log values to Python-native types.

    A nested dict's keys are prefixed with its key: `{"accuracy": {"cat": 1}}`
    becomes `{"accuracy_cat": 1.0}`.

    This function attempts to convert dict value by `float(value)` and skips
    the conversion if it fails.

    Args:
        logs: A dict containing log values.

    Returns:
        A flattened dict with values converted to Python-native types if
        possible.
    """
    logs = logs or {}
    result = {}
    for key, value in sorted(logs.items()):
        if isinstance(value, dict):
            # Prefixed: `{label: score}` results of two metrics must not collide.
            result.update(pythonify_logs({f"{key}_{k}": v for k, v in value.items()}))
        else:
            try:
                value = float(value)
            except Exception:
                pass
            result[key] = value
    return result


class class_method_variant:
    """A method callable on an instance *and* on the class, as E2B's SDK does.

    ``instance.method(...)`` calls the decorated method. ``Class.method(key,
    ...)`` calls the classmethod named ``class_method_name`` instead, which
    locates the instance itself (E2B's ``AsyncSandbox.kill(sandbox_id)``).
    ``Class.method(instance, ...)`` is treated as an instance call.

    Example:

    ```python
    class Box:
        @classmethod
        async def class_kill(cls, box_id):
            ...

        @class_method_variant("class_kill")
        async def kill(self):
            ...
    ```
    """

    def __init__(self, class_method_name):
        self.class_method_name = class_method_name
        self.method = None

    def __call__(self, method):
        self.method = method
        return self

    def __get__(self, obj, objtype=None):
        method, name = self.method, self.class_method_name

        @functools.wraps(method)
        def wrapper(*args, **kwargs):
            if obj is not None:
                return method(obj, *args, **kwargs)
            if args and objtype is not None and isinstance(args[0], objtype):
                return method(args[0], *args[1:], **kwargs)
            return getattr(objtype, name)(*args, **kwargs)

        return wrapper


def accepts_argument(fn, name, var_keyword=True):
    """Whether `fn` can be called with the keyword argument `name`.

    True when `fn` declares `name` or (with `var_keyword`) takes `**kwargs`,
    False when it does not or its signature cannot be read. Used to hand
    optional arguments (such as the program's inputs `x`) only to the
    callables that take them, so older ones keep working unchanged.

    Args:
        fn (callable): The callable to inspect.
        name (str): The keyword argument name.
        var_keyword (bool): Whether `**kwargs` counts as accepting it.
            Defaults to True.

    Returns:
        (bool): Whether `fn(..., name=value)` is accepted.
    """
    try:
        parameters = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        p.name == name or (var_keyword and p.kind is p.VAR_KEYWORD) for p in parameters
    )
