"""
The ``openmodels`` command line.

Commands: ``inspect``, ``signature``, ``fingerprint``, ``verify``, ``predict``, ``convert`` and
``plugins``. Other packages
add commands through the ``openmodels.cli`` entry-point group: each entry point is a callable
that receives the argparse subparsers object and adds its commands, setting ``func`` (a callable
taking the parsed arguments and returning an exit code) with ``set_defaults``. This is how the
optional ``openmodels-hub`` package adds ``store``, ``pull``, ``push`` and ``deploy`` without
openmodels itself doing any network access.

Exit codes: 0 success, 1 a check failed (a problem found, a verification difference, an invalid
model file), 2 a usage error (bad arguments, a missing file, a missing optional package).
"""

import argparse
import errno
import importlib
import io
import json
import os
import pickle
import sys
import warnings
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence

from ._documents import SUFFIX_FORMATS, read_document
from .exceptions import OpenModelsError

#: Entry-point group other packages register commands in.
ENTRY_POINT_GROUP = "openmodels.cli"

#: Commands the openmodels-hub package provides; without it, they say how to get them.
HUB_COMMANDS = (
    "store",
    "search",
    "pull",
    "push",
    "login",
    "logout",
    "deploy",
    "models",
)

OK, CHECK_FAILED, USAGE_ERROR = 0, 1, 2

# Formats a model object (not an openmodels document) can be read from by `convert`.
_FOREIGN_FORMATS = ("pickle", "joblib", "skops")
_FOREIGN_SUFFIXES = {".pkl": "pickle", ".pickle": "pickle", ".joblib": "joblib"}


class UsageError(Exception):
    """A problem with the command's arguments or environment: exit code 2."""


# --- Shared helpers -----------------------------------------------------------------------


def _version() -> str:
    try:
        return metadata.version("openmodels")
    except (
        metadata.PackageNotFoundError
    ):  # pragma: no cover - running from a source tree
        return "unknown"


def _estimators(specs: Optional[List[str]]) -> List[Any]:
    """``--estimators module:attr`` values, as (name, class) pairs: each attr is a list of
    pairs, a dict of them, or a function returning either (e.g.
    ``chemotools.utils.discovery:all_estimators``). Anything else is a `UsageError`, not a
    class silently left unregistered."""
    found: List[Any] = []
    for spec in specs or []:
        module_name, _, attr = spec.partition(":")
        if not module_name or not attr:
            raise UsageError(f"--estimators {spec!r}: use module:attribute")
        try:
            value = getattr(importlib.import_module(module_name), attr)
        except (ImportError, AttributeError) as e:
            raise UsageError(f"--estimators {spec!r}: {e}") from e
        found.extend(_estimator_pairs(spec, value))
    return found


def _estimator_pairs(spec: str, value: Any) -> List[Any]:
    from inspect import isclass

    from sklearn.base import BaseEstimator

    from .serializers._registry import is_valid_class

    if callable(value) and not isclass(value):
        try:
            value = value()
        except Exception as e:
            raise UsageError(f"--estimators {spec!r}: calling it raised {e!r}") from e
    if isinstance(value, dict):
        value = list(value.items())
    if not isinstance(value, (list, tuple)):
        raise UsageError(
            f"--estimators {spec!r}: expected a list of (name, class) pairs, a dict, or a "
            f"function returning one, got "
            + (
                f"the class {value.__name__}"
                if isclass(value)
                else type(value).__name__
            )
        )
    for item in value:
        if not (
            isinstance(item, (list, tuple))
            and len(item) == 2
            and is_valid_class(item[0], item[1], BaseEstimator)
        ):
            raise UsageError(
                f"--estimators {spec!r}: {item!r} isn't a (name, estimator class) pair"
            )
    return list(value)


def _serializer(args: argparse.Namespace) -> Any:
    from .serializers import SklearnSerializer

    # Registration warnings (a package's optional modules, names shared with scikit-learn)
    # are about the setup, not the file; inspect reports what matters for the file.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        custom = _estimators(getattr(args, "estimators", None))
        discover = not getattr(args, "no_plugins", False)
        return SklearnSerializer(
            custom_estimators=custom or None, discover_plugins=discover
        )


def _existing(path: str) -> Path:
    p = Path(path)
    if not p.is_file():
        raise UsageError(f"{path}: no such file")
    return p


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False, default=str))


def _add_file_args(parser: argparse.ArgumentParser, estimators: bool = True) -> None:
    parser.add_argument("file", help="model file (JSON, YAML or msgpack)")
    parser.add_argument(
        "--format",
        dest="format_name",
        choices=sorted(set(SUFFIX_FORMATS.values()) - {"pickle"}),
        help="format of the file (default: from its suffix, else detected)",
    )
    if estimators:
        parser.add_argument(
            "--estimators",
            action="append",
            metavar="MODULE:ATTR",
            help="register third-party estimators, e.g. "
            "chemotools.utils.discovery:all_estimators (repeatable)",
        )
        _add_no_plugins(parser)


def _add_no_plugins(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--no-plugins",
        action="store_true",
        help="don't use installed estimator plugins (openmodels.estimators entry points)",
    )


# --- Commands -----------------------------------------------------------------------------


def _cmd_inspect(args: argparse.Namespace) -> int:
    from .inspection import inspect

    report = inspect(_existing(args.file), args.format_name, _serializer(args))
    if args.json:
        _print_json(report.to_dict())
    else:
        print(report)
    if not args.estimators and any(
        "not registered" in p for p in report.to_dict()["problems"]
    ):
        print(
            "hint: register third-party estimators with --estimators MODULE:ATTR, e.g. "
            "--estimators chemotools.utils.discovery:all_estimators",
            file=sys.stderr,
        )
    return OK if report.ok else CHECK_FAILED


def _cmd_signature(args: argparse.Namespace) -> int:
    from .contract import signature

    _print_json(signature(_existing(args.file), args.format_name, _serializer(args)))
    return OK


def _cmd_fingerprint(args: argparse.Namespace) -> int:
    from .integrity import compute_fingerprint, fingerprint_problem

    doc, _ = read_document(_existing(args.file), args.format_name, allow_pickle=False)
    print(compute_fingerprint(doc))
    if args.check:
        problem = fingerprint_problem(doc)
        if problem is not None:
            print(problem, file=sys.stderr)
            return CHECK_FAILED
    return OK


def _cmd_verify(args: argparse.Namespace) -> int:
    from .verification import NOTHING_TO_VERIFY, verify

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        report = verify(_existing(args.file), args.format_name, _serializer(args))
    for w in caught:
        if str(w.message) != NOTHING_TO_VERIFY:  # the report says so
            print(f"warning: {w.message}", file=sys.stderr)
    if args.json:
        _print_json(report.to_dict())
    else:
        print(report)
    if not report.verified:
        return CHECK_FAILED if args.require else OK
    return OK if report.ok else CHECK_FAILED


def _cmd_predict(args: argparse.Namespace) -> int:
    from . import _predict

    # Usage errors first, before the model (possibly large) is read.
    _predict.check_options(
        args.data, args.output, args.method, args.id_column, not args.no_header
    )
    if args.data != "-":
        _existing(args.data)
    _not_an_input(args.output, args.file, args.data)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            return _predict_with(args, _predict)
        finally:
            for message in dict.fromkeys(str(w.message) for w in caught):
                print(f"warning: {message}", file=sys.stderr)


def _to_stdout(write: Callable[[], Any]) -> None:
    """Run `write`, which writes to stdout, and flush it. A reader that stopped early
    (``| head``) isn't an error: stdout is pointed at devnull, so Python's flush at exit
    doesn't print "Exception ignored". Windows reports a closed pipe as EINVAL."""
    try:
        _utf8_stdout()
        write()
        sys.stdout.flush()
    except OSError as e:
        closed = isinstance(e, BrokenPipeError) or (
            sys.platform == "win32" and e.errno == errno.EINVAL
        )
        if not closed:
            raise
        _stdout_to_devnull()


def _not_an_input(output: Optional[str], *inputs: str) -> None:
    """Refuse an output file that is one of the inputs (the model or the data), however it's
    spelled: writing it would destroy the input."""
    if output is None or output == "-" or not os.path.exists(output):
        return
    for given in inputs:
        if given != "-" and os.path.exists(given) and os.path.samefile(output, given):
            raise UsageError(f"-o {output} is the input file {given}; write elsewhere")


def _utf8_stdout() -> None:
    """Make stdout write UTF-8 with ``\\n`` line ends, as ``-o`` files are. Piped or
    redirected on Windows, it would use the legacy code page (cp1252): ``α`` fails and ``ñ``
    comes out as a byte UTF-8 readers can't read, and lines end in ``\\r\\n``."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is None:  # not a TextIOWrapper (a test's capture)
        return
    try:
        reconfigure(encoding="utf-8", newline="\n")
    except (ValueError, io.UnsupportedOperation):  # a stream that can't change
        pass


def _stdout_to_devnull() -> None:
    try:
        fd = sys.stdout.fileno()
    except (AttributeError, OSError, ValueError):  # not a real file (a test's capture)
        return
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, fd)
    os.close(devnull)


def _predict_with(args: argparse.Namespace, _predict: Any) -> int:
    from .contract import signature
    from .core import SerializationManager

    serializer = _serializer(args)
    doc, _ = read_document(_existing(args.file), args.format_name, allow_pickle=False)
    verify = False if args.no_verify else None
    model = SerializationManager(serializer)._load_document(doc, verify=verify)
    methods = _predict.choose_methods(model, args.method)
    data = _predict.read_data(
        args.data, header=not args.no_header, id_column=args.id_column
    )
    contract = None if args.no_check else signature(doc, serializer=serializer)
    X, notes, problems = _predict.prepare(model, contract, data, methods)
    for note in notes:
        print(f"note: {note}", file=sys.stderr)
    if problems:
        print("the data doesn't fit the model:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        print("(--no-check skips this check)", file=sys.stderr)
        return CHECK_FAILED
    columns, blocks = _predict.run(model, X, methods)
    if args.output in (None, "-"):
        _to_stdout(
            lambda: _predict.write_output(
                None, columns, blocks, data.ids, args.id_column
            )
        )
    else:
        n = _predict.write_output(
            args.output, columns, blocks, data.ids, args.id_column
        )
        print(
            f"predicted {n} rows with {', '.join(methods)}: {args.output}",
            file=sys.stderr,
        )
    return OK


def _cmd_plugins(args: argparse.Namespace) -> int:
    from sklearn.base import BaseEstimator

    from . import plugins

    rows = plugins.plugin_list()
    failed = False
    if args.load:
        for row in rows:
            pairs, error = plugins.load(row["package"], BaseEstimator)
            row["classes"] = sorted({cls.__name__ for _, cls in pairs})
            row["error"] = error
            failed = failed or error is not None
    if args.json:
        _print_json(rows)
    elif not rows:
        print("No estimator plugins installed.")
    for row in [] if args.json else rows:
        line = f"{row['package']}: {row['entry_point']}"
        if row["distribution"]:
            line += f" (from {row['distribution']})"
        print(line)
        if args.load:
            if row["error"]:
                print(f"  error: {row['error']}")
            else:
                print(f"  {len(row['classes'])} classes: " + ", ".join(row["classes"]))
    return CHECK_FAILED if failed else OK


def _foreign_format(path: Path, given: Optional[str]) -> Optional[str]:
    if given in _FOREIGN_FORMATS:
        return given
    if given is None:
        if path.suffix.lower() == ".skops":
            return "skops"
        return _FOREIGN_SUFFIXES.get(path.suffix.lower())
    return None


def _load_foreign(path: Path, fmt: str, trust: bool) -> Any:
    """A model object from pickle, joblib or skops. Pickle and joblib run code from the file,
    so they need --trust-input; skops does when the file holds types it doesn't trust.
    """
    if fmt in ("pickle", "joblib"):
        if not trust:
            raise UsageError(
                f"reading {fmt} runs code from the file: pass --trust-input only for a file "
                "you trust (e.g. one you saved yourself)"
            )
        print(
            f"warning: loading {path} with {fmt}, which can run code from the file",
            file=sys.stderr,
        )
        if fmt == "joblib":
            import joblib  # type: ignore[import-untyped]

            return joblib.load(path)
        with open(path, "rb") as f:
            return pickle.load(f)
    try:
        import skops.io as sio  # type: ignore
    except ImportError as e:
        raise UsageError("reading .skops files needs skops: pip install skops") from e
    untrusted = sio.get_untrusted_types(file=path)
    if untrusted and not trust:
        raise UsageError(
            "the skops file holds types skops doesn't trust: "
            + ", ".join(untrusted)
            + ". Pass --trust-input only if you trust the file"
        )
    return sio.load(path, trusted=untrusted)


def _output_format(path: Path, given: Optional[str]) -> str:
    if given:
        return given
    fmt = SUFFIX_FORMATS.get(path.suffix.lower())
    if fmt is None:
        raise UsageError(
            f"{path}: can't tell the output format from the suffix; pass --to "
            "json|yaml|msgpack|pickle"
        )
    return fmt


def _cmd_convert(args: argparse.Namespace) -> int:
    from .core import SerializationManager, _canonical_encoder, _encode_document
    from .format_registry import FormatRegistry
    from .integrity import check_fingerprint

    source, target = _existing(args.input), Path(args.output)
    to = _output_format(target, args.to)
    try:
        converter = FormatRegistry.get_converter(to)
        if args.canonical:
            _canonical_encoder(converter, to)
    except OpenModelsError as e:
        raise UsageError(str(e)) from e
    foreign = _foreign_format(source, args.from_format)
    if foreign is not None:
        model = _load_foreign(source, foreign, args.trust_input)
        if not isinstance(model, dict):
            manager = SerializationManager(_serializer(args))
            data = manager.serialize(model, to, canonical=args.canonical)
            return _write(target, data, to)
        doc = model  # an openmodels document saved with pickle
    else:
        doc, _ = read_document(source, args.from_format, allow_pickle=False)
    # openmodels to openmodels: re-encode the checked document. Nothing is loaded or built,
    # and the fingerprint (format-independent) stays the same.
    check_fingerprint(doc)
    return _write(target, _encode_document(doc, to, args.canonical), to)


def _write(target: Path, data: Any, to: str) -> int:
    if isinstance(data, bytes):
        target.write_bytes(data)
    else:
        target.write_text(data, encoding="utf-8")
    print(f"wrote {target} ({to})")
    return OK


# --- Parser and plugins -------------------------------------------------------------------


def _build_parser() -> "tuple[argparse.ArgumentParser, Any]":
    parser = argparse.ArgumentParser(
        prog="openmodels",
        description="Inspect, check and convert openmodels model files.",
        epilog="Exit codes: 0 success, 1 a check failed, 2 usage error.",
    )
    parser.add_argument(
        "--version", action="version", version=f"openmodels {_version()}"
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    p = sub.add_parser(
        "inspect",
        help="report what a file holds and whether it will load, without loading it",
        description="Report a file's estimator tree, classes, functions, signature, sizes "
        "and problems. Nothing the file names is imported and nothing is built. Exit 1 if "
        "loading would fail.",
    )
    _add_file_args(p)
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    p.set_defaults(func=_cmd_inspect)

    p = sub.add_parser(
        "signature",
        help="print what the model takes and returns (JSON)",
        description="Print the model's signature: inputs (features, names, dtypes) and "
        "outputs (task, classes, methods), derived from the file without loading it.",
    )
    _add_file_args(p)
    p.set_defaults(func=_cmd_signature)

    p = sub.add_parser(
        "fingerprint",
        help="print the file's content fingerprint",
        description="Print the SHA-256 content fingerprint (the same in every format). With "
        "--check, exit 1 unless the file's stored fingerprint verifies its content "
        "(missing, malformed, another algorithm, or different).",
    )
    _add_file_args(p, estimators=False)
    p.add_argument(
        "--check", action="store_true", help="compare with the stored fingerprint"
    )
    p.set_defaults(func=_cmd_fingerprint)

    p = sub.add_parser(
        "verify",
        help="load the model and rerun its verification rows",
        description="Load the model and rerun the rows stored with save(..., verify=...). "
        "Exit 1 if an output differs. A file without rows passes, with a warning, unless "
        "--require is given.",
    )
    _add_file_args(p)
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    p.add_argument(
        "--require",
        action="store_true",
        help="exit 1 when the file has no verification rows",
    )
    p.set_defaults(func=_cmd_verify)

    p = sub.add_parser(
        "predict",
        help="run the model on a data file",
        description="Load the model (checking its fingerprint and rerunning its verification "
        "rows), check the data against its signature, run it and write the results. DATA is "
        ".csv, .tsv, .npy or .parquet, or - for CSV on stdin; the output is CSV on stdout "
        "unless -o is given. Exit 1 if the model or the data fails a check.",
    )
    _add_file_args(p)
    p.add_argument(
        "data", help="data file (.csv, .tsv, .npy, .parquet), or - for stdin"
    )
    p.add_argument(
        "-o",
        "--output",
        metavar="OUT",
        help="output file: .csv, .tsv, .json, .npy or .parquet (default: CSV on stdout)",
    )
    p.add_argument(
        "--method",
        action="append",
        metavar="METHOD",
        help="method to run, e.g. predict_proba or transform (repeatable; default: "
        "predict, else transform); one the model doesn't have lists those it has",
    )
    p.add_argument(
        "--id-column",
        metavar="COL",
        help="column to keep out of the features and copy to the output",
    )
    p.add_argument(
        "--no-header", action="store_true", help="the CSV/TSV has no header row"
    )
    p.add_argument(
        "--no-check",
        action="store_true",
        help="don't check the data against the model's signature",
    )
    p.add_argument(
        "--no-verify",
        action="store_true",
        help="don't rerun the file's verification rows (the fingerprint is still checked)",
    )
    p.set_defaults(func=_cmd_predict)

    p = sub.add_parser(
        "convert",
        help="convert between formats, or import a pickle/joblib/skops model",
        description="Convert a model file. Between openmodels formats the document is "
        "re-encoded without loading it, keeping its fingerprint. From pickle or joblib "
        "(code runs on load) --trust-input is required; from skops, when the file holds "
        "untrusted types.",
    )
    p.add_argument("input", help="input file")
    p.add_argument("output", help="output file")
    p.add_argument(
        "--from",
        dest="from_format",
        choices=sorted(set(SUFFIX_FORMATS.values()) - {"pickle"})
        + list(_FOREIGN_FORMATS),
        help="input format (default: from the suffix, else detected). pickle, joblib and "
        "skops read a model object",
    )
    p.add_argument(
        "--to",
        choices=sorted(set(SUFFIX_FORMATS.values())),
        help="output format (default: from the output suffix)",
    )
    p.add_argument(
        "--canonical",
        action="store_true",
        help="write canonical output (stable bytes, for git diffs)",
    )
    p.add_argument(
        "--trust-input",
        action="store_true",
        help="allow reading a pickle/joblib file, or a skops file with untrusted types",
    )
    p.add_argument(
        "--estimators",
        action="append",
        metavar="MODULE:ATTR",
        help="register third-party estimators (repeatable)",
    )
    _add_no_plugins(p)
    p.set_defaults(func=_cmd_convert)

    p = sub.add_parser(
        "plugins",
        help="list installed estimator plugins",
        description="List installed packages that register estimators with openmodels "
        "(openmodels.estimators entry points). Nothing is imported unless --load is given.",
    )
    p.add_argument(
        "--load",
        action="store_true",
        help="import each plugin and list the classes it provides",
    )
    p.add_argument("--json", action="store_true", help="print as JSON")
    p.set_defaults(func=_cmd_plugins)
    return parser, sub


def _entry_points() -> List[Any]:
    return list(metadata.entry_points(group=ENTRY_POINT_GROUP))


def _load_plugins(sub: Any) -> None:
    """Let each ``openmodels.cli`` entry point add its commands. A broken plugin is reported
    and skipped, so one bad package can't break the command line."""
    for ep in _entry_points():
        try:
            register: Callable[[Any], None] = ep.load()
            register(sub)
        except Exception as e:
            print(
                f"warning: skipping openmodels CLI plugin {ep.name!r} "
                f"({ep.value}): {type(e).__name__}: {e}",
                file=sys.stderr,
            )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the ``openmodels`` command line; returns the exit code."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    parser, sub = _build_parser()
    _load_plugins(sub)
    if args_list and args_list[0] in HUB_COMMANDS and args_list[0] not in sub.choices:
        print(
            f"openmodels: '{args_list[0]}' comes with the openmodels-hub package: "
            "pip install openmodels[hub]",
            file=sys.stderr,
        )
        return USAGE_ERROR
    try:
        args = parser.parse_args(args_list)
    except SystemExit as e:  # --help, --version, or an argparse usage error
        return int(e.code) if isinstance(e.code, int) else USAGE_ERROR
    if getattr(args, "func", None) is None:
        parser.print_help()
        return USAGE_ERROR
    try:
        return int(args.func(args))
    except UsageError as e:
        print(f"openmodels {args.command}: {e}", file=sys.stderr)
        return USAGE_ERROR
    except (OpenModelsError, TypeError, ValueError) as e:
        print(f"openmodels {args.command}: {type(e).__name__}: {e}", file=sys.stderr)
        return CHECK_FAILED
    except OSError as e:
        print(f"openmodels {args.command}: {e}", file=sys.stderr)
        return USAGE_ERROR


__all__ = ["ENTRY_POINT_GROUP", "HUB_COMMANDS", "main"]
