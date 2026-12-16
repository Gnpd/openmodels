# Contributing to OpenModels

We appreciate your interest in contributing to OpenModels and welcome contributions from everyone. Whether you have bug reports, ideas for new features, or want to improve the code, your contributions are valuable. Check the [open issues](https://github.com/openmodels-dev/openmodels/issues) to see what we're working on.

OpenModels is a project designed for production code, focusing on maintaining high-quality standards. Please adhere to the following guidelines when contributing:

## Project Functionality

- **Unit Testing:** Every function in OpenModels must be accompanied by thorough unit tests. This ensures the reliability and robustness of the codebase.

We welcome your contributions and appreciate your commitment to maintaining the quality of OpenModels. Please follow the guidelines outlined below to ensure a smooth and effective contribution process.

## Reporting Bugs

If you find a bug or unexpected behavior, please open a detailed issue on the GitHub repository. Include error messages and steps to reproduce, along with sample code or data if possible.

## Suggesting Enhancements

For new features or enhancements, open an issue with a detailed description and benefits. Include example code or use cases to illustrate how the feature would be used.

## Submitting Changes

To contribute code changes:

1. Open an issue describing the changes you want to implement.
2. We'll review and discuss the issue to determine the scope.
3. Once agreed, create a new branch for your contribution (we follow trunk-based development).
4. Write code and tests, adhering to OpenModels coding style and conventions.
5. Run tests using the provided framework to ensure your changes don't introduce errors.
6. Submit a pull request with a detailed description and the problem your changes solve.

We'll review promptly and provide feedback. If changes are requested, make them quickly to keep the process moving.

## How the serializers are organized

```
openmodels/serializers/
├── base.py                 # SerializerMixin: dispatch engine, type maps, Python types
├── _function_allowlist.py  # which functions a file may name (security-relevant)
├── _registry.py            # class registry; class_by_name (which class a file may name)
├── _metadata.py            # the file's metadata block and version checks
├── mixins/                 # shared libraries: numpy.py, scipy.py
└── sklearn/
    ├── sklearn_serializer.py  # SklearnSerializer: estimators and orchestration
    ├── mixins/                # one mixin per family of scikit-learn types
    ├── _estimators.py         # built-in estimator registry, tested versions
    ├── _custom_estimator.py   # custom_estimators, via _registry, bound to BaseEstimator
    ├── _attributes.py         # which fitted attributes are saved
    ├── _load_hooks.py         # what runs on an estimator after loading, in order
    └── _state_validation.py, _tree_validation.py
```

Two layers: everything outside `sklearn/` knows nothing of scikit-learn, and `base.py` and
`_function_allowlist.py` import no library at all (`test/unit/test_layering.py` checks both).

Each mixin handles one family of types. It returns its handlers before its bases'
(`[own] + super()._get_serializer_handlers()`), and saving uses the first handler whose type
matches. So the order of `SklearnSerializer`'s base classes is the save order: read it there,
top to bottom. `test/unit/test_handler_order.py` pins that order and fails if a handler can never be
reached because an earlier one catches its type.

## Adding support for a type

Most estimators need no code: any estimator in the registry is saved through its params and
fitted attributes. Code is needed when a param or attribute holds a value no handler saves,
which raises a `SerializationError` naming it ("Can't serialize ...: no handler for this type").

1. **Pick the mixin** for the type's family in `openmodels/serializers/sklearn/mixins/` (or
   `openmodels/serializers/mixins/` for a NumPy or SciPy type). For a new family, create a
   module there with a class subclassing `SklearnTypeMixin`.
2. **Add the method pair** `_serialize_x` / `_deserialize_x`, and one entry to each list:
   `(XType, self._serialize_x)` in `_get_serializer_handlers` and `("XType", self._deserialize_x)`
   in `_get_deserializer_handlers`. The load tag is the class name unless the mixin's
   `_node_type` returns another.
3. **Treat the payload as untrusted on load.** Raise `DeserializationError` for a malformed one.
   A class named by the file is looked up with `class_by_name`, a function through the function
   allowlist; never import a module the file names.
4. **For a new mixin,** add it to `SklearnSerializer`'s base classes, with a one-line comment
   saying which types it handles, and add it to `test_sklearn_serializer_mro` and
   `EXPECTED_SHADOWED` in `test/unit/test_handler_order.py`. If the shadowing test fails, move the
   mixin above the one whose handler catches its type.
5. **Test** a round trip, alone (`test/unit/test_sklearn_mixins.py`) and inside an estimator.

If an estimator needs private state rebuilt after loading (state `fit` derives from what is
saved), add a hook to `openmodels/serializers/sklearn/_load_hooks.py` at the point in
`POST_LOAD_HOOKS` where what it reads is ready, and update `test/unit/test_load_hooks.py`.

Support for third-party estimators goes through `SklearnSerializer(custom_estimators=...)`, not
new handlers: a type openmodels can't save from a scikit-learn-compatible package is fixed in
the package or reported to us as an issue.

## Code Style

Follow OpenModels coding style:

- Indent with four spaces
- Use descriptive variable names
- Avoid magic numbers or hard-coded strings
- Format code using [Black](https://black.readthedocs.io/en/stable/)

Before submitting your changes, please ensure your code passes formatting, linting, and type checks by running. The project utilizes [Taskfile](https://taskfile.dev/) as a task runner to automate and standardize development flows.

```bash
task lint
task format
task type-check
task test 
```
For convenience: 

```bash
task check # lint, format and type check
task test
```

## Running the tests

Tests live in folders of `test/` by depth, and each test gets its folder's marker, so a tier
can be run on its own (`pytest -m unit`, `-m "unit or security"`, ...):

| Folder | Marker | What |
|---|---|---|
| `test/unit/` | `unit` | serializer internals and architecture, converters, core API, format |
| `test/security/` | `security` | crafted and malformed files, which must be rejected at load |
| `test/roundtrip/` | `roundtrip` | every estimator through save and load: inference parity, resume training, options |
| `test/conformance/` | `conformance` | scikit-learn's estimator checks, and openmodels' own, on every estimator |
| `test/upstream/` | `upstream` | scikit-learn's own test modules, run on round-tripped estimators |
| `test/third_party/` | `third_party` | optional suites for third-party packages (opt-in) |

Put a new test file in the folder that fits: a file directly under `test/` stops the run with an
error, since it would belong to no tier.

| Task | Runs | Time |
|---|---|---|
| `task test:fast` | `unit` | ~15 s |
| `task test` | `unit`, `security` and `upstream`, in parallel: the everyday check | ~25 s |
| `task test:roundtrip` | `roundtrip`, in parallel | ~1 min |
| `task test:full` | everything, in parallel: what CI runs | ~2 min |
| `task test:sweep` | the options sweep (`sweep` marker, opt-in) | ~3 min |
| `task test:third-party` | the third-party suites (each package installed first) | |

Times are on a 12-core machine. Any task takes extra pytest arguments after `--`, e.g.
`task test -- -k kernel`. The `sweep` and `third_party` tests only run when the `-m` expression
names them.

## Test Coverage

Ensure your changes don't reduce OpenModels's test coverage. Check locally with:

```bash
task test:cov
```

## Documentation

Update OpenModels documentation if your changes affect the API or functionality.

## License

By contributing to OpenModels, you agree that your contributions will be licensed under its [MIT license](https://github.com/openmodels-dev/openmodels/blob/main/LICENSE).
