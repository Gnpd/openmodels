# Security Policy

## Supported Versions

OpenModels is pre-1.0 (currently in alpha/beta). Only the latest published release is
supported with security fixes.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report it privately via
[GitHub Security Advisories](https://github.com/openmodels-dev/openmodels/security/advisories/new),
or by emailing a.gutierrez@g-npd.com. Include as much detail as you can (affected version,
reproduction steps, impact) so we can assess and respond quickly.

## Deserialization Safety

Before loading a file from someone else, `openmodels.inspect(path)` reports which classes and
functions it references and whether they'd be accepted, without importing anything the file
names or building any object (pickle excepted: it can't be read without running it).

A file saved with `verify=rows` (self-verifying files) contains those rows in plain form. Treat it
like the data it was given: use synthetic or anonymized rows for a model you share.

OpenModels ships four output formats with very different trust requirements:

- **JSON** (`format_name="json"`, the default): the serialized payload is plain data
  (numbers, strings, arrays). Loading it doesn't execute code from the file or construct
  arbitrary objects (see "Functions referenced by a model" below for the one kind of
  reference it resolves).

- **MessagePack** (`format_name="msgpack"`, requires the optional `msgpack` package - see
  `pip install openmodels[msgpack]`): the same trust profile as JSON. MessagePack has the
  same data model as JSON (numbers, strings, booleans, arrays, maps) and no mechanism to
  execute code or construct arbitrary objects on load.

- **YAML** (`format_name="yaml"`, requires the optional `PyYAML` package - see
  `pip install openmodels[yaml]`): the same trust profile as JSON, but only because OpenModels
  deliberately restricts itself to `yaml.safe_load()`/`yaml.safe_dump()`. YAML's default
  `Loader`/`Dumper` support a `!!python/object` tag family that can construct arbitrary Python
  objects on load - PyYAML's own equivalent of pickle's arbitrary-code-execution risk - and
  `YAMLConverter` never uses them. This is a design choice `openmodels` makes for you, not a
  property of YAML files in general: a YAML file loaded some other way (`yaml.load()` with the
  default loader) can still be unsafe.

- **Pickle** (`format_name="pickle"`): under the hood this calls Python's `pickle.loads()`,
  which can execute arbitrary code as part of deserialization. This is a property of the
  pickle format itself, not something OpenModels adds or can remove.
  **Only load pickle files from sources you trust**, exactly as you would with `pickle`,
  `joblib`, or any other pickle-based tool. Never call
  `SerializationManager.load(..., format_name="pickle")` /
  `SerializationManager.deserialize(..., format_name="pickle")` on a file received from an
  untrusted or unauthenticated source. The functions meant for checking a file before you
  trust it - `openmodels.inspect()`, `verify()`, `signature()`, `fingerprint()` and the
  `openmodels` command line - refuse pickle instead of unpickling it.

  Note that this isn't `pickle.dumps()`/`joblib.dump()` on the fitted estimator itself -
  OpenModels always converts the model to the same plain dict documented in
  `docs/format.md` first (the one `estimator_class`/`params`/`attributes`/`metadata` shape
  the JSON format also uses), and only then hands that dict to `pickle.dumps()`. Choosing
  the pickle format changes how that dict is encoded on disk, not what gets serialized -
  the arbitrary-code-execution risk comes entirely from calling `pickle.loads()` at all,
  regardless of how harmless the encoded content happens to be.

If you don't have a specific reason to use the pickle format, prefer JSON — it's the
default, it's human-readable, and it doesn't carry this risk.

### Fitted state

scikit-learn's compiled code uses fitted state (tree nodes, support vectors, cluster centers,
sparse matrices) and training state (e.g. `MiniBatchKMeans`'s cluster counts), and NumPy uses
random generator states, without bounds checks. Loading checks that this state is consistent and
raises `DeserializationError` if it isn't. If you find a file that loads and then crashes or
hangs a model, please report it as a vulnerability.

A file that passes is well-formed, not trustworthy: it can describe any model, so treat the
predictions of a model from an untrusted source as untrusted.

### Functions referenced by a model

Some estimators take a function as a parameter, e.g. a `FunctionTransformer`'s `func` or a
`SelectKBest`'s `score_func`. The file stores these by module and name. Loading never imports
a module named by the file, and only accepts functions from numpy, scipy, scikit-learn and the
packages of your registered `custom_estimators`, checked against the module each function is
defined in, so functions those packages merely re-export (e.g. `os.makedirs`) are refused. Any
other function reference raises `DeserializationError`. A `functools.partial`, and a scorer's
metric (`scoring=make_scorer(fbeta_score, beta=2)`), are loaded the same way, with keyword
arguments from the file, as a `FunctionTransformer`'s `kw_args` are. A partial's positional
arguments are never loaded (nor saved): they could fix an argument the estimator never passes
itself, such as a path.

Because the file chooses some of a function's arguments, functions in those packages that read
or write files, download, load libraries or run code are never loaded, even from a module you
trusted: NumPy's `save`, `load`, `savetxt`, `loadtxt`, `genfromtxt`, `fromfile` and the rest
of its file functions, `numpy.ctypeslib`, `numpy.f2py`, `numpy.testing`, all of `scipy.io` and
`scipy.datasets`, `scipy.sparse.save_npz`/`load_npz`, all of `sklearn.datasets` (including
`dump_svmlight_file` and the `fetch_*` downloaders), scikit-learn's test utilities, and internal
helpers that unpickle data, import modules by name or open sockets (SciPy's `uarray` backend, the
`array_api_extra` pickle helpers bundled in SciPy and scikit-learn, and scikit-learn's callback
transport). Saving a model that uses one fails with `SerializationError`. This list is a best
effort over packages with thousands of functions: report a function it misses as a
vulnerability (see above).

To load models that use your own functions, list their modules explicitly:
`SklearnSerializer(trusted_function_modules=["mypkg"])`. Those modules (and their submodules)
may then be imported while loading, so only list code you trust. Functions defined in a script
or notebook (`__main__`) are never accepted.

Loading a model doesn't call these functions, but using it does: `predict`/`transform`/`fit` on
a model from an untrusted source run whichever allowed function the file chose. Treat such a
model's outputs as untrusted.
