# Estimator plugins

openmodels builds only classes it knows: scikit-learn's, and the ones you register with
`custom_estimators`. A package can register its estimators **once, for all its users**, by
declaring an entry point in the `openmodels.estimators` group. Then a file using that package's
classes loads as soon as the package is installed:

```python
from openmodels import SerializationManager, SklearnSerializer

model = SerializationManager(SklearnSerializer()).load("soil.json")  # no custom_estimators
```

```bash
openmodels verify soil.json                                         # no --estimators
```

## For package authors

Add an entry point named after your **top-level import package**, pointing to a list of
`(name, class)` pairs or a function returning one (any form `custom_estimators` accepts):

```toml
[project.entry-points."openmodels.estimators"]
chemotools = "chemotools.utils.discovery:all_estimators"
```

- The name must be the package recorded in files, `type(model).__module__.split(".")[0]`. A
  plugin only registers classes of that package; others it returns are ignored, so it can't
  replace scikit-learn's classes or another package's.
- A separate distribution can provide a plugin for a package it doesn't own (e.g. an
  `openmodels-xgboost` registering `xgboost` classes): the entry-point name says which package.
- Your classes must meet the [contract for custom estimators](supported_models.md): fitted
  state in public attributes ending in `_`, of supported types.
- Check with `openmodels plugins --load`, which imports each plugin and lists its classes.

## How it's loaded

- **Lazily.** Since 0.2.3, files record each class's package (`estimator_package`). A plugin is
  imported only when a file names a class of its package, before anything is built, and at
  most once per process. Loading a scikit-learn-only file never looks up plugins; an installed
  plugin a file doesn't use is never imported.
- **`custom_estimators` win.** A class you register explicitly is used over a plugin's class
  with the same package and name.
- **Its functions too.** Once a plugin is loaded, functions from its package (a
  `FunctionTransformer` step using one, for example) load as a registered package's do; since
  the plugin is imported before anything is built, that holds wherever they appear in the file.
- **A broken plugin** (an import error, or a function that raises) produces a warning naming it;
  files that don't need it load normally, and files that do fail with that message.
- **Files from format 1-3** don't record packages and don't use plugins: keep passing
  `custom_estimators` for them. A loaded plugin's classes never take part in their name-only
  lookup, so they don't make a name in such a file ambiguous either.
- **`inspect` imports nothing**, plugins included: it reports a class an installed plugin will
  provide as loadable, with a `Plugins:` line naming the plugin, and checks the plugin's
  functions as load would (`"unchecked"` if their module isn't imported yet). It can't tell that
  a plugin will fail to import.
- **Turning it off:** `SklearnSerializer(discover_plugins=False)`, or `--no-plugins` on the
  command line, loads only scikit-learn's and `custom_estimators` classes.

## Security

The registry stays closed: a file can only name classes that installed packages registered, and
discovery reads installed package metadata only, never the file, so a file can't make anything
get installed or imported beyond those plugins. Installing a package with a plugin means trusting
its code, as installing any package does.
