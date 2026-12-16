"""
Estimator plugins (``openmodels.estimators`` entry points): discovered lazily, by the package a
file names, at most once per process.
"""

import json
import os
import subprocess
import sys
import importlib.machinery
import textwrap
import types
import warnings

import numpy as np
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import openmodels
from openmodels import SerializationManager, SklearnSerializer, cli, plugins
from openmodels.exceptions import UnsupportedEstimatorError

PKG = "omplug"
X = np.random.RandomState(0).rand(20, 4)
Y = X @ [1.0, 2.0, 0.0, -1.0]


class Doubler(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        return np.asarray(X) * 2


class Outsider(Doubler):
    """A class of another package: a plugin may not register it."""


def halve(X):
    return np.asarray(X) / 2


Doubler.__module__ = PKG
halve.__module__ = PKG
Outsider.__module__ = "otherpkg"


class _Dist:
    name, version = "omplug-dist", "1.2.3"


class _EntryPoint:
    def __init__(self, name, source):
        self.name, self.value, self.dist = name, f"{name}.discovery:estimators", _Dist()
        self.source, self.loads = source, 0

    def load(self):
        self.loads += 1
        if isinstance(self.source, Exception):
            raise self.source
        return self.source


@pytest.fixture(autouse=True)
def fresh_plugins(monkeypatch):
    """No real plugins; a fake `omplug` package importable from sys.modules."""
    module = types.ModuleType(PKG)
    module.__spec__ = importlib.machinery.ModuleSpec(PKG, None)
    module.Doubler, module.halve = Doubler, halve
    monkeypatch.setitem(sys.modules, PKG, module)
    monkeypatch.setattr(plugins, "_entry_points", lambda: [])
    plugins._reset()
    yield
    plugins._reset()


def install(monkeypatch, *entry_points):
    lookups = []

    def fake():
        lookups.append(1)
        return list(entry_points)

    monkeypatch.setattr(plugins, "_entry_points", fake)
    plugins._reset()
    return lookups


def _load(path):
    return SerializationManager(SklearnSerializer()).load(path)


def _saved(model, tmp_path, name="model.json"):
    path = tmp_path / name
    serializer = SklearnSerializer(custom_estimators=[("Doubler", Doubler)])
    SerializationManager(serializer).save(model, path)
    return path


def _manager_json(model):
    return SerializationManager(SklearnSerializer()).serialize(model)


def _pipeline():
    return make_pipeline(Doubler(), LinearRegression()).fit(X, Y)


# --- Loading ------------------------------------------------------------------------------


def test_a_plugin_class_loads_without_custom_estimators(monkeypatch, tmp_path):
    path = _saved(_pipeline(), tmp_path)
    ep = _EntryPoint(PKG, [("Doubler", Doubler)])
    install(monkeypatch, ep)
    loaded = _load(path)
    np.testing.assert_allclose(loaded.predict(X), _pipeline().predict(X))
    assert ep.loads == 1


def test_a_callable_source_is_accepted(monkeypatch, tmp_path):
    path = _saved(_pipeline(), tmp_path)
    install(monkeypatch, _EntryPoint(PKG, lambda: [("Doubler", Doubler)]))
    assert _load(path).predict(X).shape == (20,)


def test_sklearn_only_files_never_look_up_plugins(monkeypatch, tmp_path):
    path = _saved(LinearRegression().fit(X, Y), tmp_path)
    ep = _EntryPoint(PKG, [("Doubler", Doubler)])
    lookups = install(monkeypatch, ep)
    _load(path)
    assert lookups == [] and ep.loads == 0


def test_a_plugin_for_another_package_isnt_imported(monkeypatch, tmp_path):
    path = _saved(_pipeline(), tmp_path)
    mine, other = _EntryPoint(PKG, [("Doubler", Doubler)]), _EntryPoint("unused", [])
    install(monkeypatch, mine, other)
    _load(path)
    assert mine.loads == 1 and other.loads == 0


def test_a_plugin_is_imported_once_per_process(monkeypatch, tmp_path):
    path = _saved(_pipeline(), tmp_path)
    ep = _EntryPoint(PKG, [("Doubler", Doubler)])
    install(monkeypatch, ep)
    for _ in range(3):
        SerializationManager(SklearnSerializer()).load(path)
    assert ep.loads == 1


def test_discovery_can_be_turned_off(monkeypatch, tmp_path):
    path = _saved(_pipeline(), tmp_path)
    ep = _EntryPoint(PKG, [("Doubler", Doubler)])
    install(monkeypatch, ep)
    manager = SerializationManager(SklearnSerializer(discover_plugins=False))
    with pytest.raises(UnsupportedEstimatorError, match="plugin discovery is off"):
        manager.load(path)
    assert ep.loads == 0


def test_discover_plugins_must_be_a_bool():
    with pytest.raises(TypeError, match="discover_plugins"):
        SklearnSerializer(discover_plugins="yes")


def test_custom_estimators_win_over_a_plugin(monkeypatch, tmp_path):
    class Doubler(
        TransformerMixin, BaseEstimator
    ):  # same package and name, other class
        def fit(self, X, y=None):
            return self

        def transform(self, X):
            return np.asarray(X) * 3

    Doubler.__module__ = PKG
    path = _saved(_pipeline(), tmp_path)
    install(monkeypatch, _EntryPoint(PKG, [("Doubler", globals()["Doubler"])]))
    serializer = SklearnSerializer(custom_estimators=[("Doubler", Doubler)])
    loaded = SerializationManager(serializer).load(path)
    assert type(loaded.steps[0][1]) is Doubler


def test_a_plugin_cant_register_another_packages_classes(monkeypatch, tmp_path):
    path = tmp_path / "outsider.json"
    serializer = SklearnSerializer(custom_estimators=[("Outsider", Outsider)])
    SerializationManager(serializer).save(Outsider().fit(X), path)
    install(
        monkeypatch,
        _EntryPoint(PKG, [("Doubler", Doubler), ("Outsider", Outsider)]),
        _EntryPoint("otherpkg", [("Doubler", Doubler)]),
    )
    with pytest.raises(UnsupportedEstimatorError, match="otherpkg.Outsider isn't"):
        _load(path)


def test_a_class_missing_from_the_plugin(monkeypatch, tmp_path):
    path = _saved(_pipeline(), tmp_path)
    install(monkeypatch, _EntryPoint(PKG, []))
    with pytest.raises(
        UnsupportedEstimatorError, match="isn't provided by the installed"
    ):
        _load(path)


def test_a_broken_plugin_warns_and_names_itself(monkeypatch, tmp_path):
    path = _saved(_pipeline(), tmp_path)
    install(
        monkeypatch, _EntryPoint(PKG, ImportError("no module named omplug.discovery"))
    )
    with pytest.warns(UserWarning, match="plugin 'omplug'.*failed to load"):
        with pytest.raises(UnsupportedEstimatorError, match="failed to load"):
            _load(path)
    # Files that don't need it still load.
    _load(_saved(LinearRegression().fit(X, Y), tmp_path, "plain.json"))


def test_package_not_installed_message(tmp_path, monkeypatch):
    path = _saved(_pipeline(), tmp_path)
    monkeypatch.delitem(sys.modules, PKG)
    with pytest.raises(UnsupportedEstimatorError, match="'omplug' isn't installed"):
        _load(path)


def test_a_plugins_functions_are_trusted_before_its_classes_are_built(
    monkeypatch, tmp_path
):
    """The FunctionTransformer step comes first: the plugin is loaded up front."""
    model = make_pipeline(
        FunctionTransformer(halve), Doubler(), LinearRegression()
    ).fit(X, Y)
    path = _saved(model, tmp_path)
    install(monkeypatch, _EntryPoint(PKG, [("Doubler", Doubler)]))
    np.testing.assert_allclose(_load(path).predict(X), model.predict(X))


def _as_format_3(text):
    """A saved document as format 3 wrote it: no estimator_package (nor fingerprint)."""
    doc = json.loads(text)

    def strip(node):
        if isinstance(node, dict):
            node.pop("estimator_package", None)
            node.pop("fingerprint", None)
            for value in node.values():
                strip(value)
        elif isinstance(node, list):
            for value in node:
                strip(value)

    strip(doc)
    doc["metadata"]["openmodels_format_version"] = 3
    return json.dumps(doc)


def test_files_without_packages_dont_use_plugins(monkeypatch, tmp_path):
    old = _as_format_3(_saved(_pipeline(), tmp_path).read_text())
    ep = _EntryPoint(PKG, [("Doubler", Doubler)])
    install(monkeypatch, ep)
    with pytest.raises(UnsupportedEstimatorError, match="Unknown estimator class"):
        SerializationManager(SklearnSerializer()).deserialize(old)
    assert ep.loads == 0


def _node(package, **params):
    return {"estimator_class": "C", "estimator_package": package, "params": params}


# Nodes behind a name, a null or a number are found: only lists of numbers and booleans
# alone are arrays' values and aren't walked (`is_data_array` checks every element).
WALKED_DOC = _node(
    "root",
    steps=[
        ["step", _node("named", inner=_node("nested"))],
        [None, _node("after_null")],
    ],
    coef_=[[0.5, 1.5], [_node("in_array")]],
    flat=[1, 2, _node("in_flat_array")],
    big=list(range(100_000)),
)


@pytest.mark.parametrize(
    "packages",
    [SklearnSerializer._recorded_packages, SklearnSerializer()._package_names],
    ids=["load", "save"],
)
def test_package_walkers_skip_array_values(packages):
    """Load (plugins to import) and save (metadata.packages) don't walk arrays' values: a
    forest's millions of numbers made each walk cost seconds."""
    assert packages(WALKED_DOC) == {
        "root",
        "named",
        "nested",
        "after_null",
        "in_array",
        "in_flat_array",
    }


def test_iter_nodes_is_the_one_walk():
    from openmodels._documents import iter_nodes

    def packages(**kwargs):
        return [n["estimator_package"] for n in iter_nodes(WALKED_DOC, **kwargs)]

    assert packages() == [  # document order
        "root",
        "named",
        "nested",
        "after_null",
        "in_array",
        "in_flat_array",
    ]
    assert packages(nested=False) == ["root"]
    children = iter_nodes(WALKED_DOC["params"], nested=False)
    assert [n["estimator_package"] for n in children] == [
        "named",
        "after_null",
        "in_array",
        "in_flat_array",
    ]
    assert list(iter_nodes({"estimator_class": "C"})) == []  # no params or attributes


def test_a_loaded_plugin_doesnt_make_old_files_names_ambiguous(monkeypatch, tmp_path):
    """A plugin class named like a scikit-learn one (chemotools' PLSRegression) can't be
    picked for a file without packages, so once the plugin is loaded, an old file using the
    scikit-learn class loads it without an "ambiguous" warning, and inspect agrees."""
    shadow = type("StandardScaler", (StandardScaler,), {"__module__": PKG})
    monkeypatch.setattr(sys.modules[PKG], "StandardScaler", shadow, raising=False)
    install(monkeypatch, _EntryPoint(PKG, [("StandardScaler", shadow)]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # registering a name scikit-learn has warns
        writer = SklearnSerializer(custom_estimators=[("StandardScaler", shadow)])
    plugin_file = SerializationManager(writer).serialize(shadow().fit(X))
    old = _as_format_3(_manager_json(StandardScaler().fit(X)))

    serializer = SklearnSerializer()
    manager = SerializationManager(serializer)
    assert type(manager.deserialize(plugin_file)) is shadow  # the plugin is now loaded
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message=".*newer format|.*format version")
        assert type(manager.deserialize(old)) is StandardScaler
    (row,) = openmodels.inspect(old, serializer=serializer).to_dict()["classes"]
    assert row["ambiguous"] is False


# --- inspect and signature ----------------------------------------------------------------


def test_inspect_reports_the_plugin_without_importing_it(monkeypatch, tmp_path):
    path = _saved(_pipeline(), tmp_path)
    ep = _EntryPoint(PKG, [("Doubler", Doubler)])
    install(monkeypatch, ep)
    report = openmodels.inspect(path)
    assert report.ok and ep.loads == 0
    row = next(
        c for c in report.to_dict()["classes"] if c["estimator_class"] == "Doubler"
    )
    assert row["plugin"] == "omplug (omplug-dist 1.2.3)" and row["problem"] is None
    assert "Plugins: omplug (omplug-dist 1.2.3) (installed; imported on load)" in str(
        report
    )


def _halve_status(report):
    (row,) = [f for f in report.functions if f["name"] == "halve"]
    return row["status"]


def test_inspect_trusts_a_plugins_functions_as_load_does(monkeypatch, tmp_path):
    """Load imports the plugin before building anything, so its package's functions are
    allowed; inspect agrees, without importing it."""
    model = make_pipeline(
        FunctionTransformer(halve), Doubler(), LinearRegression()
    ).fit(X, Y)
    path = _saved(model, tmp_path)
    ep = _EntryPoint(PKG, [("Doubler", Doubler)])
    install(monkeypatch, ep)
    report = openmodels.inspect(path)
    assert report.ok, report.problems
    assert _halve_status(report) == "allowed" and ep.loads == 0
    assert cli.main(["inspect", str(path)]) == 0
    _load(path)  # and load agrees


def test_inspect_a_plugin_function_not_imported_yet_is_unchecked(monkeypatch, tmp_path):
    model = make_pipeline(
        FunctionTransformer(halve), Doubler(), LinearRegression()
    ).fit(X, Y)
    path = _saved(model, tmp_path)
    install(monkeypatch, _EntryPoint(PKG, [("Doubler", Doubler)]))
    monkeypatch.delitem(sys.modules, PKG)
    report = openmodels.inspect(path)
    assert report.ok and _halve_status(report) == "unchecked"
    assert PKG not in sys.modules


def test_inspect_refuses_a_plugin_function_without_the_plugin(monkeypatch, tmp_path):
    """Only a plugin load would import counts: not with discovery off, nor for a package
    no estimator in the file names."""
    path = _saved(
        make_pipeline(FunctionTransformer(halve), Doubler(), LinearRegression()).fit(
            X, Y
        ),
        tmp_path,
    )
    install(monkeypatch, _EntryPoint(PKG, [("Doubler", Doubler)]))
    report = openmodels.inspect(
        path, serializer=SklearnSerializer(discover_plugins=False)
    )
    assert _halve_status(report) == "refused"
    only_function = _saved(FunctionTransformer(halve).fit(X), tmp_path, "f.json")
    assert _halve_status(openmodels.inspect(only_function)) == "refused"


def test_inspect_without_a_plugin_reports_the_problem(tmp_path):
    report = openmodels.inspect(_saved(_pipeline(), tmp_path))
    assert not report.ok and "declares no openmodels plugin" in str(report)


def test_signature_uses_the_plugin(monkeypatch, tmp_path):
    path = _saved(Doubler().fit(X), tmp_path)
    install(monkeypatch, _EntryPoint(PKG, [("Doubler", Doubler)]))
    sig = openmodels.signature(path)
    assert (
        sig["outputs"]["task"] == "transformation"
        and "transform" in sig["outputs"]["methods"]
    )


def test_plugin_list(monkeypatch):
    install(monkeypatch, _EntryPoint(PKG, []))
    assert plugins.plugin_list() == [
        {
            "package": PKG,
            "entry_point": "omplug.discovery:estimators",
            "distribution": "omplug-dist 1.2.3",
        }
    ]


# --- Command line -------------------------------------------------------------------------


def test_cli_uses_plugins_and_can_turn_them_off(monkeypatch, tmp_path, capsys):
    path = _saved(_pipeline(), tmp_path)
    install(monkeypatch, _EntryPoint(PKG, [("Doubler", Doubler)]))
    assert cli.main(["inspect", str(path)]) == 0
    assert cli.main(["inspect", str(path), "--no-plugins"]) == 1
    capsys.readouterr()


def test_cli_plugins_command(monkeypatch, capsys):
    install(
        monkeypatch,
        _EntryPoint(PKG, [("Doubler", Doubler)]),
        _EntryPoint("broken", ImportError("nope")),
    )
    assert cli.main(["plugins"]) == 0
    out = capsys.readouterr().out
    assert "omplug: omplug.discovery:estimators (from omplug-dist 1.2.3)" in out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert cli.main(["plugins", "--load"]) == 1
    out = capsys.readouterr().out
    assert "1 classes: Doubler" in out and "error: openmodels plugin 'broken'" in out


def test_cli_plugins_command_without_plugins(capsys):
    assert cli.main(["plugins"]) == 0
    assert "No estimator plugins installed" in capsys.readouterr().out


# --- A real installed plugin --------------------------------------------------------------


def test_an_installed_plugin_package(tmp_path):
    """A package installed with a .dist-info entry point, found by a fresh process."""
    site = tmp_path / "site"
    (site / "omreal").mkdir(parents=True)
    (site / "omreal" / "__init__.py").write_text(textwrap.dedent("""
            import numpy as np
            from sklearn.base import BaseEstimator, TransformerMixin

            class Tripler(TransformerMixin, BaseEstimator):
                def fit(self, X, y=None):
                    self.n_features_in_ = np.asarray(X).shape[1]
                    return self

                def transform(self, X):
                    return np.asarray(X) * 3

            def estimators():
                return [("Tripler", Tripler)]
            """))
    info = site / "omreal-0.1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: omreal\nVersion: 0.1\n"
    )
    (info / "entry_points.txt").write_text(
        "[openmodels.estimators]\nomreal = omreal:estimators\n"
    )
    script = textwrap.dedent(f"""
        import numpy as np
        from omreal import Tripler
        from openmodels import SerializationManager, SklearnSerializer
        path = {str(tmp_path / "tripler.json")!r}
        SerializationManager(SklearnSerializer(discover_plugins=False,
            custom_estimators=[("Tripler", Tripler)])).save(Tripler().fit(np.ones((2, 3))), path)
        print(SerializationManager(SklearnSerializer()).load(path).transform(np.ones((1, 3))).tolist())
        """)
    env = {**os.environ, "PYTHONPATH": str(site)}
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[[3.0, 3.0, 3.0]]"
    listing = subprocess.run(
        [sys.executable, "-m", "openmodels", "plugins", "--load"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert listing.returncode == 0, listing.stderr
    assert "omreal: omreal:estimators (from omreal 0.1)" in listing.stdout
    assert "1 classes: Tripler" in listing.stdout
