"""ClassRegistry, the shared class registry, used with a framework of its own.

SklearnSerializer passes scikit-learn's classes and BaseEstimator; nothing in the registry
depends on that. These tests use a made-up base class to show it, and to document the two
indexes: by (package, name) for files that record each class's package, by bare name for
older files.
"""

import warnings

import pytest

import abc
import types

from openmodels.serializers._registry import ClassRegistry, class_by_name, package_of


class Model:
    """A stand-in for a framework's base class (scikit-learn's is BaseEstimator)."""


class Linear(Model):
    pass


class Tree(Model):
    pass


class NotAModel:
    pass


def _other_package(name, cls_name="Linear"):
    """A Model subclass that claims to live in another top-level package."""
    return type(cls_name, (Model,), {"__module__": f"{name}.models"})


def test_builtin_classes_are_indexed_both_ways():
    registry = ClassRegistry({"Linear": Linear, "Tree": Tree}, None, base_class=Model)
    package = package_of(Linear)
    assert registry.by_id == {(package, "Linear"): Linear, (package, "Tree"): Tree}
    assert registry.by_name == {"Linear": Linear, "Tree": Tree}
    assert registry.custom_packages == set()


def test_only_subclasses_of_the_base_class_are_registered():
    registry = ClassRegistry(
        {}, [("Tree", Tree), ("NotAModel", NotAModel)], base_class=Model
    )
    assert registry.by_name == {"Tree": Tree}


def test_same_named_classes_from_two_packages_coexist_by_id():
    other = _other_package("otherpkg")
    with pytest.warns(UserWarning, match="conflicts with built-in"):
        registry = ClassRegistry({"Linear": Linear}, [("Linear", other)], Model)
    assert registry.by_id[(package_of(Linear), "Linear")] is Linear
    assert registry.by_id[("otherpkg", "Linear")] is other
    # A file without packages names only "Linear": the custom class wins, and it's ambiguous.
    assert registry.by_name["Linear"] is other
    assert registry.is_ambiguous("Linear")
    assert not registry.is_ambiguous("Tree")


def test_custom_packages_exclude_main():
    main_cls = type("Script", (Model,), {"__module__": "__main__"})
    pkg_cls = _other_package("mypkg", "Boosted")
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no conflict: different names
        registry = ClassRegistry(
            {}, [("Script", main_cls), ("Boosted", pkg_cls)], base_class=Model
        )
    assert registry.custom_packages == {"mypkg"}


# ==== class_by_name: a class a file names, looked up safely ====


class Abstract(Model, abc.ABC):
    @abc.abstractmethod
    def fit(self):
        pass


_MODULE = types.SimpleNamespace(
    Linear=Linear,
    Model=Model,
    Abstract=Abstract,
    NotAModel=NotAModel,
    make_model=lambda: Linear(),
    _Private=Tree,
)


def test_class_by_name_returns_a_public_concrete_subclass():
    assert class_by_name(_MODULE, "Linear", Model) is Linear


@pytest.mark.parametrize(
    "name",
    ["Model", "Abstract", "NotAModel", "make_model", "_Private", "Missing", 3, None],
    ids=[
        "the-base",
        "abstract",
        "other-class",
        "function",
        "private",
        "missing",
        "int",
        "none",
    ],
)
def test_class_by_name_refuses_anything_else(name):
    assert class_by_name(_MODULE, name, Model) is None


def test_class_by_name_accepts_several_bases():
    assert class_by_name(_MODULE, "Linear", (NotAModel, Model)) is Linear
    assert class_by_name(_MODULE, "NotAModel", (NotAModel, Model)) is None
