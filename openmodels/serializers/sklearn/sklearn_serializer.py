"""
Scikit-learn model serializer for the OpenModels library: `SklearnSerializer`.

It turns an estimator into a dictionary (params, fitted attributes, their type maps and a
metadata block) and back. This module holds the orchestration; the rest of the package:

- `mixins/`: one mixin per family of scikit-learn types (trees, losses, kernels, scorers,
  CV splitters, ...), each with its save and load handlers. Their order in the class's base
  list is the save order.
- `_estimators.py`: the built-in estimator registry and the tested scikit-learn versions.
- `_attributes.py`: which fitted attributes are saved.
- `_load_hooks.py`: what runs on an estimator after it's loaded (rebuilds, checks, warnings),
  in order.
- `_state_validation.py`, `_tree_validation.py`: checks that loaded state is consistent.

NumPy, SciPy and Python types come from the shared layer (`openmodels.serializers.base` and
`openmodels.serializers.mixins`), which knows nothing of scikit-learn.
"""

from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Set,
    Tuple,
    Type,
    Optional,
    Union,
)
import numpy as np
import inspect
from importlib.util import find_spec


import sklearn
from sklearn.base import BaseEstimator, check_is_fitted
from sklearn.exceptions import NotFittedError
from sklearn.utils import Bunch

# Private, but its tree-building code (NeighborsBase._fit) is identical across TESTED_VERSIONS;
# see _load_hooks.rebuild_neighbors_tree.
from sklearn.neighbors._base import NeighborsBase

from openmodels.exceptions import (
    SerializationError,
    UnsupportedEstimatorError,
)
from openmodels.serializers.sklearn._attributes import (  # noqa: F401 (re-exports, see below)
    # Unused here: re-exported, since released versions defined them in this module.
    ATTRIBUTE_EXCEPTIONS,
    GENERIC_PRIVATE_ATTRIBUTES,
    extract_attributes,
)
from openmodels.serializers.sklearn._estimators import (  # noqa: F401 (re-exports, see below)
    ALL_ESTIMATORS,
    NOT_SUPPORTED_ESTIMATORS,
    # Unused here: re-exported, since released versions defined it in this module.
    TESTED_VERSIONS,
    check_sklearn_version,
    supported_estimators,
)
from openmodels.serializers.sklearn._load_hooks import (
    NEIGHBORS_TREE_INPUTS,
    POST_LOAD_HOOKS,
)
from openmodels.protocols import ModelSerializer
from openmodels.serializers._metadata import (  # noqa: F401 (re-export, see below)
    # Unused here: re-exported, since released versions defined it in this module.
    OPENMODELS_FORMAT_VERSION,
    build_metadata,
    check_format_version,
    check_package_versions,
    resolve_package_version,
)
from openmodels import plugins as _plugins
from openmodels._documents import is_data_array
from openmodels.serializers._registry import ClassRegistry, package_of as _package_of
from openmodels.serializers.base import UnsupportedValueError
from openmodels.serializers.mixins.numpy import NumpySerializerMixin
from openmodels.serializers.mixins.scipy import ScipySerializerMixin
from openmodels.serializers.sklearn.mixins.birch import BirchSerializerMixin
from openmodels.serializers.sklearn.mixins.cv_splitters import CVSplitterSerializerMixin
from openmodels.serializers.sklearn.mixins.estimator_collections import (
    EstimatorCollectionSerializerMixin,
)
from openmodels.serializers.sklearn.mixins.kernels import KernelSerializerMixin
from openmodels.serializers.sklearn.mixins.losses import (  # noqa: F401 (re-export)
    # Unused here: re-exported, since released versions defined it in this module.
    LOSS_CLASS_REGISTRY,
    LossSerializerMixin,
)
from openmodels.serializers.sklearn.mixins.misc import SklearnMiscSerializerMixin
from openmodels.serializers.sklearn.mixins.mlp_optimizer import (
    MLPOptimizerSerializerMixin,
)
from openmodels.serializers.sklearn.mixins.scorers import ScorerSerializerMixin
from openmodels.serializers.sklearn.mixins.trees import TreeSerializerMixin
import warnings

ConverterFunc = Callable[[Any], Any]


def _restore_tuple_param(estimator_cls: type, name: str, value: Any) -> Any:
    """
    Turn a param that came back as a list into the tuple its estimator requires. Every format
    stores tuples as lists (JSON has no tuple type, and the type map recording the tuple goes
    through JSON too), but scikit-learn's param validation rejects a list for params declared
    tuple-only - e.g. `MinMaxScaler.feature_range` or `CountVectorizer.ngram_range` - so the
    loaded model couldn't be fitted again. A param is converted only when its class's
    `_parameter_constraints` allow `tuple` but not `list` or "array-like"; classes without
    constraints (most third-party estimators) are left unchanged, and so are params declared
    "no_validation" (a string, not a list).
    """
    if not isinstance(value, list):
        return value
    constraints = getattr(estimator_cls, "_parameter_constraints", {}).get(name, [])
    if (
        isinstance(constraints, list)
        and tuple in constraints
        and list not in constraints
        and "array-like" not in constraints
    ):
        return tuple(value)
    return value


class SklearnSerializer(
    ModelSerializer,
    # --- Save precedence: the class's own handler first (estimators), then each base's, in
    # this order; the first match wins. Pinned by test_handler_order.py (no shadowing, and
    # the exact MRO). ---
    TreeSerializerMixin,  # KDTree/BallTree, Tree, TreePredictor, _BisectingTree
    EstimatorCollectionSerializerMixin,  # every ndarray; plain and masked ones go to NumPy
    BirchSerializerMixin,  # _CFNode
    LossSerializerMixin,  # BaseLoss
    KernelSerializerMixin,  # GP kernels (also routes {"kernel_type", "params"} on load)
    ScorerSerializerMixin,  # _CurveScorer, _Scorer
    SklearnMiscSerializerMixin,  # _CalibratedClassifier, make_column_selector, DistanceMetric
    CVSplitterSerializerMixin,  # KFold, ShuffleSplit, ... ("cv_splitter")
    MLPOptimizerSerializerMixin,  # SGDOptimizer, AdamOptimizer
    NumpySerializerMixin,  # shared
    ScipySerializerMixin,  # shared
):  # SerializerMixin (Python types; Callable last) comes last
    """
    Serializer for scikit-learn estimators.

    This class provides methods to convert scikit-learn estimators to and from
    dictionary representations, which can then be used with various format converters.

    The serializer supports a wide range of scikit-learn estimators and handles
    the conversion of numpy arrays and other non-JSON-serializable types.

    Parameters
    ----------
    custom_estimators : callable, list, tuple, or dict, optional
        Optional collection of third-party or custom estimator classes to support during
        serialization and deserialization. This can be:

        - A callable returning an iterable or dict of (name, class) pairs (e.g., a function like ``all_estimators``).
        - A list or tuple of (name, class) pairs.
        - A dict mapping estimator names to their classes.
        - A single (name, class) pair, or a list mixing any of the above (e.g.
          ``[("MyEstimator", MyEstimator), all_estimators]``).

        These estimators are merged into the serializer's internal registry for this instance only,
        allowing support for custom or external estimators without affecting the global registry.

        Classes are identified by (top-level package, class name), so a custom class sharing a
        built-in's name (e.g. chemotools' ``MinMaxScaler``) coexists with it. Only files
        without ``estimator_package`` (format v1-v3) resolve by bare name, where the custom
        class wins.

    discover_plugins : bool, default=True
        Use classes from installed estimator plugins: packages declaring an
        ``openmodels.estimators`` entry point (see `openmodels.plugins`). A plugin is
        imported only when a file names a class from its package, at most once per process,
        and only registers classes of its own package; ``custom_estimators`` take precedence.
        Files without ``estimator_package`` (format v1-v3) don't use plugins. Pass False to
        load only scikit-learn and ``custom_estimators`` classes.

    trusted_function_modules : iterable of str, optional
        Modules (and their submodules) from which deserialization may import and return
        functions referenced by the file, e.g. the ``func`` of a ``FunctionTransformer``.
        By default only already-imported functions from numpy, scipy, scikit-learn and the
        packages of registered custom estimators are allowed; anything else raises
        ``DeserializationError``. Functions defined in ``__main__`` are never allowed.
        Trusting ``"builtins"`` (e.g. for ``func=abs``) makes every builtin loadable,
        including ``eval``, ``exec`` and ``open``.

    include_training_state : bool, default=False
        Also save training state too large to save by default, which a loaded model only
        needs to continue training with ``partial_fit`` or ``warm_start`` exactly as the
        original would. Today that's ``MLPClassifier``/``MLPRegressor``'s optimizer
        (``_optimizer``: Adam's moment arrays or SGD's velocities, one or two more copies of
        the weights), so ``partial_fit`` continues exactly like the original. Without it,
        such a model still loads and predicts the same, and ``partial_fit`` starts a fresh
        optimizer. Other estimators' training state is small
        and always saved. Applies to nested estimators too (e.g. an MLP in a ``Pipeline``).

    References
    ----------
    .. [1] scikit-learn developer guide:
       https://scikit-learn.org/stable/developers/develop.html

    .. [2] ``sklearn.utils.discovery.all_estimators``:
       https://scikit-learn.org/stable/modules/generated/sklearn.utils.discovery.all_estimators.html

    .. [3] ``skltemplate.utils.discovery.all_estimators`` (project template):
       https://contrib.scikit-learn.org/project-template/generated/skltemplate.utils.discovery.all_estimators.html

    Notes
    -----
    For third-party packages compatible with scikit-learn, it is recommended to implement
    an ``all_estimators()`` utility following the scikit-learn API and template above.
    This enables automatic discovery and integration of custom estimators for serialization.

    If you are maintaining a scikit-learn compatible package, let us know!
    We are happy to extend our testing to include your estimators, ensuring everything works
    smoothly and that we cover any unique types or patterns used in your library.

    To request official support for your package, please open an issue at:
    https://github.com/Gnpd/openmodels/issues

    """

    def __init__(
        self,
        custom_estimators: Optional[
            Union[
                Callable[..., Any],
                List[Any],
                Tuple[Any, ...],
                Dict[str, Type[BaseEstimator]],
            ]
        ] = None,
        trusted_function_modules: Iterable[str] = (),
        include_training_state: bool = False,
        discover_plugins: bool = True,
    ):
        if not isinstance(include_training_state, bool):
            raise TypeError(
                "include_training_state must be True or False, got "
                f"{include_training_state!r}"
            )
        self._include_training_state = include_training_state
        if not isinstance(discover_plugins, bool):
            raise TypeError(
                f"discover_plugins must be True or False, got {discover_plugins!r}"
            )
        self._discover_plugins = discover_plugins
        # Plugin packages already looked up by this serializer, and their load errors.
        self._plugins_used: Set[str] = set()
        self._plugin_errors: Dict[str, str] = {}
        self._registry = ClassRegistry(
            ALL_ESTIMATORS, custom_estimators, base_class=BaseEstimator
        )
        # The registry's own dicts, under the names code and tests read. _by_name is the
        # bare-name index (custom classes winning), only for files without
        # estimator_package (format v1-v3); _all_estimators is kept as an alias of it.
        self._by_name: Dict[str, Type] = self._registry.by_name
        self._all_estimators = self._by_name
        self._by_id: Dict[Tuple[str, str], Type] = self._registry.by_id
        self._custom_packages: Set[str] = self._registry.custom_packages
        self._trusted_function_modules: Tuple[str, ...] = tuple(
            trusted_function_modules
        )
        # Bare names already warned about as ambiguous during the current deserialize() call.
        self._ambiguity_warned: Set[str] = set()

    # --- Helpers ---
    def _allowed_function_roots(self) -> Set[str]:
        # Registered custom estimators' packages (scikit-learn's own comes from
        # SklearnTypeMixin): already imported, so their functions resolve without importing
        # anything.
        return super()._allowed_function_roots() | self._custom_packages

    def _is_trusted_function_module(self, module_name: str) -> bool:
        return any(
            module_name == trusted or module_name.startswith(trusted + ".")
            for trusted in self._trusted_function_modules
        )

    def _resolve_class(self, data: Dict[str, Any]) -> Type:
        """
        Resolve the class of a serialized estimator node by (package, class name), or by bare
        name for files without "estimator_package" (format v1-v3, custom estimators winning).
        Only registered classes are reachable: nothing named by the file is ever imported.
        """
        name = data["estimator_class"]
        package = data.get("estimator_package")
        if package is not None:
            cls = self._by_id.get((package, name))
            if cls is None and package == "sklearn":
                # A class from a newer (or older) scikit-learn than the one installed, e.g.
                # _TemperatureScaling (scikit-learn >= 1.8).
                raise UnsupportedEstimatorError(
                    f"sklearn.{name} isn't available in the installed scikit-learn "
                    f"{sklearn.__version__}. Load this model with the scikit-learn version it "
                    f"was saved with (metadata.packages in the file)."
                )
            if cls is None:
                raise UnsupportedEstimatorError(
                    self._unregistered_message(package, name)
                )
            return cls

        cls = self._by_name.get(name)
        if cls is None:
            raise UnsupportedEstimatorError(f"Unknown estimator class '{name}'")
        if name not in self._ambiguity_warned and (self._registry.is_ambiguous(name)):
            self._ambiguity_warned.add(name)
            warnings.warn(
                f"'{name}' resolved to {_package_of(cls)} (custom estimators win for files "
                f"without estimator_package); re-save the model to record its package",
                UserWarning,
            )
        return cls

    # --- Plugins ---
    def _use_plugin(self, package: str) -> None:
        """Register the classes of `package`'s installed plugin (imports it). Only called
        for a package `_plugin_on_load` accepts."""
        self._plugins_used.add(package)
        pairs, error = _plugins.load(package, BaseEstimator)
        if error:
            self._plugin_errors[package] = error
        for _, cls in pairs:
            self._registry.add_plugin_class(cls)
        if pairs:
            self._custom_packages.add(package)

    def _use_plugins_for(self, data: Any) -> None:
        """Load the plugins for every package the document's estimators name, before
        anything is built (so the plugins' functions are trusted wherever they appear).
        """
        for package in sorted(self._plugin_packages_on_load(data)):
            self._use_plugin(package)

    def _plugin_packages_on_load(self, data: Any) -> Set[str]:
        """Packages whose installed plugin loading `data` would import first (not imported
        yet), without importing anything: what `_use_plugins_for` loads, and what
        `openmodels.inspect` checks the file's functions against."""
        if not self._discover_plugins:
            return set()
        packages: Set[str] = set()
        self._collect_recorded_packages(data, packages)
        return {p for p in packages if self._plugin_on_load(p)}

    def _collect_recorded_packages(self, data: Any, packages: Set[str]) -> None:
        """Add the "estimator_package" of every estimator node in `data` to `packages`.
        Arrays' values (`is_data_array`) hold no estimators and aren't walked."""
        if isinstance(data, dict):
            package = data.get("estimator_package")
            if isinstance(package, str) and "estimator_class" in data:
                packages.add(package)
            for value in data.values():
                self._collect_recorded_packages(value, packages)
        elif isinstance(data, list) and not is_data_array(data):
            for item in data:
                self._collect_recorded_packages(item, packages)

    def _unregistered_message(self, package: str, name: str) -> str:
        if package in self._plugin_errors:
            return f"{package}.{name} can't be loaded: {self._plugin_errors[package]}"
        if self._discover_plugins and package in _plugins.available():
            if package in self._plugins_used:
                return (
                    f"{package}.{name} isn't provided by the installed plugin "
                    f"{_plugins.describe(package)}; the file may need another version of "
                    f"'{package}' (see metadata.packages)"
                )
            return f"{package}.{name} is not registered"
        try:
            installed = find_spec(package) is not None
        except (ImportError, ValueError):
            installed = False
        if not installed:
            return (
                f"{package}.{name} is not registered: '{package}' isn't installed. "
                f"Install it, then pass it via custom_estimators if it doesn't declare an "
                f"openmodels plugin"
            )
        return (
            f"{package}.{name} is not registered; '{package}' declares no openmodels plugin"
            f"{'' if self._discover_plugins else ' (plugin discovery is off)'}, so pass "
            f"it via custom_estimators"
        )

    def _registered_class(self, data: Dict[str, Any]) -> Optional[Type]:
        """The class an estimator node would load as, or None if it wouldn't resolve. Quiet
        (no ambiguity warning) and imports nothing. Used by `openmodels.signature`."""
        warned = set(self._ambiguity_warned)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return self._resolve_class(data)
        except Exception:
            return None
        finally:
            self._ambiguity_warned = warned

    def _class_status(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """How an estimator node's class would resolve on load, without building anything:
        ``{"resolved_package": str or None, "problem": str or None, "ambiguous": bool}``.
        `ambiguous` is True for a node without "estimator_package" whose class name more than
        one registered package provides (the bare name picks one, custom classes winning).
        Used by `openmodels.inspect`."""
        name = data.get("estimator_class")
        status: Dict[str, Any] = {
            "resolved_package": None,
            "problem": None,
            "ambiguous": False,
            "plugin": None,
        }
        if not isinstance(name, str):
            status["problem"] = "estimator_class isn't a string"
            return status
        if name in NOT_SUPPORTED_ESTIMATORS:
            status["problem"] = f"Unsupported estimator class: {name}"
            return status
        warned = set(self._ambiguity_warned)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cls = self._resolve_class(data)
        except UnsupportedEstimatorError as e:
            package = data.get("estimator_package")
            if self._plugin_on_load(package):
                # Not imported here: an installed plugin provides the package on load.
                status["resolved_package"] = package
                status["plugin"] = self._plugin_label(str(package))
            else:
                status["problem"] = str(e)
            return status
        finally:
            self._ambiguity_warned = warned
        status["resolved_package"] = _package_of(cls)
        status["ambiguous"] = data.get(
            "estimator_package"
        ) is None and self._registry.is_ambiguous(name)
        return status

    def _plugin_on_load(self, package: Any) -> bool:
        """Whether an installed, not yet imported plugin would provide `package` on load."""
        if (
            not isinstance(package, str)
            or not self._discover_plugins
            or package == "sklearn"
            or package in self._plugins_used
        ):
            return False
        return package in _plugins.available()

    @staticmethod
    def _plugin_label(package: str) -> Optional[str]:
        return _plugins.describe(package)

    # The scikit-learn version check (a warning, see _estimators.check_sklearn_version).
    _check_version = staticmethod(check_sklearn_version)

    @staticmethod
    def all_estimators(
        type_filter: Optional[str] = None,
    ) -> List[Tuple[str, Type[BaseEstimator]]]:
        """
        Get all scikit-learn supported estimators.

        Parameters
        ----------
        type_filter : str, optional
            If provided, filter estimators by type (e.g., 'classifier', 'regressor').

        Returns
        -------
        list of tuple
            List of (name, class) pairs for supported estimators.
        """
        return supported_estimators(type_filter)

    def _node_type(self, item: Any) -> Any:
        """scikit-learn's own type tags (see SerializerMixin._node_type)."""
        tag = super()._node_type(item)
        if tag is not None:
            return tag
        if isinstance(item, BaseEstimator):
            # For estimators, return their class name instead of just 'BaseEstimator'
            return item.__class__.__name__
        return None

    def _typed_dict_tag(self, item: dict) -> Optional[str]:
        # A Bunch (e.g. Voting*/Stacking*'s named_estimators_) comes back as a Bunch, see
        # convert_from_serializable.
        if isinstance(item, Bunch):
            return "Bunch"
        return super()._typed_dict_tag(item)

    def _serialize_values(
        self, model: BaseEstimator, values: dict, types_map: dict
    ) -> dict:
        """
        An estimator's params or attributes, serialized (see `_keep_empty_array_shapes`). A
        value without a handler is refused, naming where it sits, e.g. `Can't serialize
        MyRegressor.solver_ (mypackage._solvers.Solver): ...`. The innermost estimator names it, so
        an outer one (a Pipeline) doesn't wrap the message again.
        """
        serialized = {}
        for key, value in values.items():
            try:
                serialized[key] = self.convert_to_serializable(value)
            except UnsupportedValueError as e:
                raise SerializationError(
                    f"Can't serialize {type(model).__name__}.{key} ({e.type_name}): no "
                    "handler for this type"
                ) from e
        return self._keep_empty_array_shapes(values, serialized, {"dict": types_map})

    def _keep_empty_array_shapes(
        self, value: Any, serialized: Any, value_type: Any
    ) -> Any:
        """
        Swap in `_empty_ndarray_form` for each empty array whose nested lists would lose its
        shape. It follows the type map through lists, tuples and typed dicts, so the form
        appears only where loading decodes the value by its `ndarray` tag; what handlers
        write (trees, kernels, ...) keeps its lists, which they rebuild themselves.
        """
        if isinstance(value, np.ndarray) and value_type == "ndarray":
            return self._empty_ndarray_form(value) or serialized
        if isinstance(value_type, dict) and "tuple" in value_type:
            value_type = value_type["tuple"]
        if isinstance(value, (list, tuple)) and isinstance(value_type, (list, tuple)):
            return [
                self._keep_empty_array_shapes(v, s, t)
                for v, s, t in zip(value, serialized, value_type)
            ]
        # A dict (its "dict" entry, next to "key_types" for non-string keys), or a dict typed
        # under its own name (a Bunch, see `_typed_dict_tag`).
        item_types = None
        if isinstance(value_type, dict):
            item_types = value_type.get("dict")
            if item_types is None and len(value_type) == 1:
                item_types = next(iter(value_type.values()))
        if (
            isinstance(value, dict)
            and isinstance(serialized, dict)
            and isinstance(item_types, dict)
        ):
            # Keys are saved as text, in the same order (see `_get_dict_types`).
            return {
                key: self._keep_empty_array_shapes(v, s, item_types.get(key))
                for (key, s), v in zip(serialized.items(), value.values())
            }
        return serialized

    def convert_from_serializable(
        self, value: Any, value_type: Any = "none", value_dtype: Optional[str] = None
    ) -> Any:
        # Every estimator node goes through _deserialize_core (and so _resolve_class),
        # whatever its type tag: an unregistered class name has no tag handler and would
        # otherwise silently come back as a raw dict instead of raising.
        if (
            isinstance(value, dict)
            and "estimator_class" in value
            and isinstance(value_type, str)
            and value_type != "dict"
        ):
            return self._deserialize_core(value)
        # A Bunch (e.g. Voting*/Stacking*'s named_estimators_) is typed like a dict, under
        # its own name (see _typed_dict_tag).
        if (
            isinstance(value_type, dict)
            and len(value_type) == 1
            and isinstance(value_type.get("Bunch"), dict)
            and isinstance(value, dict)
        ):
            return Bunch(
                **self._deserialize_typed_dict(value, value_type["Bunch"], value_dtype)
            )
        return super().convert_from_serializable(value, value_type, value_dtype)

    # --- Handlers ---
    def _get_serializer_handlers(self):
        # Estimators first; every other sklearn type's handlers come from the mixins, in
        # base-class order (see the class).
        return [
            (BaseEstimator, self._serialize_core),
        ] + super()._get_serializer_handlers()

    def _get_deserializer_handlers(self):
        # Estimators, last: their nodes are routed by content (convert_from_serializable),
        # so a custom estimator named like another tag (e.g. "Generator") never takes it.
        estimator_handlers = [
            (est_name, self._deserialize_core) for est_name in self._by_name.keys()
        ]
        return super()._get_deserializer_handlers() + estimator_handlers

    def _serialize_core(self, model: BaseEstimator) -> Dict[str, Any]:
        """
        Serialize a scikit-learn estimator to a dictionary, without the root-only
        "metadata" block (see `serialize`). This is the method used for every
        recursive/nested estimator (a `Pipeline` step, a `VotingClassifier`'s
        `estimators_`, ...) so that "metadata" is never duplicated below the true root.

        Parameters
        ----------
        model : BaseEstimator
            The scikit-learn estimator to serialize.

        Returns
        -------
        Dict[str, Any]
            A dictionary representation of the model.
        """
        # Extract and build estimator params and its types/dtypes map
        params = model.get_params(deep=False)
        param_types, param_dtypes = self._get_type_maps(params)

        # Build serializable estimator including extra info
        serialized_estimator = {
            "estimator_class": model.__class__.__name__,
            "estimator_package": _package_of(type(model)),
            "params": self._serialize_values(model, params, param_types),
            "param_types": param_types,
            "param_dtypes": param_dtypes,
        }

        try:
            check_is_fitted(model)
        except NotFittedError:
            return serialized_estimator

        # Extract and build fitted attributes and its types/dtypes map
        attributes = extract_attributes(model, self._include_training_state)
        attribute_types, attribute_dtypes = self._get_type_maps(attributes)

        serializable_attributes = self._serialize_values(
            model, attributes, attribute_types
        )

        return {
            **serialized_estimator,
            "attributes": serializable_attributes,
            "attribute_types": attribute_types,
            "attribute_dtypes": attribute_dtypes,
        }

    # The installed version of a package, looked up through the class so tests (and
    # subclasses) can replace it.
    _resolve_package_version = staticmethod(resolve_package_version)

    def _collect_package_names(self, serialized: Any, names: Set[str]) -> None:
        """
        Recursively walk an already-serialized estimator dict (params/attributes, however
        deeply nested) and collect the top-level package name of every estimator class found
        in it, from each node's own "estimator_package" - this is what lets a composite
        estimator mixing packages (e.g. a scikit-learn `Pipeline` with a third-party step)
        report every package involved, not just the outermost one. Nodes without the field
        fall back to the bare-name class registry. Arrays' values (`is_data_array`) hold no
        estimators and aren't walked.
        """
        if isinstance(serialized, dict):
            estimator_class = serialized.get("estimator_class")
            if estimator_class is not None:
                package = serialized.get("estimator_package")
                if package is None:
                    cls = self._by_name.get(estimator_class)
                    package = _package_of(cls) if cls is not None else None
                if package is not None:
                    names.add(package)
            for value in serialized.values():
                self._collect_package_names(value, names)
        elif isinstance(serialized, (list, tuple)) and not is_data_array(serialized):
            for item in serialized:
                self._collect_package_names(item, names)

    def serialize(self, model: BaseEstimator) -> Dict[str, Any]:
        """
        Serialize a scikit-learn estimator to a dictionary.

        This method extracts relevant attributes from the model, converts them to
        JSON-serializable types, and returns a dictionary representation of the model,
        with a "metadata" block (producer/format bookkeeping) attached at the root.

        Parameters
        ----------
        model : BaseEstimator
            The scikit-learn estimator to serialize.

        Returns
        -------
        Dict[str, Any]
            A dictionary representation of the model.

        Raises
        ------
        SerializationError
            If there's an error during serialization.

        Examples
        --------
        >>> from sklearn.linear_model import LogisticRegression
        >>> from sklearn.datasets import make_classification
        >>> X, y = make_classification(n_samples=100, n_features=20, n_classes=2)
        >>> model = LogisticRegression().fit(X, y)
        >>> serializer = SklearnSerializer()
        >>> serialized_dict = serializer.serialize(model)
        """
        serialized_estimator = self._serialize_core(model)

        # The domain package is always a dependency, even when no class in the tree is its own.
        package_names: Set[str] = {"sklearn"}
        self._collect_package_names(serialized_estimator, package_names)
        packages = {
            name: self._resolve_package_version(name) for name in sorted(package_names)
        }

        metadata = build_metadata("sklearn", sklearn.__version__, packages)
        return {**serialized_estimator, "metadata": metadata}

    def deserialize(self, data: Dict[str, Any]) -> BaseEstimator:
        """
        Deserialize a dictionary representation back into a scikit-learn estimator.

        This method reconstructs a scikit-learn estimator from its dictionary
        representation, converting attributes back to their original types.

        Parameters
        ----------
        data : Dict[str, Any]
            The dictionary representation of the model.

        Returns
        -------
        BaseEstimator
            The deserialized scikit-learn estimator.

        Raises
        ------
        UnsupportedEstimatorError
            If the estimator class is not supported.

        Examples
        --------
        >>> serializer = SklearnSerializer()
        >>> deserialized_model = serializer.deserialize(serialized_dict)
        >>> predictions = deserialized_model.predict(X_test)
        """
        # Version control check. `data` itself is the fallback for pre-v2 files, which have
        # no nested "metadata" key and carried these fields flat at the top level instead.
        metadata = data.get("metadata", data)
        format_version = metadata.get("openmodels_format_version")
        if "domain_version" in metadata:
            sklearn_version = metadata["domain_version"]
        elif format_version is None or (
            isinstance(format_version, (int, float)) and format_version <= 2
        ):
            # v1/v2 files have no domain_version; their producer_version always held the
            # scikit-learn version. From v3 on it's the writing tool's version, so it must
            # never be compared against scikit-learn.
            sklearn_version = metadata.get("producer_version")
        else:
            sklearn_version = None
        self._check_version(sklearn_version)
        # v2 files called this map "producers".
        check_package_versions(
            metadata.get("packages", metadata.get("producers")),
            skip="sklearn",  # checked above, against TESTED_VERSIONS
            resolve=self._resolve_package_version,
        )
        check_format_version(format_version)

        self._ambiguity_warned = set()
        self._use_plugins_for(data)
        return self._deserialize_core(data)

    def _deserialize_core(self, data: Dict[str, Any]) -> BaseEstimator:
        """
        Reconstruct a scikit-learn estimator from its dictionary representation, without
        reading the root-only "metadata" block (see `deserialize`). This is the method used
        for every recursive/nested estimator dict.
        """
        # Reset per-call scratch state used by _deserialize_cfnode/_resolve_birch_leaf_links.
        self._reset_birch_leaf_links()

        estimator_class = data["estimator_class"]
        if estimator_class in NOT_SUPPORTED_ESTIMATORS:
            raise UnsupportedEstimatorError(
                f"Unsupported estimator class: {estimator_class}"
            )

        # Reconstruct params with correct types/dtypes
        params = data.get("params", {})
        param_types = data.get("param_types", {})
        param_dtypes = data.get("param_dtypes", {})

        # Ensure tuples are reconstructed correctly
        for key, value in params.items():
            if param_types.get(key) == "tuple" and isinstance(value, list):
                params[key] = tuple(value)

        # Get valid constructor arguments for the estimator
        estimator_cls = self._resolve_class(data)
        valid_args = list(inspect.signature(estimator_cls.__init__).parameters.keys())
        # Remove 'self' if present
        valid_args = [arg for arg in valid_args if arg != "self"]

        reconstructed_params = {}
        for param_name, param_value in params.items():
            # Only include params that are valid constructor arguments
            if param_name not in valid_args:
                continue
            param_type = param_types.get(param_name)
            param_dtype = param_dtypes.get(param_name) or None
            reconstructed_params[param_name] = _restore_tuple_param(
                estimator_cls,
                param_name,
                self.convert_from_serializable(param_value, param_type, param_dtype),
            )
        model = estimator_cls(**reconstructed_params)

        if "attributes" not in data:
            return model  # Unfitted model

        # A neighbors estimator's search tree is rebuilt after the loop from the estimator's
        # own state; a stored one (which lacks the metric and leaf_size) isn't loaded then.
        rebuilds_tree = isinstance(model, NeighborsBase) and all(
            key in data["attributes"] for key in NEIGHBORS_TREE_INPUTS
        )
        for attribute, value in data["attributes"].items():
            attr_type = data["attribute_types"].get(attribute)
            attr_dtype = data.get("attribute_dtypes", {}).get(attribute) or None

            if attribute == "_tree" and rebuilds_tree:
                continue
            # Every attribute, trees included (their tags are TreeSerializerMixin's; search
            # trees' owners rebuild them after the loop).
            setattr(
                model,
                attribute,
                self.convert_from_serializable(value, attr_type, attr_dtype),
            )

        # Rebuilds, validations and warnings, in order (see _load_hooks).
        for hook in POST_LOAD_HOOKS:
            hook(self, model, data)

        return model
