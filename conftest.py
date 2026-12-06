# Registers sklearn's own conftest as a plugin - required because some of the sklearn test
# modules reused wholesale under test/upstream/ (see test/upstream/cross_decomposition/ for the
# worked example) depend on fixtures sklearn defines there, e.g. `global_random_seed`, which is
# wired up via a pytest_generate_tests hook. pytest only allows pytest_plugins to be declared in
# a conftest.py at the true rootdir, which is why this lives here rather than under test/.
#
# Recipe for reusing another sklearn test module (e.g. sklearn/svm/tests/test_svm.py):
#   1. mkdir test/upstream/<package>/ with an empty __init__.py.
#   2. test/upstream/<package>/conftest.py: a module-scoped autouse fixture wrapping
#      openmodels.test_helpers.roundtrip_fit around the estimator classes that module's tests
#      exercise, e.g.:
#          @pytest.fixture(scope="module", autouse=True)
#          def _roundtrip_something():
#              with roundtrip_fit(EstimatorA, EstimatorB):
#                  yield
#   3. test/upstream/<package>/test_<module>_upstream.py, a one-liner:
#          from sklearn.<package>.tests.test_<module> import *  # noqa: F401,F403
#   4. Run it and skim the output. Not everything in an upstream test file is fair game as a
#      round-trip check (some test private helper functions unrelated to any estimator - that's
#      harmless bonus coverage) and not everything that fails is openmodels's fault (some fail
#      identically against a bare, unpatched estimator - verify with roundtrip_fit removed
#      before assuming a failure is a real serialization gap; see
#      test/conformance/test_estimator_conformance.py's KNOWN_ROUNDTRIP_XFAILS for the established pattern
#      of documenting which is which, with reasons).
import re
from pathlib import Path

import pytest

# Imported before any test module: openmodels' estimator registry (ALL_ESTIMATORS) is built from
# all_estimators() at import, which also lists scikit-learn's experimental Halving searches once
# something has enabled them (sklearn.utils.estimator_checks does, in the conformance tests).
# Importing it here first gives every run the same registry, whatever path or tier is collected.
import openmodels  # noqa: F401

pytest_plugins = ["sklearn.conftest"]

# ==== Test tiers ====
# Every test sits in a folder of test/ that names its tier; the folder's marker is added here, so
# no test needs a decorator and `pytest -m unit` (`task test:fast`), `-m roundtrip`, ... select by
# folder. The opt-in suites (`sweep`, `third_party`) are deselected unless the -m expression names
# them. That can't be a `-m` in addopts: a -m on the command line replaces it, so
# `pytest -m roundtrip` would also run the 2,000 sweep tests.

_TEST_ROOT = Path(__file__).parent / "test"
TIERS = ("unit", "security", "roundtrip", "conformance", "upstream", "third_party")
OPT_IN = ("sweep", "third_party")


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    # tryfirst: before pytest's own -m deselection, which reads these markers.
    misplaced = set()
    for item in items:
        try:
            folder = item.path.relative_to(_TEST_ROOT).parts[0]
        except ValueError:
            continue  # not under test/ (e.g. a doctest elsewhere)
        if folder in TIERS:
            item.add_marker(getattr(pytest.mark, folder))
        else:
            misplaced.add(str(item.path.relative_to(_TEST_ROOT.parent)))
    if misplaced:
        raise pytest.UsageError(
            f"Tests outside the tier folders {TIERS} of test/ would run in no tier: "
            f"{sorted(misplaced)}. Move them into one."
        )
    expression = config.option.markexpr or ""
    skipped = [m for m in OPT_IN if not re.search(rf"\b{m}\b", expression)]
    if skipped:
        kept = [i for i in items if not any(i.get_closest_marker(m) for m in skipped)]
        if len(kept) != len(items):
            config.hook.pytest_deselected(items=[i for i in items if i not in kept])
            items[:] = kept
