"""Marks every test under test/third_party with ``third_party``, which ``addopts`` deselects by
default (see pyproject.toml). Run them with ``task test:third-party``, or one package's with
``task test:chemotools`` / ``task test:ikpls``."""

from pathlib import Path

import pytest

_HERE = Path(__file__).parent


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    # Before the -m deselection, which runs in the same hook.
    for item in items:
        if _HERE in item.path.parents:
            item.add_marker(pytest.mark.third_party)
