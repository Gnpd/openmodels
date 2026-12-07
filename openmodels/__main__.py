"""``python -m openmodels``: the same as the ``openmodels`` command."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
