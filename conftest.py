"""Make ``backend``/``frontend``/``tools`` importable however pytest is invoked.

Without this, ``pytest`` (as opposed to ``python -m pytest``) puts the ``tests``
directory on ``sys.path`` instead of the repository root, and every test module
fails to import the packages under test.
"""
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
