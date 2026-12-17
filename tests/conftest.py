"""Test-session setup.

Every test is marked ``all``, so ``pytest -m all`` runs the whole suite while the default run
(``pytest``, see ``addopts`` in pyproject.toml) skips the slow suites -- ``models`` and
``imports``. The hook runs ``tryfirst`` so the ``all`` marker is on every item before pytest's
``-m`` filtering sees them.

It also raises the open-files headroom the supported-model tests need: mlx-vlm memmaps each PLE
shard (a 128-shard table is ~130 open files for one model) and flow's store opens every checkpoint
file, so those tests run against a far higher fd limit than a shell's default. Only ever raise --
a shell that already gave more keeps it.
"""

import resource
from pathlib import Path

import pytest

# the settings every test resolves against, so a user's ~/.flow/config.toml cannot change an assert
CONFIG = Path(__file__).parent / "config.toml"


@pytest.fixture(autouse=True)
def _flow_config(monkeypatch):
    """Point flow's config at tests/config.toml for every test."""
    from flow import settings
    monkeypatch.setattr(settings, "CONFIG_PATH", CONFIG)

# macOS defaults to 256; a single PLE model load needs ~130 and the list only grows
_NOFILE = 8192


def _raise_nofile(target: int = _NOFILE) -> None:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft < target:
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(target, hard), hard))


_raise_nofile()


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """Mark every collected test ``all`` -- the selector ``pytest -m all`` runs by."""
    for item in items:
        item.add_marker(pytest.mark.all)