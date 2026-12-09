"""The import-order matrix: ``import flow`` installs its patches whatever was imported before it.

Each case runs in its own subprocess -- module state is process state, and the whole question is
what a fresh interpreter does in a given order. The patches are the ones ``flow.install()`` puts
under mlx-vlm: the prefix-cache coordinator hooks and the memory-profile widening.
"""

import subprocess
import sys
from pathlib import Path

import pytest

# a subprocess per case, and rarely touched: out of the fast default run (`pytest -m imports`)
pytestmark = pytest.mark.imports

# the marks install() leaves: the coordinator hooks and the memory-profile widening
CHECK = ("from mlx_vlm import apc_coordinator\n"
         "import mlx_vlm.models.cache as mcache\n"
         "assert getattr(apc_coordinator.APCCoordinator, '_flow_lookups', False)\n"
         "assert getattr(mcache, '_flow_lists_widened', False)\n")


def run(code: str) -> str:
    """One interpreter, one import order; its stdout (or the failure) comes back."""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            timeout=300, cwd=str(Path(__file__).resolve().parent.parent))
    assert result.returncode == 0, f"import order failed:\n{result.stderr}"
    return result.stdout


def test_flow_imported_first_installs():
    run("import flow\n" + CHECK + "print('ok')")


def test_mlx_vlm_imported_first_still_installs():
    run("import mlx_vlm, mlx_vlm.apc, mlx_vlm.models.cache\nimport flow\n" + CHECK + "print('ok')")


def test_a_module_that_imported_the_profile_by_name_gets_rebound():
    """An architecture module that took ``_kv_memory_profile`` by name before flow installed is
    re-pointed at the widened profile -- the patch cannot just rebind the source module."""
    run("import types, sys\n"
        "import mlx_vlm.models.cache as mcache\n"
        "fake = types.ModuleType('fake_arch')\n"
        "fake._kv_memory_profile = mcache._kv_memory_profile\n"
        "sys.modules['fake_arch'] = fake\n"
        "import flow\n"
        "assert fake._kv_memory_profile is mcache._kv_memory_profile\n"
        "print('ok')")


def test_no_install_env_leaves_it_to_the_caller():
    out = run("import os\n"
              "os.environ['FLOW_NO_INSTALL'] = '1'\n"
              "import flow\n"
              "from mlx_vlm import apc_coordinator\n"
              "assert not getattr(apc_coordinator.APCCoordinator, '_flow_lookups', False)\n"
              "flow.install()\n"
              "assert getattr(apc_coordinator.APCCoordinator, '_flow_lookups', False)\n"
              "print('ok')")
    assert "ok" in out


def test_install_is_idempotent():
    run("import flow\nimport flow\n" + CHECK + "print('ok')")