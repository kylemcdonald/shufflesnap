import os
import subprocess
import sys

import pytest

from shufflesnap import _omp

linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the setting is for GCC's OpenMP runtime")


def _in_a_new_process(code, **env):
    full = {k: v for k, v in os.environ.items() if k not in ("GOMP_SPINCOUNT", "OMP_WAIT_POLICY")}
    full.update(env)
    return subprocess.run([sys.executable, "-c", code], env=full, capture_output=True, text=True, check=True).stdout.split()


@linux
def test_short_spin_is_set_only_while_the_module_loads():
    code = ("import os, shufflesnap._omp as o\n"
            "with o.short_spin(): print(os.environ.get('GOMP_SPINCOUNT'))\n"
            "print(os.environ.get('GOMP_SPINCOUNT'))")
    assert _in_a_new_process(code) == [_omp.SPINCOUNT, "None"]
    assert _in_a_new_process("import os, shufflesnap; print(os.environ.get('GOMP_SPINCOUNT'))") == ["None"]


@linux
@pytest.mark.parametrize("name, value", [("GOMP_SPINCOUNT", "7"), ("OMP_WAIT_POLICY", "active")])
def test_the_users_waiting_policy_is_kept(name, value):
    code = ("import os, shufflesnap._omp as o\n"
            "with o.short_spin(): print(os.environ.get('GOMP_SPINCOUNT'), os.environ.get('OMP_WAIT_POLICY'))\n"
            "print(os.environ.get('GOMP_SPINCOUNT'), os.environ.get('OMP_WAIT_POLICY'))")
    expected = ["7", "None"] if name == "GOMP_SPINCOUNT" else ["None", "active"]
    assert _in_a_new_process(code, **{name: value}) == expected * 2


def test_short_spin_changes_nothing_elsewhere():
    if sys.platform.startswith("linux"):
        pytest.skip("covered above")
    before = dict(os.environ)
    with _omp.short_spin():
        assert dict(os.environ) == before
