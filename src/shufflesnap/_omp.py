"""Setting for the OpenMP runtime of the compiled module, applied while that module is loaded."""

from __future__ import annotations

import contextlib
import os
import sys

# How long an idle thread of GCC's OpenMP runtime (libgomp) spins before it sleeps, in iterations.
# The runtime's own default, 300000, is several milliseconds.  With it every parallel loop stalls
# for milliseconds when other programs are using some of the cores, because the spinning threads
# compete with the working ones.  1000 is tens of microseconds: enough to keep the threads awake
# between the loops of one solve.
SPINCOUNT = "1000"


@contextlib.contextmanager
def short_spin():
    """While the body runs, GOMP_SPINCOUNT is set unless the user chose a waiting policy.

    libgomp reads the variable once, when it is loaded, so only a runtime loaded inside the body
    takes the value: the copy inside the wheel, or the system's if nothing has loaded it yet.
    """
    if not sys.platform.startswith("linux") or "GOMP_SPINCOUNT" in os.environ or "OMP_WAIT_POLICY" in os.environ:
        yield
        return
    os.environ["GOMP_SPINCOUNT"] = SPINCOUNT
    try:
        yield
    finally:
        os.environ.pop("GOMP_SPINCOUNT", None)
