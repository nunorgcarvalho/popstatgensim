"""The boundary of the verification engine (`popstatgensim.checks`, the extra ``[checks]``).

The simulator imports without the extra's packages, and none of its modules imports the engine
when it is imported (the command line reaches the engine only inside its ``check`` commands). One
exception is known and allowed: the quantity API (`quantities`) builds its results as the record
types of `checks.core.records` (``Estimate``, ``Measurement``), a standard-library-and-numpy module.
Those types are general (the simulator's measurement records); they move to the simulator's side
when the engine becomes its own package.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

_IMPORT_ALL_WITHOUT_THE_EXTRA = textwrap.dedent("""
    import importlib
    import pkgutil
    import sys

    class Block:
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in ("sympy", "threadpoolctl"):
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    sys.meta_path.insert(0, Block())
    import popstatgensim

    names = []

    def walk(package):
        for m in pkgutil.iter_modules(package.__path__, package.__name__ + "."):
            if m.name == "popstatgensim.checks" or m.name.endswith("__main__"):
                continue
            module = importlib.import_module(m.name)
            names.append(m.name)
            if m.ispkg:
                walk(module)

    walk(popstatgensim)
    allowed = {"popstatgensim.checks", "popstatgensim.checks.core", "popstatgensim.checks.core.records"}
    engine = sorted(m for m in sys.modules if m.startswith("popstatgensim.checks") and m not in allowed)
    assert not engine, f"importing the simulator imported the engine: {engine}"
    print(len(names))
""")


def test_the_simulator_imports_without_the_checks_extra_and_without_the_engine():
    r = subprocess.run([sys.executable, "-c", _IMPORT_ALL_WITHOUT_THE_EXTRA],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert int(r.stdout.split()[-1]) > 50          # every module of the simulator was imported
